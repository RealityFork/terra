import {
  createTerraTextureSsaoGpuPass,
  validateTerraTextureSsaoGpuCapacity,
  type TerraTextureSsaoGpuPass,
  type TerraTextureSsaoOptions,
  type TerraTextureSsaoProjection,
} from './ssao-texture-gpu.ts';

export interface TerraViewerSsaoDraw {
  readonly visible: boolean;
  readonly mirrored: boolean;
  readonly doubleSided: boolean;
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexCount: number;
  readonly modelBindGroup: GPUBindGroup;
}

export interface TerraViewerSsaoPrepass {
  readonly depthTexture: GPUTexture;
  readonly normalTexture: GPUTexture;
  readonly outputTexture: GPUTexture;
  readonly width: number;
  readonly height: number;
  render(
    draws: readonly TerraViewerSsaoDraw[],
    viewProjection: ArrayLike<number>,
    view: ArrayLike<number>,
    projection: TerraTextureSsaoProjection,
    options: TerraTextureSsaoOptions,
  ): void;
  dispose(): void;
}

const WGSL = `
struct Camera { viewProjection: mat4x4<f32>, view: mat4x4<f32> };
struct Model { model: mat4x4<f32>, normalMatrix: mat4x4<f32>, orientation: vec4<f32> };
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> modelData: Model;
struct Input { @location(0) position: vec3<f32>, @location(1) normal: vec3<f32> };
struct Output { @builtin(position) clip: vec4<f32>, @location(0) viewNormal: vec3<f32> };
@vertex fn vertexMain(input: Input) -> Output {
  var output: Output;
  let world = modelData.model * vec4<f32>(input.position, 1.0);
  output.clip = camera.viewProjection * world;
  output.viewNormal = (camera.view * modelData.normalMatrix * vec4<f32>(input.normal, 0.0)).xyz;
  return output;
}
@fragment fn fragmentMain(input: Output, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4<f32> {
  var normal = normalize(input.viewNormal);
  if (!frontFacing) { normal = -normal; }
  return vec4<f32>(normal, 1.0);
}
`;

export async function createTerraViewerSsaoPrepass(
  device: GPUDevice,
  modelLayout: GPUBindGroupLayout,
  width: number,
  height: number,
): Promise<TerraViewerSsaoPrepass> {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    throw new Error('SSAO prepass dimensions must be positive integers.');
  }
  validateTerraTextureSsaoGpuCapacity(width, height, {
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    maxBufferSize: device.limits.maxBufferSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxSampledTexturesPerShaderStage: device.limits.maxSampledTexturesPerShaderStage,
    maxStorageTexturesPerShaderStage: device.limits.maxStorageTexturesPerShaderStage,
  });
  let depthTexture: GPUTexture | undefined;
  let normalTexture: GPUTexture | undefined;
  let ssao: TerraTextureSsaoGpuPass | undefined;
  let cameraBuffer: GPUBuffer | undefined;
  try {
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let textureCreationError: unknown;
    try {
      depthTexture = device.createTexture({
        label: 'Terra viewer SSAO depth',
        size: [width, height],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      normalTexture = device.createTexture({
        label: 'Terra viewer SSAO view normals',
        size: [width, height],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
    } catch (error) {
      textureCreationError = error;
    }
    const textureValidationPop = device.popErrorScope();
    const textureMemoryPop = device.popErrorScope();
    const [textureValidationError, textureMemoryError] = await Promise.all([textureValidationPop, textureMemoryPop]);
    if (textureCreationError) throw textureCreationError;
    if (textureValidationError || textureMemoryError) {
      throw new Error('SSAO prepass texture allocation failed: ' +
        (textureValidationError?.message ?? textureMemoryError?.message));
    }
    if (!depthTexture || !normalTexture) throw new Error('SSAO prepass textures were not created.');
    ssao = await createTerraTextureSsaoGpuPass(device, { width, height, depthTexture, normalTexture });
    const cameraLayout = device.createBindGroupLayout({
      label: 'Terra viewer SSAO prepass camera',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 128 } }],
    });
    const uniformBuffer = device.createBuffer({
      label: 'Terra viewer SSAO prepass camera uniforms',
      size: 128,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    cameraBuffer = uniformBuffer;
    const cameraBindGroup = device.createBindGroup({
      layout: cameraLayout,
      entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [cameraLayout, modelLayout] });
    const module = device.createShaderModule({ label: 'Terra viewer SSAO normal prepass WGSL', code: WGSL });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new Error('SSAO prepass WGSL: ' + errors.map((item) => item.message).join('; '));
    const makePipeline = (mirrored: boolean, doubleSided: boolean): GPURenderPipeline =>
      device.createRenderPipeline({
        label: 'Terra viewer SSAO normal prepass',
        layout,
        vertex: {
          module, entryPoint: 'vertexMain',
          buffers: [{ arrayStride: 64, attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
          ] }],
        },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', frontFace: mirrored ? 'cw' : 'ccw', cullMode: doubleSided ? 'none' : 'back' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      });
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let pipelines: GPURenderPipeline[] | undefined;
    let pipelineCreationError: unknown;
    try {
      pipelines = [
        makePipeline(false, false), makePipeline(true, false),
        makePipeline(false, true), makePipeline(true, true),
      ];
    } catch (error) {
      pipelineCreationError = error;
    }
    const pipelineValidationPop = device.popErrorScope();
    const pipelineMemoryPop = device.popErrorScope();
    const [pipelineError, pipelineMemoryError] = await Promise.all([pipelineValidationPop, pipelineMemoryPop]);
    if (pipelineCreationError) throw pipelineCreationError;
    if (pipelineError || pipelineMemoryError) {
      throw new Error('SSAO prepass pipeline creation failed: ' +
        (pipelineError?.message ?? pipelineMemoryError?.message));
    }
    if (!pipelines) throw new Error('SSAO prepass pipelines were not created.');
    const allocatedDepthTexture = depthTexture;
    const allocatedNormalTexture = normalTexture;
    const outputTexture = ssao.outputTexture;
    const encode = (
      draws: readonly TerraViewerSsaoDraw[],
      viewProjection: ArrayLike<number>,
      view: ArrayLike<number>,
      projection: TerraTextureSsaoProjection,
      options: TerraTextureSsaoOptions,
    ): void => {
      if (ssao!.disposed || ssao!.deviceLost) throw new Error('SSAO prepass is disposed or the device was lost.');
      if (viewProjection.length !== 16 || view.length !== 16) throw new Error('SSAO camera matrices must contain 16 values.');
      const camera = new Float32Array(32);
      camera.set(viewProjection, 0);
      camera.set(view, 16);
      device.queue.writeBuffer(uniformBuffer, 0, camera);
      const encoder = device.createCommandEncoder({ label: 'Terra viewer SSAO normal/depth prepass' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: allocatedNormalTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: allocatedDepthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      pass.setBindGroup(0, cameraBindGroup);
      for (const draw of draws) {
        if (!draw.visible) continue;
        const pipelineIndex = (draw.mirrored ? 1 : 0) + (draw.doubleSided ? 2 : 0);
        pass.setPipeline(pipelines[pipelineIndex]!);
        pass.setBindGroup(1, draw.modelBindGroup);
        pass.setVertexBuffer(0, draw.vertexBuffer);
        pass.setIndexBuffer(draw.indexBuffer, 'uint32');
        pass.drawIndexed(draw.indexCount);
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
      ssao!.encode(projection, options);
    };
    return {
      depthTexture: allocatedDepthTexture, normalTexture: allocatedNormalTexture, outputTexture, width, height,
      render: encode,
      dispose() {
        try { ssao?.dispose(); } finally {
          uniformBuffer.destroy();
          allocatedDepthTexture.destroy();
          allocatedNormalTexture.destroy();
        }
      },
    };
  } catch (error) {
    try { ssao?.dispose(); } catch { /* Continue destroying prepass-owned resources. */ }
    cameraBuffer?.destroy();
    depthTexture?.destroy();
    normalTexture?.destroy();
    throw error;
  }
}

export async function createTerraViewerSsaoSetup(
  device: GPUDevice,
  modelLayout: GPUBindGroupLayout,
  visibilityLayout: GPUBindGroupLayout,
  width: number,
  height: number,
): Promise<{ readonly prepass: TerraViewerSsaoPrepass; readonly visibilityBindGroup: GPUBindGroup }> {
  let prepass: TerraViewerSsaoPrepass | undefined;
  try {
    prepass = await createTerraViewerSsaoPrepass(device, modelLayout, width, height);
    device.pushErrorScope('validation');
    let visibilityBindGroup: GPUBindGroup | undefined;
    let creationError: unknown;
    try {
      visibilityBindGroup = device.createBindGroup({
        label: 'Terra viewer SSAO visibility bind group',
        layout: visibilityLayout,
        entries: [{ binding: 0, resource: prepass.outputTexture.createView() }],
      });
    } catch (error) {
      creationError = error;
    }
    const validationError = await device.popErrorScope();
    if (creationError) throw creationError;
    if (validationError) throw new Error('SSAO visibility bind group validation: ' + validationError.message);
    if (!visibilityBindGroup) throw new Error('SSAO visibility bind group was not created.');
    return { prepass, visibilityBindGroup };
  } catch (error) {
    try { prepass?.dispose(); } catch { /* Preserve the setup failure. */ }
    throw error;
  }
}
