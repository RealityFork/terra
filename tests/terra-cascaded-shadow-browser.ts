import {
  computeCascadedShadowSplits,
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowFit,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 32;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3,
  aspect: 1,
  nearDistance: 1,
  farDistance: 10,
};

function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}
function worldPoint(fit: CascadedShadowFit, x: number, y: number, depth: number): [number, number, number] {
  const d = fit.lightDirection, r = fit.lightRight, u = fit.lightUp;
  return [
    r[0] * x + u[0] * y + d[0] * depth,
    r[1] * x + u[1] * y + d[1] * depth,
    r[2] * x + u[2] * y + d[2] * depth,
  ];
}
function casterVertices(fit: CascadedShadowFit, depth: number): Float32Array {
  const b = fit.lightSpaceBounds;
  const insetX = fit.texelWorldSizeX * 0.25;
  const insetY = fit.texelWorldSizeY * 0.25;
  const left = b.minX + insetX, right = b.maxX - insetX;
  const bottom = b.minY + insetY, top = b.maxY - insetY;
  const corners = [
    worldPoint(fit, left, bottom, depth), worldPoint(fit, right, bottom, depth), worldPoint(fit, left, top, depth),
    worldPoint(fit, right, bottom, depth), worldPoint(fit, right, top, depth), worldPoint(fit, left, top, depth),
  ];
  return new Float32Array(corners.flat());
}
function transformDepth(fit: CascadedShadowFit, point: readonly [number, number, number]): number {
  const m = fit.lightViewProjection;
  return m[2]! * point[0] + m[6]! * point[1] + m[10]! * point[2] + m[14]!;
}
async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const buffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice(0, 4);
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  const splits = computeCascadedShadowSplits({
    nearDistance: camera.nearDistance, farDistance: camera.farDistance,
    cascadeCount: 2, logarithmicBlend: 0,
  });
  const boundary = splits.boundaries[1]!;
  const fits = [
    fitPerspectiveCascadeToDirectionalLight(camera, [0, 0, -1], {
      width: MAP_SIZE, height: MAP_SIZE, nearDistance: splits.boundaries[0]!, farDistance: boundary,
      lightDepthPadding: 0.75,
    }),
    fitPerspectiveCascadeToDirectionalLight(camera, [0, 0, -1], {
      width: MAP_SIZE, height: MAP_SIZE, nearDistance: boundary, farDistance: splits.boundaries[2]!,
    }),
  ];
  // A point at camera depth 0.5 is outside the [1,5.5] camera slice. Padding
  // should include it in the first map's light-depth interval.
  const offCameraCaster = worldPoint(fits[0]!, 0, 0, 0.5);
  const offCameraDepth = transformDepth(fits[0]!, offCameraCaster);
  assert(offCameraDepth >= -1e-5 && offCameraDepth <= 1 + 1e-5, 'explicit padding should include pre-near caster in cascade depth');

  const subTexelCamera = {
    ...camera,
    position: [fits[0]!.texelWorldSizeX * 0.1, 0, 0] as const,
  };
  const subTexelFit = fitPerspectiveCascadeToDirectionalLight(subTexelCamera, [0, 0, -1], {
    width: MAP_SIZE, height: MAP_SIZE, nearDistance: splits.boundaries[0]!, farDistance: boundary,
    lightDepthPadding: 0.75,
  });
  assert(subTexelFit.snappedCenterX === fits[0]!.snappedCenterX &&
    subTexelFit.lightViewProjection.every((value, index) => value === fits[0]!.lightViewProjection[index]),
    'sub-texel camera motion should keep the fitted light projection stable');
  const crossedTexelCamera = {
    ...camera,
    position: [fits[0]!.texelWorldSizeX * 1.1, 0, 0] as const,
  };
  const crossedTexelFit = fitPerspectiveCascadeToDirectionalLight(crossedTexelCamera, [0, 0, -1], {
    width: MAP_SIZE, height: MAP_SIZE, nearDistance: splits.boundaries[0]!, farDistance: boundary,
    lightDepthPadding: 0.75,
  });
  assert(crossedTexelFit.snappedCenterX !== fits[0]!.snappedCenterX,
    'camera motion across a texel-grid boundary should move the snapped projection');

  const depthMaps = fits.map(() => device.createTexture({
    size: [MAP_SIZE, MAP_SIZE], format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  }));
  const casterBuffers = fits.map((fit, index) => {
    // Only the near cascade gets an off-camera caster; far cascade remains clear.
    const data = casterVertices(fit, index === 0 ? 0.5 : fit.lightSpaceBounds.maxDepth + 1);
    const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  });
  const matrixBuffers = fits.map(fit => {
    const buffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, fit.lightViewProjection);
    return buffer;
  });
  const casterModule = device.createShaderModule({ code: `
    struct VertexOut { @builtin(position) position: vec4<f32> };
    @group(0) @binding(0) var<uniform> lightViewProjection: mat4x4<f32>;
    @vertex fn vs(@location(0) position: vec3<f32>) -> VertexOut {
      var out: VertexOut;
      out.position = lightViewProjection * vec4<f32>(position, 1.0);
      return out;
    }
  ` });
  const casterPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: {
      module: casterModule, entryPoint: 'vs',
      buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const casterGroups = matrixBuffers.map(buffer => device.createBindGroup({
    layout: casterPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer, size: 64 } }],
  }));

  const params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const sampleModule = device.createShaderModule({ code: `
    struct Params { world: vec4<f32>, cameraDepth: f32, split: f32, bias: f32, pad: f32 };
    struct VertexOut { @builtin(position) position: vec4<f32> };
    @group(0) @binding(0) var<uniform> nearMatrix: mat4x4<f32>;
    @group(0) @binding(1) var<uniform> farMatrix: mat4x4<f32>;
    @group(0) @binding(2) var nearDepth: texture_depth_2d;
    @group(0) @binding(3) var farDepth: texture_depth_2d;
    @group(0) @binding(4) var<uniform> params: Params;
    @vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
      var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
      var out: VertexOut; out.position = vec4<f32>(p[index], 0.0, 1.0); return out;
    }
    @fragment fn fs() -> @location(0) vec4<f32> {
      let useNear = params.cameraDepth <= params.split;
      var clip = farMatrix * params.world;
      var dims = textureDimensions(farDepth);
      if useNear {
        clip = nearMatrix * params.world;
        dims = textureDimensions(nearDepth);
      }
      let uv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
      let pixel = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
      var stored = textureLoad(farDepth, pixel, 0);
      if useNear {
        stored = textureLoad(nearDepth, pixel, 0);
      }
      let receiverDepth = clip.z / clip.w;
      let lit = receiverDepth <= stored + params.bias;
      return vec4<f32>(select(0.0, 1.0, lit), select(1.0, 0.0, useNear), 0.0, 1.0);
    }
  ` });
  const samplePipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: sampleModule, entryPoint: 'vs' },
    fragment: { module: sampleModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const sampleGroup = device.createBindGroup({
    layout: samplePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: matrixBuffers[0]!, size: 64 } },
      { binding: 1, resource: { buffer: matrixBuffers[1]!, size: 64 } },
      { binding: 2, resource: depthMaps[0]!.createView() },
      { binding: 3, resource: depthMaps[1]!.createView() },
      { binding: 4, resource: { buffer: params, size: 32 } },
    ],
  });
  const output = device.createTexture({
    size: [1, 1], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });

  const renderMaps = () => {
    const encoder = device.createCommandEncoder();
    for (let index = 0; index < depthMaps.length; index += 1) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: depthMaps[index]!.createView(), depthLoadOp: 'clear', depthClearValue: 1,
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(casterPipeline);
      pass.setBindGroup(0, casterGroups[index]!);
      pass.setVertexBuffer(0, casterBuffers[index]!);
      pass.draw(6);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
  };
  const sample = async (cameraDepth: number, worldZ: number) => {
    const world = new Float32Array([0, 0, worldZ, 1]);
    device.queue.writeBuffer(params, 0, new Float32Array([world[0]!, world[1]!, world[2]!, world[3]!, cameraDepth, boundary, 0.0001, 0]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: output.createView(), loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(samplePipeline); pass.setBindGroup(0, sampleGroup); pass.draw(3); pass.end();
    device.queue.submit([encoder.finish()]);
    return readPixel(device, output);
  };

  renderMaps();
  const nearCascadeOccluded = await sample(2, -2);
  const farCascadeLit = await sample(7, -7);

  assert(nearCascadeOccluded[0] === 0 && nearCascadeOccluded[1] === 0,
    `near split should choose padded near map and find the pre-near caster; got ${Array.from(nearCascadeOccluded)}`);
  assert(farCascadeLit[0] === 255 && farCascadeLit[1] === 255,
    `far view depth should choose the clear far map; got ${Array.from(farCascadeLit)}`);
  assert(uncaptured.length === 0, 'GPU fixture produced uncaptured WebGPU errors');

  for (const buffer of casterBuffers) buffer.destroy();
  for (const buffer of matrixBuffers) buffer.destroy();
  params.destroy();
  output.destroy();
  for (const texture of depthMaps) texture.destroy();
  device.destroy();
  result.textContent = JSON.stringify({
    status: 'PASS',
    splitBoundaries: splits.boundaries,
    nearCascadeOccluded: Array.from(nearCascadeOccluded),
    farCascadeLit: Array.from(farCascadeLit),
    subTexelProjectionStable: true,
    crossedTexelProjectionMoves: true,
    offCameraCasterNdcDepth: offCameraDepth,
    note: 'GPU fixture checks helper-generated matrices and split selection only; it does not integrate a viewer renderer or establish performance.',
  }, null, 2);
}
run().catch(error => { result.textContent = `FAIL: ${error instanceof Error ? error.stack : String(error)}`; });
