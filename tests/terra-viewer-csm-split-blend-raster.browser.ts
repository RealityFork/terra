import { parseStaticGLB, type StaticMaterial, type StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { buildTerraCsmSplitBlendSampleGlb, TERRA_CSM_SPLIT_BLEND_SAMPLE } from './support/terra/viewer/viewer-csm-split-blend-sample.ts';
import { createViewerCascadedShadowController, type ViewerCsmConfig, type ViewerCsmFramePlan } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { createTerraViewerCsmPcfBlendShader } from '../src/terra/viewer/lighting/viewer-csm-filter-shader.ts';
import { packViewerCsmUniforms, TERRA_VIEWER_CSM_UNIFORM_BYTES } from '../src/terra/viewer/lighting/viewer-csm-shader.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');
const output = result;
const WIDTH = 512;
const HEIGHT = 288;
const FORMAT: GPUTextureFormat = 'rgba16float';
const LIGHT_TO_SURFACE_RAY = TERRA_CSM_SPLIT_BLEND_SAMPLE.lightRayDirection;
const LIGHT_DIRECTION_TO_SOURCE = [
  -LIGHT_TO_SURFACE_RAY[0],
  -LIGHT_TO_SURFACE_RAY[1],
  -LIGHT_TO_SURFACE_RAY[2],
] as const;

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function normalize3(value: readonly [number, number, number]): [number, number, number] {
  const length = Math.hypot(value[0], value[1], value[2]);
  if (!(length > 0) || !Number.isFinite(length)) throw new Error('Expected a finite nonzero vector');
  return [value[0] / length, value[1] / length, value[2] / length];
}

function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function viewMatrix(): Float32Array {
  const camera = TERRA_CSM_SPLIT_BLEND_SAMPLE.camera;
  const forward = normalize3(camera.forward);
  const right = normalize3(cross(forward, camera.up));
  const up = normalize3(cross(right, forward));
  const position = camera.position;
  return new Float32Array([
    right[0], up[0], -forward[0], 0,
    right[1], up[1], -forward[1], 0,
    right[2], up[2], -forward[2], 0,
    -dot(right, position), -dot(up, position), dot(forward, position), 1,
  ]);
}

function perspectiveMatrix(): Float32Array {
  const camera = TERRA_CSM_SPLIT_BLEND_SAMPLE.camera;
  const f = 1 / Math.tan(camera.verticalFovRadians * 0.5);
  const near = camera.nearDistance, far = camera.farDistance;
  return new Float32Array([
    f / camera.aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, near * far / (near - far), 0,
  ]);
}

function multiply4(a: Float32Array, b: Float32Array): Float32Array {
  const output = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      output[column * 4 + row] =
        a[row]! * b[column * 4]! +
        a[4 + row]! * b[column * 4 + 1]! +
        a[8 + row]! * b[column * 4 + 2]! +
        a[12 + row]! * b[column * 4 + 3]!;
    }
  }
  return output;
}

function transformPoint(matrix: Float32Array, point: readonly [number, number, number]): [number, number, number, number] {
  return [
    matrix[0]! * point[0] + matrix[4]! * point[1] + matrix[8]! * point[2] + matrix[12]!,
    matrix[1]! * point[0] + matrix[5]! * point[1] + matrix[9]! * point[2] + matrix[13]!,
    matrix[2]! * point[0] + matrix[6]! * point[1] + matrix[10]! * point[2] + matrix[14]!,
    matrix[3]! * point[0] + matrix[7]! * point[1] + matrix[11]! * point[2] + matrix[15]!,
  ];
}

function halfToFloat(value: number): number {
  const sign = (value & 0x8000) ? -1 : 1;
  const exponent = (value >>> 10) & 0x1f;
  const fraction = value & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function buildVertexData(primitive: StaticPrimitive): Float32Array {
  const count = primitive.positions.length / 3;
  const vertices = new Float32Array(count * 16);
  for (let index = 0; index < count; index += 1) {
    const offset = index * 16;
    vertices[offset] = primitive.positions[index * 3]!;
    vertices[offset + 1] = primitive.positions[index * 3 + 1]!;
    vertices[offset + 2] = primitive.positions[index * 3 + 2]!;
    const normal = primitive.normals;
    vertices[offset + 3] = normal?.[index * 3] ?? 0;
    vertices[offset + 4] = normal?.[index * 3 + 1] ?? 1;
    vertices[offset + 5] = normal?.[index * 3 + 2] ?? 0;
    vertices[offset + 6] = 0;
    vertices[offset + 7] = 0;
    vertices[offset + 8] = 1;
    vertices[offset + 9] = 0;
    vertices[offset + 10] = 0;
    vertices[offset + 11] = 1;
    vertices[offset + 12] = 1;
    vertices[offset + 13] = 1;
    vertices[offset + 14] = 1;
    vertices[offset + 15] = 1;
  }
  return vertices;
}

function buildBoxCasterData(primitive: StaticPrimitive): Float32Array {
  const positions: number[] = [];
  for (let offset = 0; offset < primitive.indices.length; offset += 3) {
    const triangle = [
      primitive.indices[offset]!,
      primitive.indices[offset + 1]!,
      primitive.indices[offset + 2]!,
    ];
    const vertices = triangle.map(index => [
      primitive.positions[index * 3]!,
      primitive.positions[index * 3 + 1]!,
      primitive.positions[index * 3 + 2]!,
    ]);
    if (vertices.every(vertex => vertex[1] === 0)) continue;
    for (const vertex of vertices) positions.push(vertex[0]!, vertex[1]!, vertex[2]!);
  }
  if (positions.length === 0 || positions.length % 9 !== 0) {
    throw new Error('Generated GLB did not contain a valid triangle-list box caster');
  }
  return new Float32Array(positions);
}

function makeCsmSceneLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({
    label: 'CSM raster sample production viewer scene ABI',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 96 } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: TERRA_VIEWER_CSM_UNIFORM_BYTES } },
    ],
  });
}

function createBuffer(device: GPUDevice, label: string, data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: Math.max(4, (data.byteLength + 3) & ~3),
    usage: usage | GPUBufferUsage.COPY_DST,
  });
  if (data.byteLength > 0) device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

function makeBindGroup(device: GPUDevice, layout: GPUBindGroupLayout, buffer: GPUBuffer, size: number, label: string): GPUBindGroup {
  return device.createBindGroup({
    label,
    layout,
    entries: [{ binding: 0, resource: { buffer, size } }],
  });
}

function createNeutralTexture(device: GPUDevice, label: string, rgba: readonly [number, number, number, number]): GPUTexture {
  const texture = device.createTexture({
    label,
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  return texture;
}

function createMaterialResources(device: GPUDevice, layout: GPUBindGroupLayout, material: StaticMaterial) {
  const uniform = new Float32Array(40);
  uniform.set(material.baseColorFactor, 0);
  uniform.set([...material.emissiveFactor, 1], 4);
  uniform.set([material.metallicFactor, material.roughnessFactor, material.doubleSided ? 1 : 0, 1], 8);
  uniform.set([
    material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0,
    material.alphaCutoff,
    1,
    0,
  ], 12);
  uniform.set([1, 0, 0, 0, 0, 1, 0, 0], 16);
  uniform.set([1, 0, 0, 0, 0, 1, 0, 0], 24);
  uniform.set([1, 0, 0, 0, 0, 1, 0, 0], 32);
  const uniformBuffer = createBuffer(device, 'sample material uniform', uniform, GPUBufferUsage.UNIFORM);

  const white = createNeutralTexture(device, 'sample white base/MR/occlusion', [255, 255, 255, 255]);
  const black = createNeutralTexture(device, 'sample black emissive', [0, 0, 0, 255]);
  const flatNormal = createNeutralTexture(device, 'sample flat normal', [128, 128, 255, 255]);
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'nearest' });
  const whiteView = white.createView();
  const blackView = black.createView();
  const normalView = flatNormal.createView();
  const group = device.createBindGroup({
    label: 'sample material with neutral production viewer textures',
    layout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer, size: 160 } },
      { binding: 1, resource: whiteView }, { binding: 2, resource: sampler },
      { binding: 3, resource: whiteView }, { binding: 4, resource: sampler },
      { binding: 5, resource: blackView }, { binding: 6, resource: sampler },
      { binding: 7, resource: normalView }, { binding: 8, resource: sampler },
      { binding: 9, resource: whiteView }, { binding: 10, resource: sampler },
    ],
  });
  return { group, buffers: [uniformBuffer], textures: [white, black, flatNormal], sampler };
}

function createViewerPipeline(
  device: GPUDevice,
  layout: GPUPipelineLayout,
  overlapFraction: number,
): Promise<GPURenderPipeline> {
  const module = device.createShaderModule({
    label: 'production Terra viewer CSM shader fraction ' + overlapFraction,
    code: createTerraViewerCsmPcfBlendShader('box9', overlapFraction),
  });
  return (async () => {
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(message => message.type === 'error');
    assert(errors.length === 0,
      'production viewer CSM WGSL error at fraction ' + overlapFraction + ': ' + errors.map(item => item.message).join(' | '));
    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    let createError: unknown;
    try {
      pipeline = device.createRenderPipeline({
        label: 'production viewer CSM raster pipeline ' + overlapFraction,
        layout,
        vertex: {
          module,
          entryPoint: 'vertexMain',
          buffers: [{
            arrayStride: 64,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
              { shaderLocation: 2, offset: 24, format: 'float32x2' },
              { shaderLocation: 3, offset: 32, format: 'float32x4' },
              { shaderLocation: 4, offset: 48, format: 'float32x4' },
            ],
          }],
        },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: FORMAT }] },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      });
    } catch (error) {
      createError = error;
    }
    const validation = await device.popErrorScope();
    if (createError) throw createError;
    if (validation) throw new Error('viewer pipeline validation failed: ' + validation.message);
    if (!pipeline) throw new Error('viewer pipeline creation returned no pipeline');
    return pipeline;
  })();
}

interface Capture {
  readonly fraction: number;
  readonly ranges: readonly (readonly [number, number])[];
  readonly splitDepths: readonly number[];
  readonly blendHalfWidths: readonly number[];
  readonly boundsStatus: string;
  readonly probes: readonly { x: number; z: number; viewDepth: number; pixel: readonly [number, number]; rgb: readonly [number, number, number] }[];
  readonly maxLinearRadiance: number;
}

async function main(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  const configFor = (overlapFraction: number): ViewerCsmConfig => ({
    width: TERRA_CSM_SPLIT_BLEND_SAMPLE.mapWidth,
    height: TERRA_CSM_SPLIT_BLEND_SAMPLE.mapHeight,
    cascadeCount: TERRA_CSM_SPLIT_BLEND_SAMPLE.cascadeCount,
    depthBias: 2,
    depthBiasSlopeScale: 1.5,
    maxDepthBytes: 16 * 1024 * 1024,
    logarithmicBlend: TERRA_CSM_SPLIT_BLEND_SAMPLE.logarithmicBlend,
    lightDepthPadding: TERRA_CSM_SPLIT_BLEND_SAMPLE.lightDepthPadding,
    overlapFraction,
  });

  const source = buildTerraCsmSplitBlendSampleGlb();
  const scene = parseStaticGLB(source, { sceneHandling: 'external' });
  assert(scene.primitives.length === 1, 'sample must have one static primitive');
  const primitive = scene.primitives[0]!;
  const vertexData = buildVertexData(primitive);
  const boxCasterData = buildBoxCasterData(primitive);
  const vertexBuffer = createBuffer(device, 'generated GLB receiver and visible caster vertex buffer', vertexData, GPUBufferUsage.VERTEX);
  const indexData = primitive.indices instanceof Uint32Array ? primitive.indices : new Uint32Array(primitive.indices);
  const indexBuffer = createBuffer(device, 'generated GLB receiver and caster indices', indexData, GPUBufferUsage.INDEX);
  const casterBuffer = createBuffer(device, 'generated GLB actual box caster positions', boxCasterData, GPUBufferUsage.VERTEX);
  const casterAabb = [{ min: [-0.65, 0, -0.5] as const, max: [0.65, 1.5, 0.5] as const }];
  const width = WIDTH, height = HEIGHT, bytesPerRow = width * 8;

  const sceneUniform = new Float32Array(28);
  const view = viewMatrix();
  const viewProjection = multiply4(perspectiveMatrix(), view);
  sceneUniform.set(viewProjection, 0);
  sceneUniform.set([...TERRA_CSM_SPLIT_BLEND_SAMPLE.camera.position, 1], 16);
  sceneUniform.set([0, 0, 0, 0], 20);
  sceneUniform.set([1, 1, 1, 1], 24);
  const sceneBuffer = createBuffer(device, 'production viewer scene uniforms', sceneUniform, GPUBufferUsage.UNIFORM);
  const sh = new Float32Array(40);
  sh[36] = 0; // Disable diffuse SH; the measured signal is the production direct-light shadowed path.
  const shBuffer = createBuffer(device, 'production viewer diffuse SH uniforms', sh, GPUBufferUsage.UNIFORM);
  const shadow = new Float32Array(24);
  shadow[16] = LIGHT_DIRECTION_TO_SOURCE[0];
  shadow[17] = LIGHT_DIRECTION_TO_SOURCE[1];
  shadow[18] = LIGHT_DIRECTION_TO_SOURCE[2];
  shadow.set([4, 3.76, 3.44, 0], 20);
  const shadowBuffer = createBuffer(device, 'production viewer directional-light uniforms', shadow, GPUBufferUsage.UNIFORM);
  const csmUniformBuffer = createBuffer(
    device, 'production viewer CSM uniforms', new Float32Array(TERRA_VIEWER_CSM_UNIFORM_BYTES / 4), GPUBufferUsage.UNIFORM,
  );

  const texturesAndSamplers: GPUTexture[] = [];
  const materialBuffers: GPUBuffer[] = [];
  let controller: Awaited<ReturnType<typeof createViewerCascadedShadowController>> | undefined;
  const targets: GPUTexture[] = [];
  const temporaryBuffers: GPUBuffer[] = [];
  try {
    controller = await createViewerCascadedShadowController(device, configFor(0));
    controller.setEnabled(true);
    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112,
      diffuseShUniformBytes: 160,
      shadowUniformBytes: 96,
      materialUniformBytes: 160,
      modelUniformBytes: 144,
    });
    const csmSceneLayout = makeCsmSceneLayout(device);
    const pipelineLayout = device.createPipelineLayout({
      label: 'production viewer CSM four-group scene/material/model/maps layout',
      bindGroupLayouts: [csmSceneLayout, layouts.material, layouts.model, controller.receiverBindGroupLayout!],
    });
    const [hardPipeline, overlapPipeline] = await Promise.all([
      createViewerPipeline(device, pipelineLayout, 0),
      createViewerPipeline(device, pipelineLayout, TERRA_CSM_SPLIT_BLEND_SAMPLE.overlapFraction),
    ]);
    const sourceMaterial = scene.materials[primitive.materialIndex ?? 0];
    assert(sourceMaterial, 'generated GLB must resolve the rendered primitive material');
    const material = createMaterialResources(device, layouts.material, sourceMaterial);
    materialBuffers.push(...material.buffers);
    texturesAndSamplers.push(...material.textures);
    const modelUniform = new Float32Array(36);
    modelUniform[0] = 1; modelUniform[5] = 1; modelUniform[10] = 1; modelUniform[15] = 1;
    modelUniform[16] = 1; modelUniform[21] = 1; modelUniform[26] = 1; modelUniform[31] = 1;
    modelUniform[32] = 1;
    const modelBuffer = createBuffer(device, 'production viewer identity model transform', modelUniform, GPUBufferUsage.UNIFORM);
    materialBuffers.push(modelBuffer);
    const modelGroup = makeBindGroup(device, layouts.model, modelBuffer, 144, 'production viewer model group');

    const sceneGroup = device.createBindGroup({
      label: 'production viewer CSM scene group',
      layout: csmSceneLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer, size: 112 } },
        { binding: 1, resource: { buffer: shBuffer, size: 160 } },
        { binding: 2, resource: { buffer: shadowBuffer, size: 96 } },
        { binding: 3, resource: { buffer: csmUniformBuffer, size: TERRA_VIEWER_CSM_UNIFORM_BYTES } },
      ],
    });

    const probes = [
      { x: 0, z: -2.25 }, { x: 0, z: -2 }, { x: 0, z: -1.75 },
      { x: 0, z: -1.5 }, { x: 0, z: -1.25 }, { x: 0, z: -1 }, { x: 0, z: -0.75 },
      { x: -0.6, z: -1.5 }, { x: 0.6, z: -1.5 },
    ];
    const clipValues = probes.map(probe => transformPoint(viewProjection, [probe.x, 0, probe.z]));
    for (let index = 0; index < clipValues.length; index += 1) {
      const clip = clipValues[index]!;
      const ndcX = clip[0] / clip[3], ndcY = clip[1] / clip[3];
      assert(clip[3] > 0 && ndcX > -0.98 && ndcX < 0.98 && ndcY > -0.98 && ndcY < 0.98,
        'world probe ' + index + ' must project inside the receiver plane viewport');
    }

    async function renderFraction(fraction: number, pipeline: GPURenderPipeline): Promise<Capture> {
      const config = configFor(fraction);
      const reconfigured = await controller!.reconfigure(config);
      assert(reconfigured, 'controller must accept fraction ' + fraction);
      const target = device.createTexture({
        label: 'production viewer raster result fraction ' + fraction,
        size: [width, height, 1],
        format: FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      targets.push(target);
      const depthTarget = device.createTexture({
        label: 'production viewer raster depth fraction ' + fraction,
        size: [width, height, 1],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      targets.push(depthTarget);
      const readback = device.createBuffer({
        label: 'production viewer linear radiance readback fraction ' + fraction,
        size: bytesPerRow * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      temporaryBuffers.push(readback);

      let resultPlan: ViewerCsmFramePlan | undefined;
      const viewDepths: number[] = [];
      const pixelCoords: Array<readonly [number, number]> = [];
      const plan = controller!.submitFrame(
        TERRA_CSM_SPLIT_BLEND_SAMPLE.camera,
        LIGHT_TO_SURFACE_RAY,
        { positions: casterBuffer, vertexCount: boxCasterData.length / 3, casterCount: 1 },
        (encoder, framePlan) => {
          resultPlan = framePlan;
          assert(framePlan.casterBoundsStatus === 'applied',
            'the actual GLB box-caster bounds must be applied after receiver fitting');
          const packedCsm = packViewerCsmUniforms({
            view,
            splitFarDepths: framePlan.farDepths,
            lightViewProjections: framePlan.fits.map(fit => fit.lightViewProjection),
          });
          device.queue.writeBuffer(csmUniformBuffer, 0, packedCsm);
          const pass = encoder.beginRenderPass({
            label: 'production viewer PBR render of actual generated GLB',
            colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
            depthStencilAttachment: { view: depthTarget.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' },
          });
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, sceneGroup);
          pass.setBindGroup(1, material.group);
          pass.setBindGroup(2, modelGroup);
          pass.setBindGroup(3, framePlan.receiverBindGroup);
          pass.setVertexBuffer(0, vertexBuffer);
          pass.setIndexBuffer(indexBuffer, 'uint32');
          pass.drawIndexed(indexData.length);
          pass.end();
          encoder.copyTextureToBuffer(
            { texture: target },
            { buffer: readback, bytesPerRow, rowsPerImage: height },
            { width, height, depthOrArrayLayers: 1 },
          );
        },
        casterAabb,
      );
      assert(plan && resultPlan, 'controller must render actual CSM maps and submit the viewer receiver pass');
      await readback.mapAsync(GPUMapMode.READ);
      const raw = new Uint16Array(readback.getMappedRange().slice(0));
      const profile = probes.map((probe, index) => {
        const clip = clipValues[index]!;
        const x = Math.max(0, Math.min(width - 1, Math.floor((clip[0] / clip[3] * 0.5 + 0.5) * width)));
        const y = Math.max(0, Math.min(height - 1, Math.floor((0.5 - clip[1] / clip[3] * 0.5) * height)));
        pixelCoords.push([x, y]);
        const pixel = (y * (bytesPerRow / 8) + x) * 4;
        viewDepths.push(-(view[2]! * probe.x + view[6]! * 0 + view[10]! * probe.z + view[14]!));
        return {
          x: probe.x,
          z: probe.z,
          viewDepth: viewDepths[index]!,
          pixel: [x, y] as const,
          rgb: [halfToFloat(raw[pixel]!), halfToFloat(raw[pixel + 1]!), halfToFloat(raw[pixel + 2]!)] as const,
        };
      });
      readback.unmap();
      const maxLinearRadiance = profile.reduce((maximum, probe) => Math.max(maximum, ...probe.rgb), 0);
      return {
        fraction,
        ranges: resultPlan.receiverRanges.map(range => [range.nearDistance, range.farDistance] as const),
        splitDepths: resultPlan.farDepths.slice(0, -1),
        blendHalfWidths: [...resultPlan.blendHalfWidths],
        boundsStatus: resultPlan.casterBoundsStatus,
        probes: profile,
        maxLinearRadiance,
      };
    }

    const hard = await renderFraction(0, hardPipeline);
    const overlap = await renderFraction(TERRA_CSM_SPLIT_BLEND_SAMPLE.overlapFraction, overlapPipeline);
    const normalize = (profile: Capture['probes']) => profile.map(probe =>
      (probe.rgb[0] + probe.rgb[1] + probe.rgb[2]) / 3);
    const hardLuma = normalize(hard.probes);
    const overlapLuma = normalize(overlap.probes);
    const shadowContrast = Math.max(...hardLuma) - Math.min(...hardLuma);
    const blendDelta = Math.max(...hardLuma.map((value, index) => Math.abs(value - overlapLuma[index]!)));
    const depthsAroundFirstSplit = hard.probes.slice(0, 7).map(probe => probe.viewDepth);
    assert(depthsAroundFirstSplit.some(depth => depth < hard.splitDepths[0]!) &&
      depthsAroundFirstSplit.some(depth => depth > hard.splitDepths[0]!),
      'receiver samples must straddle the first production viewer split');
    assert(shadowContrast > 0.025,
      'real geometry should produce a measurable lit/shadowed radiance range; got ' + shadowContrast);
    assert(blendDelta > 0.001,
      'hard and overlap fitted maps should produce distinguishable production viewer samples near the seam; got ' + blendDelta);
    assert(uncaptured.length === 0, 'uncaptured GPU error: ' + (uncaptured[0]?.message ?? ''));

    output.textContent = JSON.stringify({
      status: 'PASS',
      source: TERRA_CSM_SPLIT_BLEND_SAMPLE.source,
      productionShader: true,
      actualGeometryRendered: { primitiveCount: scene.primitives.length, receiverAndCasterIndexCount: indexData.length, actualDepthCasterVertexCount: boxCasterData.length / 3 },
      camera: TERRA_CSM_SPLIT_BLEND_SAMPLE.camera,
      lightRayDirection: LIGHT_TO_SURFACE_RAY,
      casterBoundsStatus: hard.boundsStatus,
      mapSize: [TERRA_CSM_SPLIT_BLEND_SAMPLE.mapWidth, TERRA_CSM_SPLIT_BLEND_SAMPLE.mapHeight],
      splitDepths: hard.splitDepths,
      overlapHalfWidths: overlap.blendHalfWidths,
      hardProfileLinearRadiance: hard.probes,
      overlapProfileLinearRadiance: overlap.probes,
      measuredShadowContrast: shadowContrast,
      maxHardVsOverlapProbeDelta: blendDelta,
      note: 'The fixture rasterizes the generated GLB caster into actual controller depth maps and renders the same geometry through the production viewer CSM/PBR shader. Samples are raw linear radiance. This is numerical fixture evidence, not a visual quality, performance, or scene-general guarantee.',
    }, null, 2);
  } finally {
    controller?.dispose();
    for (const buffer of [vertexBuffer, indexBuffer, casterBuffer, sceneBuffer, shBuffer, shadowBuffer, csmUniformBuffer, ...materialBuffers, ...temporaryBuffers]) {
      try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* preserve original fixture error */ }
      try { buffer.destroy(); } catch { /* preserve original fixture error */ }
    }
    for (const texture of [...texturesAndSamplers, ...targets]) {
      try { texture.destroy(); } catch { /* preserve original fixture error */ }
    }
    device.destroy();
  }
}

void main().catch(error => {
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
