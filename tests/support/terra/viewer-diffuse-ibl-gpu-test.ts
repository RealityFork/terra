import { VIEWER_VERTEX_LAYOUT, VIEWER_VERTEX_FLOATS, VIEWER_VERTEX_OFFSETS } from '../../../src/terra/viewer/geometry/viewer-vertex-layout.ts';
import {
  createTerraProceduralDiffuseEnvironment,
  evaluateDiffuseIrradianceSH,
  packDiffuseEnvironmentSHForGpu,
  projectDiffuseEnvironmentSH,
  type DiffuseEnvironmentSH,
  type Vec3,
} from '../../../src/terra/lighting/environment/diffuse-ibl.ts';
import { terraViewerShader } from '../../../src/terra/viewer/materials/viewer-shader.ts';
import { identityMaterialUvs } from './fixtures/viewer-material.ts';
import { parseTexturedSceneGLB } from '../../../src/terra/gltf/gltf-textured-scene.ts';
import { uploadImageBitmap } from '../../../src/terra/materials/texture.ts';

const resultElement = document.querySelector<HTMLPreElement>('#result');
if (!resultElement) throw new Error('Diffuse viewer IBL test page is missing #result.');
const output: HTMLPreElement = resultElement;

type DrawMode = 'direct' | 'cluster-indirect' | 'workgroup-indirect';
const TARGET_FORMAT: GPUTextureFormat = 'rgba16float';
const BASE_COLOR: Vec3 = [0.8, 0.62, 0.42];
const EMISSIVE: Vec3 = [0.12, 0.07, 0.03];
const NORMAL_A: Vec3 = [0, 0.8, 0.6];
const NORMAL_B: Vec3 = [0, -0.8, 0.6];
const resources: Array<{ destroy(): void }> = [];

function writeBuffer(device: GPUDevice, buffer: GPUBuffer, values: Float32Array | Uint32Array): void {
  device.queue.writeBuffer(buffer, 0, values.buffer as ArrayBuffer, values.byteOffset, values.byteLength);
}

function halfToNumber(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function readPixel(bytes: Uint8Array): number[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return Array.from({ length: 4 }, (_, channel) => halfToNumber(view.getUint16(channel * 2, true)));
}

function normalize(direction: Vec3): Vec3 {
  const length = Math.hypot(direction[0], direction[1], direction[2]);
  return [direction[0] / length, direction[1] / length, direction[2] / length];
}

function makeSceneUniforms(): Float32Array {
  const values = new Float32Array(28);
  values[0] = 1; values[5] = 1; values[10] = 1; values[15] = 1;
  values.set([0, 0, 2, 1], 16);
  values.set([0, 0, 1, 0], 20); // light range is zero: isolate environment/emissive terms.
  values.set([0, 0, 0, 0], 24);
  return values;
}

function makeTriangle(normal: Vec3): Float32Array {
  const tangent = [1, 0, 0, 1];
  const corners = [[-1, -1, 0], [3, -1, 0], [-1, 3, 0]];
  const values: number[] = [];
  for (const position of corners) {
    values.push(...position, ...normal, 0.5, 0.5, ...tangent, 1, 1, 1, 1);
  }
  return new Float32Array(values);
}

function makeMaterialValues(
  metallic: number,
  roughness: number,
  albedo: Vec3,
  emissive: Vec3,
  occlusionStrength: number,
): Float32Array {
  return new Float32Array([
    albedo[0], albedo[1], albedo[2], 1,
    emissive[0], emissive[1], emissive[2], 1,
    metallic, roughness, 0, 0,
    0, 0.5, occlusionStrength, 0,
    ...identityMaterialUvs,
  ]);
}

function packUniforms(environment: DiffuseEnvironmentSH, enabled: boolean): Float32Array {
  const values = new Float32Array(40);
  values.set(packDiffuseEnvironmentSHForGpu(environment), 0);
  values[36] = enabled ? 1 : 0;
  return values;
}

function vertexDataForImportedPrimitive(primitive: {
  positions: Float32Array;
  normals: Float32Array | null;
  attributes: Record<string, { values: Float64Array; count: number }>;
}): Float32Array {
  const uv = primitive.attributes.TEXCOORD_0;
  const tangent = primitive.attributes.TANGENT;
  const normal = primitive.normals;
  if (!uv || !tangent || !normal || uv.count !== primitive.positions.length / 3 ||
      tangent.count !== uv.count || normal.length / 3 !== uv.count) {
    throw new Error('Embedded occlusion fixture must import matching POSITION/NORMAL/TANGENT/TEXCOORD_0 attributes.');
  }
  const vertices = new Float32Array(uv.count * VIEWER_VERTEX_FLOATS);
  for (let index = 0; index < uv.count; index += 1) {
    const offset = index * VIEWER_VERTEX_FLOATS;
    vertices.set(primitive.positions.subarray(index * 3, index * 3 + 3), offset);
    vertices.set(normal.subarray(index * 3, index * 3 + 3), offset + VIEWER_VERTEX_OFFSETS.NORMAL);
    vertices.set(uv.values.subarray(index * 2, index * 2 + 2), offset + VIEWER_VERTEX_OFFSETS.TEXCOORD_0);
    vertices.set(tangent.values.subarray(index * 4, index * 4 + 4), offset + VIEWER_VERTEX_OFFSETS.TANGENT);
    vertices.fill(1, offset + VIEWER_VERTEX_OFFSETS.COLOR_0, offset + VIEWER_VERTEX_FLOATS);
  }
  return vertices;
}

function expectNear(label: string, actual: readonly number[], expected: readonly number[], tolerance: number): void {
  for (let channel = 0; channel < 3; channel += 1) {
    if (Math.abs(actual[channel]! - expected[channel]!) > tolerance) {
      throw new Error(label + ': expected [' + expected.slice(0, 3).map((value) => value.toFixed(5)) +
        '], got [' + actual.slice(0, 3).map((value) => value.toFixed(5)) +
        '], tolerance=' + tolerance);
    }
  }
}

async function main(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const uncapturedErrors: string[] = [];
  device.addEventListener('uncapturederror', (event) => {
    uncapturedErrors.push((event as GPUUncapturedErrorEvent).error.message);
  });
  const report: string[] = [];

  const environmentSource = createTerraProceduralDiffuseEnvironment(128, 64);
  const proceduralEnvironment = projectDiffuseEnvironmentSH(
    environmentSource.linearRgb,
    environmentSource.width,
    environmentSource.height,
    { yawRadians: 0.27 },
  );
  const constantRgb = new Float32Array(128 * 64 * 3);
  for (let index = 0; index < constantRgb.length; index += 3) {
    constantRgb[index] = 3.0;
    constantRgb[index + 1] = 2.0;
    constantRgb[index + 2] = 1.0;
  }
  const uniformEnvironment = projectDiffuseEnvironmentSH(constantRgb, 128, 64);

  device.pushErrorScope('validation');
  const shader = device.createShaderModule({
    label: 'viewer diffuse IBL numeric tests using exact Terra viewer WGSL',
    code: terraViewerShader,
  });
  const compilationPromise = shader.getCompilationInfo();
  const sceneLayout = device.createBindGroupLayout({
    label: 'viewer test scene and SH uniforms',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    ],
  });
  const materialLayout = device.createBindGroupLayout({
    label: 'viewer test material and fallback textures',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const modelLayout = device.createBindGroupLayout({
    label: 'viewer test model uniform',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } }],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, materialLayout, modelLayout] });
  const pipeline = device.createRenderPipeline({
    label: 'viewer diffuse IBL test pipeline',
    layout: pipelineLayout,
    vertex: {
      module: shader,
      entryPoint: 'vertexMain',
      buffers: [VIEWER_VERTEX_LAYOUT],
    },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: TARGET_FORMAT }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const setupErrorPromise = device.popErrorScope();
  const [compilation, setupError] = await Promise.all([compilationPromise, setupErrorPromise]);
  const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
  if (shaderErrors.length > 0) throw new Error(shaderErrors.map((message) => message.message).join('\n'));
  if (setupError) throw new Error('Viewer IBL pipeline setup validation failed: ' + setupError.message);

  const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const diffuseBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const materialBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const modelBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const vertexBuffer = device.createBuffer({ size: 3 * VIEWER_VERTEX_LAYOUT.arrayStride, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const indexBuffer = device.createBuffer({ size: 12, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  const compactIndexBuffer = device.createBuffer({ size: 12, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  const clusterIndirectBuffer = device.createBuffer({ size: 20, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
  const workgroupIndirectBuffer = device.createBuffer({ size: 20, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
  const target = device.createTexture({
    label: 'viewer IBL 1x1 linear HDR readback target',
    size: [1, 1, 1],
    format: TARGET_FORMAT,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const samplers = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });
  const white = device.createTexture({
    label: 'viewer IBL neutral white texture fallback',
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const flatNormal = device.createTexture({
    label: 'viewer IBL neutral normal fallback',
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const occlusionBlack = device.createTexture({
    label: 'linear occlusion R=0 test map',
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const occlusionMid = device.createTexture({
    label: 'linear occlusion R=128/255 test map',
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const zeroModel = new Float32Array(36);
  zeroModel[0] = 1; zeroModel[5] = 1; zeroModel[10] = 1; zeroModel[15] = 1;
  zeroModel[16] = 1; zeroModel[21] = 1; zeroModel[26] = 1; zeroModel[31] = 1;
  zeroModel[32] = 1;
  writeBuffer(device, indexBuffer, new Uint32Array([0, 1, 2]));
  writeBuffer(device, compactIndexBuffer, new Uint32Array([0, 1, 2]));
  writeBuffer(device, clusterIndirectBuffer, new Uint32Array([3, 1, 0, 0, 0]));
  writeBuffer(device, workgroupIndirectBuffer, new Uint32Array([3, 1, 0, 0, 0]));
  for (const [texture, color] of [
    [white, [255, 255, 255, 255]],
    [flatNormal, [128, 128, 255, 255]],
    [occlusionBlack, [0, 128, 128, 255]],
    [occlusionMid, [128, 128, 128, 255]],
  ] as const) {
    device.queue.writeTexture(
      { texture },
      new Uint8Array(color),
      { bytesPerRow: 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
  }
  for (const resource of [
    sceneBuffer, diffuseBuffer, materialBuffer, modelBuffer, vertexBuffer, indexBuffer, compactIndexBuffer,
    clusterIndirectBuffer, workgroupIndirectBuffer, target, readback, white, flatNormal, occlusionBlack, occlusionMid,
  ]) resources.push(resource);

  const sceneGroup = device.createBindGroup({
    layout: sceneLayout,
    entries: [
      { binding: 0, resource: { buffer: sceneBuffer } },
      { binding: 1, resource: { buffer: diffuseBuffer } },
    ],
  });
  const materialGroupFor = (occlusionTexture: GPUTexture, occlusionMapSampler: GPUSampler): GPUBindGroup => device.createBindGroup({
    layout: materialLayout,
    entries: [
      { binding: 0, resource: { buffer: materialBuffer } },
      { binding: 1, resource: white.createView() },
      { binding: 2, resource: samplers },
      { binding: 3, resource: white.createView() },
      { binding: 4, resource: samplers },
      { binding: 5, resource: white.createView() },
      { binding: 6, resource: samplers },
      { binding: 7, resource: flatNormal.createView() },
      { binding: 8, resource: samplers },
      { binding: 9, resource: occlusionTexture.createView() },
      { binding: 10, resource: samplers },
    ],
  });
  const modelGroup = device.createBindGroup({
    layout: modelLayout,
    entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
  });
  writeBuffer(device, sceneBuffer, makeSceneUniforms());
  writeBuffer(device, modelBuffer, zeroModel);

  async function sample(
    env: DiffuseEnvironmentSH,
    enabled: boolean,
    normal: Vec3,
    metallic: number,
    roughness: number,
    mode: DrawMode = 'direct',
    albedo: Vec3 = BASE_COLOR,
    occlusionTexture: GPUTexture = white,
    occlusionStrength = 0,
    directLighting = false,
    occlusionMapSampler: GPUSampler = samplers,
    vertexData?: Float32Array,
    emissive: Vec3 = EMISSIVE,
  ): Promise<number[]> {
    writeBuffer(device, diffuseBuffer, packUniforms(env, enabled));
    writeBuffer(device, materialBuffer, makeMaterialValues(metallic, roughness, albedo, emissive, occlusionStrength));
    const scene = makeSceneUniforms();
    if (directLighting) {
      scene.set([0, 0, 2, 10], 20);
      scene.set([2, 1.5, 1, 0], 24);
    }
    writeBuffer(device, sceneBuffer, scene);
    writeBuffer(device, vertexBuffer, vertexData ?? makeTriangle(normal));
    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'viewer shader IBL numeric readback' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, sceneGroup);
    pass.setBindGroup(1, materialGroupFor(occlusionTexture, occlusionMapSampler));
    pass.setBindGroup(2, modelGroup);
    if (mode === 'direct') {
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(3);
    } else {
      pass.setVertexBuffer(0, vertexBuffer);
      pass.setIndexBuffer(mode === 'cluster-indirect' ? indexBuffer : compactIndexBuffer, 'uint32');
      pass.drawIndexedIndirect(mode === 'cluster-indirect' ? clusterIndirectBuffer : workgroupIndirectBuffer, 0);
    }
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    const validationPromise = device.popErrorScope();
    const validationError = await validationPromise;
    if (validationError) throw new Error('Viewer shader draw validation failed: ' + validationError.message);
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const resultBytes = new Uint8Array(readback.getMappedRange()).slice();
    readback.unmap();
    return readPixel(resultBytes);
  }

  try {
    const off = await sample(proceduralEnvironment, false, NORMAL_A, 0, 0.2);
    expectNear('IBL OFF must preserve the previous emissive-only result', off, [...EMISSIVE, 1], 0.001);
    report.push('PASS IBL OFF: viewer WGSL returns the prior emissive-only linear radiance [' + off.slice(0, 3).map((v) => v.toFixed(4)) + ']');

    const uniformPixel = await sample(uniformEnvironment, true, [0, 0, 1], 0.2, 0.15, 'direct', BASE_COLOR);
    const normal = normalize([0, 0, 1]);
    const irradiance = evaluateDiffuseIrradianceSH(uniformEnvironment, normal);
    const noV = 1;
    const f0 = BASE_COLOR.map((value) => 0.04 * 0.8 + value * 0.2);
    const fresnel = f0.map((value) => value + (1 - value) * Math.pow(1 - noV, 5));
    const expected = BASE_COLOR.map((value, channel) =>
      Math.max(irradiance[channel]!, 0) * value * (1 - fresnel[channel]!) * 0.8 / Math.PI + EMISSIVE[channel]!,
    );
    expectNear('uniform radiance SH result versus CPU cosine-convolution oracle', uniformPixel, expected, 0.01);
    report.push('PASS uniform linear-HDR environment vs CPU oracle: GPU=[' + uniformPixel.slice(0, 3).map((v) => v.toFixed(4)) +
      '], CPU=[' + expected.map((v) => v.toFixed(4)) + ']');

    const normalA = await sample(proceduralEnvironment, true, NORMAL_A, 0, 0.35);
    const normalB = await sample(proceduralEnvironment, true, NORMAL_B, 0, 0.35);
    const normalDifference = Math.hypot(normalA[0]! - normalB[0]!, normalA[1]! - normalB[1]!, normalA[2]! - normalB[2]!);
    if (normalDifference < 0.04) {
      throw new Error('Procedural directional environment should produce a clear normal-dependent IBL difference; A=' + normalA + ', B=' + normalB);
    }
    report.push('PASS procedural environment varies with normal: A=[' + normalA.slice(0, 3).map((v) => v.toFixed(4)) +
      '], B=[' + normalB.slice(0, 3).map((v) => v.toFixed(4)) + '], delta=' + normalDifference.toFixed(4));

    const roughnessLow = await sample(proceduralEnvironment, true, NORMAL_A, 0, 0.05);
    const roughnessHigh = await sample(proceduralEnvironment, true, NORMAL_A, 0, 0.95);
    expectNear('roughness must not affect diffuse SH IBL', roughnessLow, roughnessHigh, 0.001);
    report.push('PASS roughness-independent diffuse term');

    const metalOff = await sample(uniformEnvironment, false, [0, 0, 1], 1, 0.4);
    const metalOn = await sample(uniformEnvironment, true, [0, 0, 1], 1, 0.4);
    expectNear('metallic=1 must have no diffuse IBL contribution', metalOn, metalOff, 0.001);
    report.push('PASS metallic=1 diffuse environment contribution is zero');

    const hdrPixel = await sample(uniformEnvironment, true, [0, 0, 1], 0, 0.6, 'direct', [1, 1, 1]);
    if (!(hdrPixel[0]! > 1 && hdrPixel[1]! > 1)) {
      throw new Error('Linear HDR environment values above 1 were clamped before rgba16float output: ' + hdrPixel);
    }
    report.push('PASS HDR radiance remains > 1 in viewer target: [' + hdrPixel.slice(0, 3).map((v) => v.toFixed(4)) + ']');

    const direct = await sample(proceduralEnvironment, true, NORMAL_A, 0, 0.3, 'direct');
    const cluster = await sample(proceduralEnvironment, true, NORMAL_A, 0, 0.3, 'cluster-indirect');
    const workgroup = await sample(proceduralEnvironment, true, NORMAL_A, 0, 0.3, 'workgroup-indirect');
    expectNear('cluster indirect viewer draw must match Direct', cluster, direct, 0.001);
    expectNear('workgroup compact indirect viewer draw must match Direct', workgroup, direct, 0.001);
    report.push('PASS Direct/Cluster/Workgroup indirect A/B: ' + direct.slice(0, 3).map((v) => v.toFixed(4)).join(', '));

    const noIblDark = await sample(proceduralEnvironment, false, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, occlusionBlack, 1, true);
    const noIblBright = await sample(proceduralEnvironment, false, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, white, 1, true);
    const noIblDarkStrengthZero = await sample(proceduralEnvironment, false, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, occlusionBlack, 0, true);
    expectNear('occlusion must not change direct lighting or emissive when diffuse IBL is off', noIblDark, noIblBright, 0.001);
    expectNear('strength zero must disable occlusion when diffuse IBL is off', noIblDarkStrengthZero, noIblBright, 0.001);
    if (!(noIblBright[0]! > EMISSIVE[0]! + 0.01)) {
      throw new Error('Direct-light invariance control did not include a measurable direct term: ' + noIblBright);
    }
    report.push('PASS IBL OFF: R=0/R=1 and strength 0/1 preserve direct + emissive output');

    const directEmissiveBaseline = await sample(uniformEnvironment, false, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, white, 0, true);
    const fullyUnoccluded = await sample(uniformEnvironment, true, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, white, 1, true);
    const blackOccluded = await sample(uniformEnvironment, true, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, occlusionBlack, 1, true);
    const blackStrengthZero = await sample(uniformEnvironment, true, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, occlusionBlack, 0, true);
    const halfLinearOcclusion = await sample(uniformEnvironment, true, [0, 0, 1], 0, 0.25, 'direct', BASE_COLOR, occlusionMid, 1, true);
    expectNear('R=0 at strength 1 removes only the indirect diffuse term', blackOccluded, directEmissiveBaseline, 0.003);
    expectNear('strength 0 preserves the unoccluded indirect diffuse term', blackStrengthZero, fullyUnoccluded, 0.003);
    for (let channel = 0; channel < 3; channel += 1) {
      const fullIblDelta = fullyUnoccluded[channel]! - directEmissiveBaseline[channel]!;
      const midIblDelta = halfLinearOcclusion[channel]! - directEmissiveBaseline[channel]!;
      if (fullIblDelta <= 0.01 || Math.abs(midIblDelta / fullIblDelta - 128 / 255) > 0.015) {
        throw new Error('Linear occlusion R=128/255 must scale only diffuse SH IBL by 128/255; channel ' + channel +
          ' full=' + fullIblDelta + ', mid=' + midIblDelta);
      }
    }
    report.push('PASS IBL ON: R=0/128/255 and strength 0/1 scale diffuse SH only; mid R uses linear UNORM value');

    const fixtureResponse = await fetch('/terra-test-occlusion.glb');
    if (!fixtureResponse.ok) throw new Error('Could not fetch embedded occlusion fixture: HTTP ' + fixtureResponse.status);
    const fixtureBytes = new Uint8Array(await fixtureResponse.arrayBuffer());
    const imported = await parseTexturedSceneGLB(fixtureBytes);
    let importedTexture: ReturnType<typeof uploadImageBitmap> | undefined;
    try {
      const importedMaterial = imported.materialDescriptors.materials[0];
      const occlusion = importedMaterial?.textures.occlusion;
      const textureImage = occlusion ? imported.textureImages.textures[occlusion.index] : undefined;
      if (!importedMaterial || !occlusion || !textureImage || occlusion.colorSpace !== 'linear' ||
          occlusion.strength !== 1 || textureImage.textureIndex !== occlusion.index ||
          textureImage.image.width !== 1 || textureImage.image.height !== 1) {
        throw new Error('Embedded GLB did not resolve its expected linear R occlusion texture and strength=1 descriptor.');
      }
      if (textureImage.sampler.effective.magFilter !== 9728 || textureImage.sampler.effective.minFilter !== 9728 ||
          textureImage.sampler.effective.wrapS !== 33071 || textureImage.sampler.effective.wrapT !== 33071) {
        throw new Error('Embedded GLB sampler descriptor changed during image resolution.');
      }
      const importedPrimitive = imported.primitives[0];
      if (!importedPrimitive) throw new Error('Embedded occlusion GLB contains no primitive.');
      const importedVertices = vertexDataForImportedPrimitive(importedPrimitive);
      const samplerSettings = {
        magFilter: textureImage.sampler.effective.magFilter,
        minFilter: textureImage.sampler.effective.minFilter,
        wrapS: textureImage.sampler.effective.wrapS,
        wrapT: textureImage.sampler.effective.wrapT,
      };
      device.pushErrorScope('validation');
      importedTexture = uploadImageBitmap(device, textureImage.image, {
        colorSpace: occlusion.colorSpace,
        sampler: samplerSettings,
      });
      const uploadValidation = await device.popErrorScope();
      if (uploadValidation) throw new Error('Embedded occlusion texture upload validation failed: ' + uploadValidation.message);
      if (importedTexture.format !== 'rgba8unorm') {
        throw new Error('Linear glTF occlusion upload used unexpected format ' + importedTexture.format);
      }
      const pbr = importedMaterial.parameters.pbrMetallicRoughness;
      const importedAlbedo: Vec3 = [pbr.baseColorFactor[0], pbr.baseColorFactor[1], pbr.baseColorFactor[2]];
      const importedEmissive: Vec3 = [
        importedMaterial.parameters.emissiveFactor[0],
        importedMaterial.parameters.emissiveFactor[1],
        importedMaterial.parameters.emissiveFactor[2],
      ];
      const metallic = pbr.metallicFactor;
      const roughness = pbr.roughnessFactor;
      const importedBaseline = await sample(uniformEnvironment, false, [0, 0, 1], metallic, roughness,
        'direct', importedAlbedo, white, 0, true, samplers, importedVertices, importedEmissive);
      const importedUnoccluded = await sample(uniformEnvironment, true, [0, 0, 1], metallic, roughness,
        'direct', importedAlbedo, white, 0, true, samplers, importedVertices, importedEmissive);
      const importedOccluded = await sample(uniformEnvironment, true, [0, 0, 1], metallic, roughness,
        'direct', importedAlbedo, importedTexture.texture, occlusion.strength, true,
        importedTexture.sampler, importedVertices, importedEmissive);
      const linearR = 128 / 255;
      const expectedImported = importedUnoccluded.map((value, channel) =>
        importedBaseline[channel]! + linearR * (value - importedBaseline[channel]!),
      );
      expectNear('embedded GLB ImageBitmap upload and viewer shader must use linear occlusion R',
        importedOccluded, expectedImported, 0.006);
      report.push('PASS embedded GLB → real ImageBitmap decoder → rgba8unorm upload → exact viewer WGSL: ' +
        'strength=' + occlusion.strength + ', linear R=' + linearR.toFixed(4) +
        ', readback=[' + importedOccluded.slice(0, 3).map((v) => v.toFixed(4)) + ']');
    } finally {
      imported.dispose();
      importedTexture?.destroy();
    }

    if (uncapturedErrors.length) throw new Error('Uncaptured GPU errors: ' + uncapturedErrors.join('; '));
    output.dataset.state = 'pass';
    output.textContent = 'PASS\n' + report.join('\n');
  } finally {
    for (const resource of resources) {
      try { resource.destroy(); } catch {}
    }
    device.destroy();
  }
}

void main().catch((error: unknown) => {
  output.dataset.state = 'fail';
  output.textContent = 'FAIL\n' + (error instanceof Error ? error.message : String(error));
});
