import {
  computeCascadedShadowSplits,
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowFit,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { createCascadedDirectionalShadowMaps } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import {
  packViewerCsmUniforms,
  terraViewerCsmShadowShader,
  TERRA_VIEWER_CSM_CASCADE_COUNT,
  TERRA_VIEWER_CSM_UNIFORM_BYTES,
} from '../src/terra/viewer/lighting/viewer-csm-shader.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 64;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3,
  aspect: 1,
  nearDistance: 1,
  farDistance: 10,
};
const IDENTITY = new Float32Array([
  1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
]);

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function approxEqual(a: number, b: number, tolerance: number): boolean {
  return Math.abs(a - b) <= tolerance;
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
  const bounds = fit.lightSpaceBounds;
  const insetX = fit.texelWorldSizeX * 0.25;
  const insetY = fit.texelWorldSizeY * 0.25;
  const left = bounds.minX + insetX, right = bounds.maxX - insetX;
  const bottom = bounds.minY + insetY, top = bounds.maxY - insetY;
  return new Float32Array([
    ...worldPoint(fit, left, bottom, depth),
    ...worldPoint(fit, right, bottom, depth),
    ...worldPoint(fit, left, top, depth),
    ...worldPoint(fit, right, bottom, depth),
    ...worldPoint(fit, right, top, depth),
    ...worldPoint(fit, left, top, depth),
  ]);
}
function makePerspectiveZo(fov: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fov * 0.5);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, (far * near) / (near - far), 0,
  ]);
}
function receiverVertices(depth: number): Float32Array {
  const half = depth * Math.tan(camera.verticalFovRadians * 0.5) * 1.5;
  const positions = [
    [-half, -half, -depth],
    [3 * half, -half, -depth],
    [-half, 3 * half, -depth],
  ];
  const data: number[] = [];
  for (const p of positions) {
    data.push(...p, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1);
  }
  return new Float32Array(data);
}
function fromHalf(value: number): number {
  const sign = (value & 0x8000) ? -1 : 1;
  const exponent = (value >>> 10) & 0x1f;
  const fraction = value & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 31) return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}
async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<[number, number, number, number]> {
  const bytesPerRow = 256;
  const buffer = device.createBuffer({
    size: bytesPerRow,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'CSM production fixture pixel readback' });
    encoder.copyTextureToBuffer(
      { texture },
      { buffer, bytesPerRow, rowsPerImage: 1 },
      [1, 1, 1],
    );
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const values = new Uint16Array(buffer.getMappedRange().slice(0, 8));
    return [fromHalf(values[0]!), fromHalf(values[1]!), fromHalf(values[2]!), fromHalf(values[3]!)];
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));

  let shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  try {
    const splits = computeCascadedShadowSplits({
      nearDistance: camera.nearDistance,
      farDistance: camera.farDistance,
      cascadeCount: TERRA_VIEWER_CSM_CASCADE_COUNT,
      logarithmicBlend: 0,
    });
    const fits = splits.ranges.map(range => fitPerspectiveCascadeToDirectionalLight(
      camera,
      [0, 0, -1],
      {
        width: MAP_SIZE,
        height: MAP_SIZE,
        nearDistance: range.nearDistance,
        farDistance: range.farDistance,
        lightDepthPadding: 1.25,
      },
    ));
    shadows = await createCascadedDirectionalShadowMaps(device, {
      width: MAP_SIZE,
      height: MAP_SIZE,
      cascadeCount: TERRA_VIEWER_CSM_CASCADE_COUNT,
    });

    const makeBuffer = (size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer => {
      const buffer = device.createBuffer({ size, usage, label });
      buffers.push(buffer);
      return buffer;
    };
    const sceneBuffer = makeBuffer(112, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'fixture scene uniforms');
    const shBuffer = makeBuffer(160, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'fixture SH uniforms');
    const lightBuffer = makeBuffer(96, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'fixture directional light uniforms');
    const csmBuffer = makeBuffer(TERRA_VIEWER_CSM_UNIFORM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'fixture CSM uniforms');
    const materialBuffer = makeBuffer(160, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'fixture material uniforms');
    const modelBuffer = makeBuffer(144, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'fixture model uniforms');

    const sceneData = new Float32Array(28);
    sceneData.set(makePerspectiveZo(camera.verticalFovRadians, camera.aspect, camera.nearDistance, camera.farDistance), 0);
    sceneData.set([0, 0, 0, 1], 16);
    sceneData.set([0, 0, 0, 1000], 20);
    sceneData.set([0, 0, 0, 0], 24);
    device.queue.writeBuffer(sceneBuffer, 0, sceneData);
    device.queue.writeBuffer(shBuffer, 0, new Float32Array(40));
    const lightData = new Float32Array(24);
    lightData.set(IDENTITY, 0);
    lightData.set([0, 0, 1, 0], 16);
    lightData.set([8, 8, 8, 0], 20);
    device.queue.writeBuffer(lightBuffer, 0, lightData);
    device.queue.writeBuffer(csmBuffer, 0, packViewerCsmUniforms({
      view: IDENTITY,
      splitFarDepths: splits.boundaries.slice(1),
      lightViewProjections: fits.map(fit => fit.lightViewProjection),
    }));
    const materialData = new Float32Array(40);
    materialData.set([1, 1, 1, 1], 0);
    materialData.set([0, 0, 0, 0], 4);
    materialData.set([0, 1, 0, 1], 8);
    materialData.set([0, 0.5, 0, 0], 12);
    materialData.set([1, 0, 0, 0], 16);
    materialData.set([0, 1, 0, 0], 20);
    materialData.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);
    device.queue.writeBuffer(materialBuffer, 0, materialData);
    const modelData = new Float32Array(36);
    modelData.set(IDENTITY, 0);
    modelData.set(IDENTITY, 16);
    modelData.set([1, 0, 0, 0], 32);
    device.queue.writeBuffer(modelBuffer, 0, modelData);

    const makeMaterialView = (label: string, rgba: readonly [number, number, number, number]): GPUTextureView => {
      const texture = device.createTexture({
        size: [1, 1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        label,
      });
      textures.push(texture);
      device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4 }, [1, 1, 1]);
      return texture.createView();
    };
    const baseColorView = makeMaterialView('fixture base color white', [255, 255, 255, 255]);
    const metallicRoughnessView = makeMaterialView('fixture nonmetal half-roughness', [255, 128, 0, 255]);
    const emissiveView = makeMaterialView('fixture emissive white', [255, 255, 255, 255]);
    const normalView = makeMaterialView('fixture neutral tangent normal', [128, 128, 255, 255]);
    const occlusionView = makeMaterialView('fixture occlusion white', [255, 255, 255, 255]);
    const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });

    const sceneLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 96 } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: TERRA_VIEWER_CSM_UNIFORM_BYTES } },
      ],
    });
    const materialLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const modelLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } }],
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [sceneLayout, materialLayout, modelLayout, shadows.receiverBindGroupLayout],
    });
    const shader = device.createShaderModule({ label: 'production viewer CSM shader', code: terraViewerCsmShadowShader });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter(message => message.type === 'error');
    assert(shaderErrors.length === 0,
      'production CSM WGSL compilation failed: ' + shaderErrors.map(message => message.message).join(' | '));

    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    try {
      pipeline = device.createRenderPipeline({
        label: 'production viewer CSM fixture pipeline',
        layout: pipelineLayout,
        vertex: {
          module: shader,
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
        fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    } finally {
      const pipelineError = await device.popErrorScope();
      assert(pipelineError === null, 'production CSM pipeline validation failed: ' + (pipelineError?.message ?? ''));
    }
    assert(pipeline !== undefined, 'production CSM pipeline was not created');

    const sceneGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer, size: 112 } },
        { binding: 1, resource: { buffer: shBuffer, size: 160 } },
        { binding: 2, resource: { buffer: lightBuffer, size: 96 } },
        { binding: 3, resource: { buffer: csmBuffer, size: TERRA_VIEWER_CSM_UNIFORM_BYTES } },
      ],
    });
    const materialGroup = device.createBindGroup({
      layout: materialLayout,
      entries: [
        { binding: 0, resource: { buffer: materialBuffer, size: 160 } },
        { binding: 1, resource: baseColorView }, { binding: 2, resource: sampler },
        { binding: 3, resource: metallicRoughnessView }, { binding: 4, resource: sampler },
        { binding: 5, resource: emissiveView }, { binding: 6, resource: sampler },
        { binding: 7, resource: normalView }, { binding: 8, resource: sampler },
        { binding: 9, resource: occlusionView }, { binding: 10, resource: sampler },
      ],
    });
    const modelGroup = device.createBindGroup({
      layout: modelLayout,
      entries: [{ binding: 0, resource: { buffer: modelBuffer, size: 144 } }],
    });
    const vertexBuffer = makeBuffer(3 * 64, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, 'fixture receiver triangle');
    const output = device.createTexture({
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      label: 'fixture HDR receiver pixel',
    });
    textures.push(output);

    const renderAt = async (viewDepth: number): Promise<[number, number, number, number]> => {
      device.queue.writeBuffer(vertexBuffer, 0, receiverVertices(viewDepth));
      const encoder = device.createCommandEncoder({ label: 'production viewer CSM receiver' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
      });
      pass.setPipeline(pipeline!);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, materialGroup);
      pass.setBindGroup(2, modelGroup);
      pass.setBindGroup(3, shadows!.receiverBindGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
      return readPixel(device, output);
    };

    const empty = makeBuffer(12, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, 'empty fixture caster');
    const casterBuffers = fits.map((fit, index) => [3.5, 6.5].map(depth => {
      const data = casterVertices(fit, depth);
      const buffer = makeBuffer(data.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        'fixture caster ' + index + ' at depth ' + depth);
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    }));
    const setCasters = (indices: readonly number[], casterDepth: 3.5 | 6.5) => {
      const depthIndex = casterDepth === 3.5 ? 0 : 1;
      shadows!.renderCastersAndSubmit(
        fits.map((_, index) => ({
          positions: indices.includes(index) ? casterBuffers[index]![depthIndex]! : empty,
          vertexCount: indices.includes(index) ? 6 : 0,
        })),
        fits.map(fit => fit.lightViewProjection),
      );
    };
    const samplePair = async (split: number, epsilon: number) => ({
      before: await renderAt(split - epsilon),
      after: await renderAt(split + epsilon),
    });
    const cases: Array<Record<string, unknown>> = [];

    setCasters([], 3.5);
    const firstClear = await samplePair(splits.boundaries[1]!, 0.01);
    const secondClear = await samplePair(splits.boundaries[2]!, 0.01);
    assert(firstClear.before[3] > 0.99 && firstClear.after[3] > 0.99, 'clear-map first boundary samples were not rasterized');
    assert(firstClear.before.slice(0, 3).every(Number.isFinite), 'clear-map first boundary returned non-finite color');
    assert(Math.max(...firstClear.before.slice(0, 3).map((v, i) => Math.abs(v - firstClear.after[i]!))) < 0.02,
      'equal clear maps have a visible radiance discontinuity at the first split');
    assert(Math.max(...secondClear.before.slice(0, 3).map((v, i) => Math.abs(v - secondClear.after[i]!))) < 0.02,
      'equal clear maps have a visible radiance discontinuity at the second split');
    cases.push({ name: 'equal clear maps', firstBoundary: firstClear, secondBoundary: secondClear });

    setCasters([0], 3.5);
    const firstNearOnly = await samplePair(splits.boundaries[1]!, 0.01);
    assert(firstNearOnly.before[0] < 0.05, 'near cascade should shadow before first split; readback=' + firstNearOnly.before);
    assert(firstNearOnly.after[0] > 0.25, 'clear far map should light after first split; readback=' + firstNearOnly.after);
    cases.push({ name: 'first split selects caster/clear neighbor', boundary: splits.boundaries[1], ...firstNearOnly });

    setCasters([1], 3.5);
    const firstFarOnly = await samplePair(splits.boundaries[1]!, 0.01);
    assert(firstFarOnly.before[0] > 0.25, 'clear near map should light before first split; readback=' + firstFarOnly.before);
    assert(firstFarOnly.after[0] < 0.05, 'far cascade caster should shadow after first split; readback=' + firstFarOnly.after);
    cases.push({ name: 'first split selects clear/caster neighbor', boundary: splits.boundaries[1], ...firstFarOnly });

    setCasters([1], 6.5);
    const secondNearOnly = await samplePair(splits.boundaries[2]!, 0.01);
    assert(secondNearOnly.before[0] < 0.05, 'middle cascade should shadow before second split; readback=' + secondNearOnly.before);
    assert(secondNearOnly.after[0] > 0.25, 'clear far cascade should light after second split; readback=' + secondNearOnly.after);
    cases.push({ name: 'second split selects caster/clear neighbor', boundary: splits.boundaries[2], ...secondNearOnly });

    setCasters([2], 6.5);
    const secondFarOnly = await samplePair(splits.boundaries[2]!, 0.01);
    assert(secondFarOnly.before[0] > 0.25, 'clear middle cascade should light before second split; readback=' + secondFarOnly.before);
    assert(secondFarOnly.after[0] < 0.05, 'far cascade caster should shadow after second split; readback=' + secondFarOnly.after);
    cases.push({ name: 'second split selects clear/caster neighbor', boundary: splits.boundaries[2], ...secondFarOnly });

    setCasters([0, 1], 3.5);
    const firstEqualShadow = await samplePair(splits.boundaries[1]!, 0.01);
    assert(firstEqualShadow.before[0] < 0.05 && firstEqualShadow.after[0] < 0.05,
      'both shadowed maps should remain shadowed across first split');
    assert(Math.abs(firstEqualShadow.before[0] - firstEqualShadow.after[0]) < 0.02,
      'equal-visibility shadow maps jump at first split');
    cases.push({ name: 'equal shadow visibility maps', boundary: splits.boundaries[1], ...firstEqualShadow });

    setCasters([1, 2], 6.5);
    const secondEqualShadow = await samplePair(splits.boundaries[2]!, 0.01);
    assert(secondEqualShadow.before[0] < 0.05 && secondEqualShadow.after[0] < 0.05,
      'both shadowed maps should remain shadowed across second split');
    assert(Math.abs(secondEqualShadow.before[0] - secondEqualShadow.after[0]) < 0.02,
      'equal-visibility shadow maps jump at second split');
    cases.push({ name: 'equal shadow visibility maps', boundary: splits.boundaries[2], ...secondEqualShadow });

    setCasters([], 3.5);
    const lit = await renderAt(5);
    setCasters([1], 3.5);
    const shadowed = await renderAt(5);
    assert(lit[0] > 0.25 && shadowed[0] < 0.05, 'lit vs shadowed production receiver mismatch; lit=' + lit + ' shadow=' + shadowed);
    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));

    result.textContent = JSON.stringify({
      status: 'PASS',
      splitBoundaries: splits.boundaries,
      litReadback: lit,
      shadowedReadback: shadowed,
      cases,
      note: 'Uses the production viewer CSM shader, uniform packer, fit helper and reusable GPU depth-map helper. Numerical boundary fixture only; no viewer interaction or performance claim.',
    }, null, 2);
  } finally {
    if (shadows) shadows.destroy();
    for (const texture of textures) texture.destroy();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}
void run().catch(error => {
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
