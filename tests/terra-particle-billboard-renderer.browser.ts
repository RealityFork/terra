import {
  createTerraGltfParticleEmitterRuntime,
  type TerraGltfParticleEmitterRuntime,
} from '../src/terra/gltf/gltf-particle-emitter-runtime.ts';
import {
  createTerraParticleBillboardRenderer,
  sortTerraParticleBillboardDepthsCpu,
  type TerraParticleBillboardRenderer,
} from '../src/terra/particles/particle-billboard-renderer.ts';
import { TERRA_PARTICLE_EMITTER_GLTF_EXTENSION } from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const report = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const width = canvas.width;
const height = canvas.height;
const format: GPUTextureFormat = 'rgba8unorm';
const usages = {
  color: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  depth: GPUTextureUsage.RENDER_ATTACHMENT,
};

function check(value: unknown, message: string): asserts value {
  if (!value) throw new Error(message);
}
function align4(value: number): number { return (value + 3) & ~3; }

function makeGeneratedGlb(): Uint8Array {
  const bin = new ArrayBuffer(56);
  const floats = new Float32Array(bin);
  floats.set([0, 1], 0);
  floats.set([-0.45, 0, 0.5, -0.1, 0, 0.5], 2);
  floats.set([0.45, 0, 0.5, 0.1, 0, 0.5], 8);
  const emitter = (seed: number) => ({
    capacity: 1,
    batchCapacity: 1,
    config: {
      seed, shape: 'point', origin: [0,0,0], radius: 0, direction: [0,1,0],
      speed: { min: 0, max: 0 }, lifetime: { min: 3, max: 3 },
    },
  });
  const documentData = {
    asset: { version: '2.0' },
    extensionsUsed: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    extensionsRequired: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 8 },
      { buffer: 0, byteOffset: 8, byteLength: 24 },
      { buffer: 0, byteOffset: 32, byteLength: 24 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
      { bufferView: 1, componentType: 5126, count: 2, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 2, type: 'VEC3' },
    ],
    nodes: [
      { name: 'left alpha emitter', translation: [-0.45,0,0.5], extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(501) } },
      { name: 'right additive emitter', translation: [0.45,0,0.5], extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(902) } },
    ],
    scenes: [{ nodes: [0,1] }],
    scene: 0,
    animations: [{
      samplers: [
        { input: 0, output: 1, interpolation: 'LINEAR' },
        { input: 0, output: 2, interpolation: 'LINEAR' },
      ],
      channels: [
        { sampler: 0, target: { node: 0, path: 'translation' } },
        { sampler: 1, target: { node: 1, path: 'translation' } },
      ],
    }],
  };
  const json = new TextEncoder().encode(JSON.stringify(documentData));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, total, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(new Uint8Array(bin), binHeader + 8);
  return bytes;
}

function colorPixel(data: Uint8Array, x: number, y: number, bytesPerRow: number): [number, number, number, number] {
  const offset = y * bytesPerRow + x * 4;
  return [data[offset]! / 255, data[offset + 1]! / 255, data[offset + 2]! / 255, data[offset + 3]! / 255];
}
function near(actual: number, expected: number, epsilon: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > epsilon) {
    throw new Error(label + ': expected ' + expected + ' ± ' + epsilon + ', got ' + actual);
  }
}
function centerX(ndcX: number): number { return Math.floor((ndcX * 0.5 + 0.5) * width); }

async function clearAttachments(
  device: GPUDevice,
  color: GPUTextureView,
  depth: GPUTextureView,
  depthValue: number,
): Promise<void> {
  const encoder = device.createCommandEncoder({ label: 'clear billboard fixture attachments' });
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: color, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depth, depthClearValue: depthValue, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pass.end();
  device.queue.submit([encoder.finish()]);
}

async function readBufferOnce(device: GPUDevice, source: GPUBuffer, size: number, label: string): Promise<Uint8Array> {
  const staging = device.createBuffer({ label, size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder({ label: label + ' copy' });
    encoder.copyBufferToBuffer(source, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    return bytes;
  } finally {
    try { if (staging.mapState === 'mapped') staging.unmap(); } catch { /* cleanup continues */ }
    staging.destroy();
  }
}

async function readPixels(device: GPUDevice, color: GPUTexture): Promise<{ bytes: Uint8Array; bytesPerRow: number }> {
  const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
  const staging = device.createBuffer({
    label: 'billboard fixture occasional pixel readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'billboard fixture readback' });
    encoder.copyTextureToBuffer({ texture: color }, { buffer: staging, bytesPerRow, rowsPerImage: height }, { width, height });
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    return { bytes, bytesPerRow };
  } finally {
    try { if (staging.mapState === 'mapped') staging.unmap(); } catch { /* cleanup continues */ }
    staging.destroy();
  }
}

let runtime: TerraGltfParticleEmitterRuntime | undefined;
let renderer: TerraParticleBillboardRenderer | undefined;
let colorTexture: GPUTexture | undefined;
let depthTexture: GPUTexture | undefined;
let device: GPUDevice | undefined;
let result = 'FAIL';

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  device = await adapter.requestDevice();

  const generatedGlb = makeGeneratedGlb();
  runtime = await createTerraGltfParticleEmitterRuntime(device, generatedGlb, {
    maxEmitters: 2, maxTotalParticles: 2, maxTotalBufferBytes: 64 * 1024,
  });
  check(runtime.status === 'ready', 'generated GLB runtime failed: ' + runtime.reason);
  check(runtime.bindings.length === 2, 'generated scene must contain two independent emitters');

  renderer = await createTerraParticleBillboardRenderer(device, {
    colorFormat: format, depthFormat: 'depth24plus', maxEmitters: 2, maxParticles: 4, maxBillboardRadius: 0.25,
    depthSortAlpha: true, maxSortingBytes: 64 * 1024,
  });
  check(await renderer.bindScene(runtime.bindings), 'renderer refused runtime state buffers: ' + renderer.reason);

  colorTexture = device.createTexture({
    label: 'billboard fixture color',
    size: [width, height],
    format,
    usage: usages.color,
  });
  depthTexture = device.createTexture({
    label: 'billboard fixture depth',
    size: [width, height],
    format: 'depth24plus',
    usage: usages.depth,
  });
  const colorView = colorTexture.createView();
  const depthView = depthTexture.createView();
  const camera = {
    viewProjection: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
    right: [1,0,0] as const,
    up: [0,1,0] as const,
    width, height,
  };
  const appearances = new Map([
    [0, { color: [1,0.1,0.05,0.5] as const, radius: 0.14, blendMode: 'alpha' as const }],
    [1, { color: [0.05,0.2,1,0.65] as const, radius: 0.14, blendMode: 'additive' as const }],
  ]);
  const spawned = runtime.stepAt(0, 0, new Map([[0,1],[1,1]]));
  check(spawned.mode === 'particle-emitters', 'compute spawn did not return renderable state');
  await clearAttachments(device, colorView, depthView, 1);
  const firstDraw = renderer.render(spawned, colorView, depthView, camera, appearances);
  check(firstDraw.mode === 'rendered' && firstDraw.drawCalls === 2 && firstDraw.particleInstances === 2,
    'expected two GPU emitter billboard draws, got ' + JSON.stringify(firstDraw));
  let pixels = await readPixels(device, colorTexture);
  const leftStart = colorPixel(pixels.bytes, centerX(-0.45), Math.floor(height / 2), pixels.bytesPerRow);
  const rightStart = colorPixel(pixels.bytes, centerX(0.45), Math.floor(height / 2), pixels.bytesPerRow);
  check(leftStart[0] > 0.35 && leftStart[0] > leftStart[2] * 2, 'alpha emitter red billboard was not visible: ' + leftStart.join(','));
  check(rightStart[2] > 0.45 && rightStart[2] > rightStart[0] * 2, 'additive emitter blue billboard was not visible: ' + rightStart.join(','));

  const moved = runtime.updateAt(0.5);
  await clearAttachments(device, colorView, depthView, 1);
  const movedDraw = renderer.render(moved, colorView, depthView, camera, appearances);
  check(movedDraw.mode === 'rendered', 'animated frame did not render: ' + movedDraw.reason);
  pixels = await readPixels(device, colorTexture);
  const leftMoved = colorPixel(pixels.bytes, centerX(-0.275), Math.floor(height / 2), pixels.bytesPerRow);
  const rightMoved = colorPixel(pixels.bytes, centerX(0.275), Math.floor(height / 2), pixels.bytesPerRow);
  const leftOld = colorPixel(pixels.bytes, centerX(-0.45), Math.floor(height / 2), pixels.bytesPerRow);
  const rightOld = colorPixel(pixels.bytes, centerX(0.45), Math.floor(height / 2), pixels.bytesPerRow);
  check(leftMoved[0] > 0.35 && rightMoved[2] > 0.45, 'GPU billboards did not follow animated GLB node transforms');
  check(leftOld[0] < 0.08 && rightOld[2] < 0.08, 'old emitter positions remained visible after node animation');

  await clearAttachments(device, colorView, depthView, 0.4);
  const occluded = renderer.render(moved, colorView, depthView, camera, appearances);
  check(occluded.mode === 'rendered', 'depth-tested frame failed: ' + occluded.reason);
  pixels = await readPixels(device, colorTexture);
  const blocked = colorPixel(pixels.bytes, centerX(-0.275), Math.floor(height / 2), pixels.bytesPerRow);
  near(blocked[0], 0, 0.02, 'particle behind depth occluder red');
  near(blocked[2], 0, 0.02, 'particle behind depth occluder blue');

  const sortStateBytes = new ArrayBuffer(4 * 48);
  const sortStateView = new DataView(sortStateBytes);
  [0.2, 0.8, 0.8, 0.4].forEach((z, index) => {
    const offset = index * 48;
    sortStateView.setFloat32(offset + 8, z, true);
    sortStateView.setFloat32(offset + 12, 1, true);
    sortStateView.setFloat32(offset + 36, 1, true);
    sortStateView.setUint32(offset + 40, index === 3 ? 0 : 1, true);
  });
  const sortState = device.createBuffer({
    label: 'fixture synthetic sort state', size: sortStateBytes.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  try {
    device.queue.writeBuffer(sortState, 0, new Uint8Array(sortStateBytes));
    const sortBinding = {
      nodeIndex: 12, capacity: 4, batchCapacity: 4,
      config: {} as never, stateBuffer: sortState,
    };
    check(await renderer.bindScene([sortBinding]), 'renderer rejected synthetic sort probe: ' + renderer.reason);
    const sortFrame = {
      mode: 'particle-emitters', status: 'ready',
      emitters: [{ nodeIndex: 12, capacity: 4, stateBuffer: sortState,
        worldMatrix: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1] },
      ],
    } as never;
    const sortedDraw = renderer.render(sortFrame, colorView, depthView, camera, new Map([
      [12, { color: [0.7,0.3,0.1,0.5] as const, radius: 0.1, blendMode: 'alpha' as const }],
    ]));
    check(sortedDraw.mode === 'rendered', 'GPU sort probe draw failed: ' + sortedDraw.reason);
    const sortedItems = renderer.getSortedItemsBufferForDiagnostics(12);
    check(sortedItems, 'GPU sort scratch buffer is unavailable');
    const sortedBytes = await readBufferOnce(device, sortedItems, 4 * 16, 'particle sort ordering diagnostic');
    const sortedView = new DataView(sortedBytes.buffer);
    const actualOrder = Array.from({ length: 4 }, (_, index) => sortedView.getUint32(index * 16 + 8, true));
    const actualBuckets = Array.from({ length: 4 }, (_, index) => sortedView.getUint32(index * 16, true));
    const actualDepths = Array.from({ length: 4 }, (_, index) => sortedView.getFloat32(index * 16 + 4, true));
    const expectedOrder = sortTerraParticleBillboardDepthsCpu([0.2, 0.8, 0.8, null]);
    check(JSON.stringify(actualOrder) === JSON.stringify(expectedOrder),
      'GPU far-to-near/tie/inactive order mismatch: expected ' + expectedOrder.join(',') + ', got ' + actualOrder.join(','));
    check(JSON.stringify(actualBuckets) === JSON.stringify([0, 0, 0, 1]),
      'inactive particle was not placed in the final safe bucket: ' + actualBuckets.join(','));
    actualDepths.slice(0, 3).forEach((depth, index) => near(depth, [0.8,0.8,0.2][index]!, 1e-6, 'GPU sorted clip depth ' + index));
  } finally { sortState.destroy(); }

  const batchStateA = new ArrayBuffer(3 * 48);
  const batchViewA = new DataView(batchStateA);
  [0.15, 0.85, 0.85].forEach((z, index) => {
    const offset = index * 48;
    batchViewA.setFloat32(offset + 8, z, true);
    batchViewA.setFloat32(offset + 12, 1, true);
    batchViewA.setFloat32(offset + 36, 1, true);
    batchViewA.setUint32(offset + 40, 1, true);
  });
  const batchStateB = new ArrayBuffer(2 * 48);
  const batchViewB = new DataView(batchStateB);
  [0.7, 0.25].forEach((z, index) => {
    const offset = index * 48;
    batchViewB.setFloat32(offset + 8, z, true);
    batchViewB.setFloat32(offset + 12, 1, true);
    batchViewB.setFloat32(offset + 36, 1, true);
    batchViewB.setUint32(offset + 40, 1, true);
  });
  const batchBufferA = device.createBuffer({
    label: 'fixture batched emitter A', size: batchStateA.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const batchBufferB = device.createBuffer({
    label: 'fixture batched emitter B', size: batchStateB.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  try {
    device.queue.writeBuffer(batchBufferA, 0, new Uint8Array(batchStateA));
    device.queue.writeBuffer(batchBufferB, 0, new Uint8Array(batchStateB));
    const batchBindings = [
      { nodeIndex: 20, capacity: 3, batchCapacity: 3, config: {} as never, stateBuffer: batchBufferA },
      { nodeIndex: 21, capacity: 2, batchCapacity: 2, config: {} as never, stateBuffer: batchBufferB },
    ];
    check(await renderer.bindScene(batchBindings), 'batched range setup failed: ' + renderer.reason);
    const batchFrame = {
      mode: 'particle-emitters', status: 'ready',
      emitters: batchBindings.map(binding => ({
        nodeIndex: binding.nodeIndex, capacity: binding.capacity, stateBuffer: binding.stateBuffer,
        worldMatrix: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      })),
    } as never;
    const batchDraw = renderer.render(batchFrame, colorView, depthView, camera, new Map([
      [20, { color: [1,0.3,0.1,0.4] as const, radius: 0.08, blendMode: 'alpha' as const }],
      [21, { color: [0.1,0.5,1,0.4] as const, radius: 0.08, blendMode: 'alpha' as const }],
    ]));
    check(batchDraw.mode === 'rendered', 'batched emitter frame failed: ' + batchDraw.reason);
    const sharedItems = renderer.getSortedItemsBufferForDiagnostics(20);
    check(sharedItems && renderer.getSortedItemsBufferForDiagnostics(21) === sharedItems,
      'batched emitters must share the bounded scratch item buffer');
    const batchBytes = await readBufferOnce(device, sharedItems, 6 * 16, 'batched emitter range diagnostic');
    const batchData = new DataView(batchBytes.buffer);
    const firstOrder = Array.from({ length: 4 }, (_, index) => batchData.getUint32(index * 16 + 8, true));
    const firstDepth = Array.from({ length: 3 }, (_, index) => batchData.getFloat32(index * 16 + 4, true));
    check(JSON.stringify(firstOrder) === JSON.stringify([1,2,0,0xffffffff]),
      'emitter A sorted range crossed into emitter B: ' + firstOrder.join(','));
    firstDepth.forEach((value, index) => near(value, [0.85,0.85,0.15][index]!, 1e-6, 'batched emitter A depth ' + index));
    const secondOrder = Array.from({ length: 2 }, (_, index) => batchData.getUint32((4 + index) * 16 + 8, true));
    const secondDepth = Array.from({ length: 2 }, (_, index) => batchData.getFloat32((4 + index) * 16 + 4, true));
    check(JSON.stringify(secondOrder) === JSON.stringify([0,1]),
      'emitter B did not keep independent local indices: ' + secondOrder.join(','));
    secondDepth.forEach((value, index) => near(value, [0.7,0.25][index]!, 1e-6, 'batched emitter B depth ' + index));
  } finally {
    batchBufferA.destroy();
    batchBufferB.destroy();
  }

  const text = [
    'PASS: generated GLB → two runtime emitters → GPU billboard renderer',
    'Alpha red and additive blue draws are sampled at separated transforms; GPU far-to-near sort, equal-depth index tie, and inactive-last ordering match the CPU oracle.',
    'A separate two-alpha-emitter probe checks batched shared-stage sorting preserves adjacent independent item ranges and emitter-local indices.',
    'Depth sorting is opt-in and per emitter only; scene binding order remains approximate between emitters. Additive bypasses sorting.',
    'Animated nodes moved both GPU billboards between elapsed times 0 and 0.5 s; depth test rejected quads behind a prefilled depth value.',
    'Runtime particle state is not read back. The fixture copies only the bounded sort-item diagnostic buffer and sampled color.',
    'No shadows, viewer integration, benchmark, or performance claim. Alpha source-over across emitters is not guaranteed.',
    'GPU adapter: ' + adapter.info.vendor + ' / ' + adapter.info.architecture,
  ].join('\n');
  result = text;
}

try {
  await run();
} catch (error) {
  result = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
} finally {
  if (renderer) { try { await renderer.dispose(); } catch { /* cleanup */ } }
  if (runtime) { try { await runtime.dispose(); } catch { /* cleanup */ } }
  try { colorTexture?.destroy(); } catch { /* cleanup */ }
  try { depthTexture?.destroy(); } catch { /* cleanup */ }
  try { device?.destroy(); } catch { /* cleanup */ }
  report.textContent = result;
  document.documentElement.dataset.result = result.startsWith('PASS') ? 'pass' : 'fail';
}
