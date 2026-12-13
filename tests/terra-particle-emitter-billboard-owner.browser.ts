import {
  createTerraParticleBillboardOwner,
  type TerraParticleBillboardOwner,
} from '../src/terra/gltf/gltf-particle-emitter-billboard-owner.ts';
import { TERRA_PARTICLE_EMITTER_GLTF_EXTENSION } from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const report = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const softFadeToggle = document.querySelector<HTMLInputElement>('#soft-fade')!;
const observedRate = document.querySelector<HTMLOutputElement>('#observed-rate')!;
const width = canvas.width;
const height = canvas.height;
const colorFormat: GPUTextureFormat = 'rgba8unorm';
const depthFormat: GPUTextureFormat = 'depth24plus';
const demoDepthPlane = 0.505;

function check(value: unknown, message: string): asserts value {
  if (!value) throw new Error(message);
}
function align4(value: number): number { return (value + 3) & ~3; }
function near(actual: number, expected: number, tolerance: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': expected ' + expected + ' ± ' + tolerance + ', got ' + actual);
  }
}
function pixelX(x: number): number { return Math.floor((x * 0.5 + 0.5) * width); }
function makeGlb(startOffset = 0): Uint8Array<ArrayBuffer> {
  const bin = new Uint8Array(56);
  const view = new DataView(bin.buffer);
  view.setFloat32(0, 0, true);
  view.setFloat32(4, 1, true);
  const firstStart = [-0.42 + startOffset, 0, 0.5];
  const firstEnd = [-0.25 + startOffset, 0, 0.5];
  const secondStart = [0.42 + startOffset, 0, 0.5];
  const secondEnd = [0.25 + startOffset, 0, 0.5];
  [firstStart, firstEnd, secondStart, secondEnd].forEach((values, sample) => {
    values.forEach((value, axis) => view.setFloat32(8 + sample * 12 + axis * 4, value, true));
  });
  const emitter = (seed: number) => ({
    capacity: 16,
    batchCapacity: 8,
    config: {
      seed, shape: 'point', origin: [0,0,0], radius: 0, direction: [0,0,1],
      speed: { min: 0, max: 0 }, lifetime: { min: 4, max: 4 },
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
      { name: 'Alpha emitter', translation: firstStart, extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(511) } },
      { name: 'Additive emitter', translation: secondStart, extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(907) } },
    ],
    scenes: [{ name: 'Two emitter scene', nodes: [0,1] }],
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
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(new ArrayBuffer(totalLength));
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return bytes;
}
function makeBytes(byteLength: number): Uint8Array<ArrayBuffer> {
  return new Uint8Array(new ArrayBuffer(byteLength));
}
async function readPixels(device: GPUDevice, texture: GPUTexture): Promise<{ bytes: Uint8Array<ArrayBuffer>; bytesPerRow: number }> {
  const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
  const staging = device.createBuffer({
    label: 'two-emitter owner browser readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'read two-emitter owner pixels' });
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: staging, bytesPerRow, rowsPerImage: height },
      { width, height },
    );
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const result = new Uint8Array(new ArrayBuffer(bytesPerRow * height));
    result.set(new Uint8Array(staging.getMappedRange()));
    staging.unmap();
    return { bytes: result, bytesPerRow };
  } finally {
    try { if (staging.mapState === 'mapped') staging.unmap(); } catch {}
    staging.destroy();
  }
}
function sample(
  pixels: { bytes: Uint8Array<ArrayBuffer>; bytesPerRow: number },
  x: number,
  y = Math.floor(height / 2),
): [number, number, number, number] {
  const offset = y * pixels.bytesPerRow + x * 4;
  return [pixels.bytes[offset]! / 255, pixels.bytes[offset + 1]! / 255, pixels.bytes[offset + 2]! / 255, pixels.bytes[offset + 3]! / 255];
}
async function clear(
  device: GPUDevice,
  color: GPUTextureView,
  depth: GPUTextureView,
  depthValue = 1,
): Promise<void> {
  const encoder = device.createCommandEncoder({ label: 'clear two-emitter owner attachments' });
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: color, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depth, depthClearValue: depthValue, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pass.end();
  device.queue.submit([encoder.finish()]);
}

let device: GPUDevice | undefined;
let canvasContext: GPUCanvasContext | undefined;
let owner: TerraParticleBillboardOwner | undefined;
let colorTexture: GPUTexture | undefined;
let depthTexture: GPUTexture | undefined;
let demoColorView: GPUTextureView | undefined;
let demoDepthView: GPUTextureView | undefined;
let demoCamera: { viewProjection: number[]; right: readonly [number, number, number]; up: readonly [number, number, number]; width: number; height: number } | undefined;
let interactiveFrame = 0;
let cleanupStarted = false;
let result = 'FAIL';
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  device = await adapter.requestDevice();
  const gpu = device;
  const context = canvas.getContext('webgpu');
  check(context !== null, 'WebGPU canvas context is unavailable');
  canvasContext = context;
  context.configure({ device: gpu, format: colorFormat, alphaMode: 'opaque' });
  let openedScopes = 0;
  const pushScopes = (): void => {
    gpu.pushErrorScope('validation'); openedScopes += 1;
    gpu.pushErrorScope('out-of-memory'); openedScopes += 1;
  };
  pushScopes();
  try {
    owner = await createTerraParticleBillboardOwner(gpu, makeGlb(), {
      maxEmitters: 2,
      maxTotalParticles: 32,
      runtime: { loop: true, maxEmitters: 2, maxTotalParticles: 32, maxTotalBufferBytes: 64 * 1024 },
      renderer: {
        colorFormat,
        depthFormat,
        maxEmitters: 2,
        maxParticles: 32,
        maxBillboardRadius: 0.25,
        depthSortAlpha: false,
        softDepthFade: true,
      },
    });
    check(owner.status === 'ready' && owner.emitterCount === 2, 'owner did not bind two independent emitters: ' + owner.reason);
    colorTexture = gpu.createTexture({
      label: 'two-emitter owner RGBA color',
      size: [width, height],
      format: colorFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    depthTexture = gpu.createTexture({
      label: 'two-emitter owner depth',
      size: [width, height],
      format: depthFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const colorView = colorTexture.createView();
    const depthView = depthTexture.createView();
    demoColorView = colorView;
    demoDepthView = depthView;
    check(await owner.bindSoftDepthView(depthView), 'soft depth view binding failed: ' + owner.reason);
    const camera = {
      viewProjection: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      right: [1,0,0] as const,
      up: [0,1,0] as const,
      width, height,
    };
    demoCamera = camera;
    const appearances = new Map([
      [0, { color: [1,0.12,0.04,0.5] as const, radius: 0.12, blendMode: 'alpha' as const }],
      [1, { color: [0.03,0.18,1,0.65] as const, radius: 0.12, blendMode: 'additive' as const }],
    ]);
    await clear(gpu, colorView, depthView);
    const first = owner.submitFrame({
      timeSeconds: 0,
      dt: 0.01,
      spawnCounts: new Map([[0,4],[1,4]]),
      camera, colorView, depthView, appearances,
    });
    check(first.mode === 'rendered' && first.simulationSubmitted && first.billboard?.drawCalls === 2,
      'first frame must compute then draw both emitter bindings: ' + first.reason);
    let pixels = await readPixels(gpu, colorTexture);
    const left = sample(pixels, pixelX(-0.42));
    const right = sample(pixels, pixelX(0.42));
    check(left[0] > 0.25 && left[0] > left[2] * 3, 'source-over alpha emitter was not visible at its node transform: ' + left.join(','));
    check(right[2] > 0.55 && right[2] > right[0] * 3, 'additive emitter was not visible at its node transform: ' + right.join(','));

    await clear(gpu, colorView, depthView);
    const moved = owner.submitFrame({
      timeSeconds: 0.5,
      dt: 0.01,
      camera, colorView, depthView, appearances,
    });
    check(moved.mode === 'rendered' && moved.billboard?.drawCalls === 2, 'animated owner frame failed: ' + moved.reason);
    pixels = await readPixels(gpu, colorTexture);
    const leftMoved = sample(pixels, pixelX(-0.335));
    const rightMoved = sample(pixels, pixelX(0.335));
    check(leftMoved[0] > 0.25 && rightMoved[2] > 0.55, 'billboards did not follow animated GLB node transforms');

    await clear(gpu, colorView, depthView, 0.25);
    const occluded = owner.submitFrame({
      timeSeconds: 0.75,
      dt: 0.01,
      camera, colorView, depthView, appearances,
    });
    check(occluded.mode === 'rendered', 'depth-tested owner frame failed: ' + occluded.reason);
    pixels = await readPixels(gpu, colorTexture);
    const blockedLeft = sample(pixels, pixelX(-0.2925));
    const blockedRight = sample(pixels, pixelX(0.2925));
    near(blockedLeft[0], 0, 0.02, 'depth-blocked alpha emitter red');
    near(blockedRight[2], 0, 0.02, 'depth-blocked additive emitter blue');

    await clear(gpu, colorView, depthView);
    check(await owner.replaceScene(makeGlb(0.12)), 'candidate GLB scene replacement failed: ' + owner.reason);
    const replacement = owner.submitFrame({
      timeSeconds: 0,
      dt: 0.01,
      spawnCounts: new Map([[0,4],[1,4]]),
      camera, colorView, depthView, appearances,
    });
    check(replacement.mode === 'rendered' && replacement.billboard?.drawCalls === 2, 'replacement scene did not rebind both emitters');
    pixels = await readPixels(gpu, colorTexture);
    const replacedLeft = sample(pixels, pixelX(-0.30));
    const replacedRight = sample(pixels, pixelX(0.54));
    check(replacedLeft[0] > 0.25 && replacedRight[2] > 0.55, 'replacement runtime and renderer binding did not move both emitters');

    await gpu.queue.onSubmittedWorkDone();
    result = 'PASS';
  } finally {
    const pops: Array<Promise<GPUError | null>> = [];
    while (openedScopes > 0) { openedScopes -= 1; pops.push(gpu.popErrorScope()); }
    const errors = await Promise.all(pops);
    const firstError = errors.find(error => error !== null);
    if (firstError) throw new Error('GPU validation/OOM scope error: ' + firstError.message);
  }
}
function interactiveAppearances(): Map<number, { color: readonly [number, number, number, number]; radius: number; blendMode: 'alpha' | 'additive'; softDepthFadeRange?: number }> {
  const soft = softFadeToggle.checked;
  return new Map([
    [0, { color: [1,0.12,0.04,0.5] as const, radius: 0.12, blendMode: 'alpha' as const,
      ...(soft ? { softDepthFadeRange: 0.05 } : {}) }],
    [1, { color: [0.03,0.18,1,0.65] as const, radius: 0.12, blendMode: 'additive' as const,
      ...(soft ? { softDepthFadeRange: 0.05 } : {}) }],
  ]);
}

function startInteractive(): void {
  let previousTimestamp = 0;
  let elapsedSeconds = 0;
  let rateWindowStart = 0;
  let callbacks = 0;
  const draw = (timestamp: number): void => {
    if (!device || !canvasContext || !owner || !demoDepthView || !demoCamera || owner.status !== 'ready') {
      report.textContent = 'Paused · ' + (owner?.reason ?? 'GPU resources are unavailable.');
      return;
    }
    const dt = previousTimestamp === 0 ? 1 / 60 : Math.min(0.05, Math.max(0, (timestamp - previousTimestamp) / 1000));
    previousTimestamp = timestamp;
    elapsedSeconds += dt;
    if (rateWindowStart === 0) rateWindowStart = timestamp;
    callbacks += 1;
    if (timestamp - rateWindowStart >= 1000) {
      observedRate.value = `Observed RAF rate: ${callbacks} callbacks/s · browser schedule, not GPU timing`;
      callbacks = 0;
      rateWindowStart = timestamp;
    }

    // Present into the canvas. The fixed forward-Z depth plane makes the soft-fade control visible without a scene renderer.
    const colorView = canvasContext.getCurrentTexture().createView();
    void clear(device, colorView, demoDepthView, demoDepthPlane);
    const submitted = owner.submitFrame({
      timeSeconds: elapsedSeconds,
      dt,
      spawnCounts: new Map([[0, 1], [1, 1]]),
      camera: demoCamera,
      colorView,
      depthView: demoDepthView,
      appearances: interactiveAppearances(),
    });
    if (submitted.mode !== 'rendered') {
      report.textContent = 'Frame fallback · ' + (submitted.reason ?? owner.reason ?? 'unknown reason');
    } else if (report.dataset.result === 'pass') {
      report.textContent = 'Ready · two independent emitters, animated nodes, same-queue simulation and billboards; no per-frame CPU readback.';
    }
    interactiveFrame = requestAnimationFrame(draw);
  };
  interactiveFrame = requestAnimationFrame(draw);
}

async function cleanup(): Promise<void> {
  if (cleanupStarted) return;
  cleanupStarted = true;
  if (interactiveFrame !== 0) cancelAnimationFrame(interactiveFrame);
  try { await owner?.dispose(); } catch { /* cleanup continues */ }
  try { await device?.queue.onSubmittedWorkDone(); } catch { /* cleanup after loss */ }
  try { canvasContext?.unconfigure(); } catch { /* cleanup continues */ }
  try { colorTexture?.destroy(); } catch { /* cleanup continues */ }
  try { depthTexture?.destroy(); } catch { /* cleanup continues */ }
  try { device?.destroy(); } catch { /* cleanup continues */ }
}

window.addEventListener('beforeunload', () => { void cleanup(); });

void run().then(() => {
  report.textContent = 'Ready · both emitters passed scene, animation, depth, and replacement checks. Interactive frames use the same queue; no per-frame CPU readback.';
  report.dataset.result = 'pass';
  observedRate.value = 'Observed RAF rate: —';
  startInteractive();
}).catch(async error => {
  await cleanup();
  report.textContent = 'FAIL · ' + (error instanceof Error ? error.stack ?? error.message : String(error));
  report.dataset.result = 'fail';
});
