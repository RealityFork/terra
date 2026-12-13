import { createTerraParticleBillboardRenderer, type TerraParticleBillboardRenderer } from '../src/terra/particles/particle-billboard-renderer.ts';
import type { TerraGltfParticleEmitterSceneFrame } from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const report = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const width = canvas.width;
const height = canvas.height;
const FORMAT: GPUTextureFormat = 'rgba8unorm';
const DEPTH_FORMAT: GPUTextureFormat = 'depth32float';

function check(value: unknown, message: string): asserts value {
  if (!value) throw new Error(message);
}
function near(actual: number, expected: number, tolerance: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': expected ' + expected + ' ± ' + tolerance + ', got ' + actual);
  }
}
async function readPixel(device: GPUDevice, texture: GPUTexture, x: number, y: number): Promise<number[]> {
  const bytesPerRow = 256;
  const buffer = device.createBuffer({
    label: 'soft-particle fixture pixel readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow, rowsPerImage: height }, { width, height });
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const data = new Uint8Array(buffer.getMappedRange());
    const offset = y * bytesPerRow + x * 4;
    const result = [data[offset]! / 255, data[offset + 1]! / 255, data[offset + 2]! / 255, data[offset + 3]! / 255];
    buffer.unmap();
    return result;
  } finally {
    try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* cleanup continues */ }
    buffer.destroy();
  }
}
function clearFrame(device: GPUDevice, colorView: GPUTextureView, depthView: GPUTextureView, depth: number): void {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: colorView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depthView, depthClearValue: depth, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pass.end();
  device.queue.submit([encoder.finish()]);
}

let device: GPUDevice | undefined;
let renderer: TerraParticleBillboardRenderer | undefined;
let particleBuffer: GPUBuffer | undefined;
let colorTexture: GPUTexture | undefined;
let depthTexture: GPUTexture | undefined;
let result = 'FAIL';

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  device = await adapter.requestDevice();

  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  try {
    renderer = await createTerraParticleBillboardRenderer(device, {
      colorFormat: FORMAT, depthFormat: DEPTH_FORMAT, softDepthFade: true, maxEmitters: 1, maxParticles: 1,
      maxBillboardRadius: 0.3,
    });
    particleBuffer = device.createBuffer({
      label: 'soft-particle fixture single state',
      size: 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const state = new ArrayBuffer(48);
    const view = new DataView(state);
    view.setFloat32(0, 0, true);
    view.setFloat32(4, 0, true);
    view.setFloat32(8, 0.5, true);
    view.setFloat32(12, 1, true);
    view.setFloat32(32, 0, true);
    view.setFloat32(36, 2, true);
    view.setUint32(40, 1, true);
    view.setUint32(44, 0, true);
    device.queue.writeBuffer(particleBuffer, 0, state);

    colorTexture = device.createTexture({
      label: 'soft-particle fixture color',
      size: [width, height, 1],
      format: FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    depthTexture = device.createTexture({
      label: 'soft-particle fixture forward-Z sampleable depth',
      size: [width, height, 1],
      format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const colorView = colorTexture.createView();
    const depthView = depthTexture.createView();
    const binding = {
      nodeIndex: 0, capacity: 1, batchCapacity: 1, config: {} as never, stateBuffer: particleBuffer,
    };
    const frame: TerraGltfParticleEmitterSceneFrame = {
      mode: 'particle-emitters', status: 'ready',
      emitters: [{ nodeIndex: 0, capacity: 1, stateBuffer: particleBuffer,
        worldMatrix: Object.freeze([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]) }],
    };
    check(await renderer.bindScene([binding]), 'renderer bind failed: ' + renderer.reason);
    check(await renderer.bindSoftDepthView(depthView), 'soft depth bind failed: ' + renderer.reason);
    const camera = {
      viewProjection: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      right: [1,0,0] as const, up: [0,1,0] as const, width, height,
    };
    const color = [1, 0.1, 0.05, 0.8] as const;
    const baselineAppearance = new Map([[0, { color, radius: 0.3 }]]);
    const softAppearance = new Map([[0, { color, radius: 0.3, softDepthFadeRange: 0.05 }]]);

    clearFrame(device, colorView, depthView, 1);
    check(renderer.render(frame, colorView, depthView, camera, baselineAppearance).mode === 'rendered',
      'baseline draw on clear depth failed');
    const clearPixel = await readPixel(device, colorTexture, width >> 1, height >> 1);
    near(clearPixel[0]!, 0.8, 0.035, 'forward-Z clear depth preserves full baseline opacity');

    clearFrame(device, colorView, depthView, 0.505);
    check(renderer.render(frame, colorView, depthView, camera, baselineAppearance).mode === 'rendered',
      'baseline draw just in front of depth failed');
    const hardPixel = await readPixel(device, colorTexture, width >> 1, height >> 1);
    near(hardPixel[0]!, 0.8, 0.035, 'soft option absent preserves un-faded baseline');

    clearFrame(device, colorView, depthView, 0.505);
    check(renderer.render(frame, colorView, depthView, camera, softAppearance).mode === 'rendered',
      'soft draw just in front of depth failed');
    const fadedPixel = await readPixel(device, colorTexture, width >> 1, height >> 1);
    near(fadedPixel[0]!, 0.08, 0.035, 'normalized clip-depth gap 0.005 / range 0.05');

    clearFrame(device, colorView, depthView, 0.49);
    check(renderer.render(frame, colorView, depthView, camera, softAppearance).mode === 'rendered',
      'occluded soft draw should complete');
    const blockedPixel = await readPixel(device, colorTexture, width >> 1, height >> 1);
    near(blockedPixel[0]!, 0, 0.02, 'particle behind scene depth remains depth-tested');

    result = 'PASS\n' +
      'same depth view is sampled in the soft pipeline and attached read-only; no writable depth alias.\n' +
      'Forward-Z clear depth=1 preserves baseline. Depth=.505 over particle z=.5 fades RGB≈.08; depth=.49 occludes.\n' +
      'Fade range is normalized clip-depth units, not camera/world distance. Standalone renderer only.';
  } finally {
    const validation = device.popErrorScope();
    const oom = device.popErrorScope();
    const [validationError, oomError] = await Promise.all([validation, oom]);
    if (validationError || oomError) {
      throw new Error('WebGPU validation/OOM: ' + (validationError?.message ?? oomError?.message ?? 'unknown error'));
    }
  }
}

try {
  await run();
} catch (error) {
  result = 'FAIL\n' + (error instanceof Error ? error.message : String(error));
} finally {
  try { await renderer?.dispose(); } catch { /* cleanup continues */ }
  try { await device?.queue.onSubmittedWorkDone(); } catch { /* cleanup after loss */ }
  try { particleBuffer?.destroy(); } catch { /* cleanup continues */ }
  try { colorTexture?.destroy(); } catch { /* cleanup continues */ }
  try { depthTexture?.destroy(); } catch { /* cleanup continues */ }
  try { device?.destroy(); } catch { /* cleanup continues */ }
  report.textContent = result;
}
