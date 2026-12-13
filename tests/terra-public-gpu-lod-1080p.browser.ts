import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildPublicGpuLodScaleGlb } from './terra-public-gpu-lod-scale-fixture.ts';
import { compareScaleRgbPixels } from './terra-public-gpu-lod-scale-image-difference.ts';
import { balancedLodSchedule, LONG_SAMPLES_PER_MODE, LONG_WARMUPS_PER_MODE,
  summarizeLongWallSamples, type BenchmarkLodMode } from './terra-public-gpu-lod-1080p-plan.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const download = document.querySelector<HTMLAnchorElement>('#download')!;
const canvases: Record<BenchmarkLodMode, HTMLCanvasElement> = {
  legacy: document.querySelector<HTMLCanvasElement>('#legacy')!,
  compact: document.querySelector<HTMLCanvasElement>('#compact')!,
};
const DEADLINE_MS = 300_000, CLEANUP_MS = 5_000;
let reportUrl: string | undefined;

async function capture(canvas: HTMLCanvasElement): Promise<Uint8Array> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== 1920 || bitmap.height !== 1080) throw new Error('Captured image dimensions changed');
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback context unavailable');
    context.drawImage(bitmap, 0, 0);
    const pixels = new Uint8Array(context.getImageData(0, 0, bitmap.width, bitmap.height).data);
    let foreground = 0;
    for (let i = 4; i < pixels.length; i += 4) {
      if (Math.abs(pixels[i]! - pixels[0]!) > 2 || Math.abs(pixels[i + 1]! - pixels[1]!) > 2 ||
          Math.abs(pixels[i + 2]! - pixels[2]!) > 2) foreground++;
    }
    if (foreground < 100) throw new Error('Canvas capture is empty or lacks scene pixels');
    return pixels;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; download.hidden = true;
  if (reportUrl) { URL.revokeObjectURL(reportUrl); reportUrl = undefined; }
  output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const deadline = performance.now() + DEADLINE_MS;
    const renderers: Partial<Record<BenchmarkLodMode, TerraStaticGlbRenderer>> = {};
    const samples: Array<{ sequence: number; mode: BenchmarkLodMode; wallMs: number; compacted: boolean }> = [];
    const diagnostics: Partial<Record<BenchmarkLodMode, unknown>> = {};
    const errors: string[] = [];
    const operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    let device: GPUDevice | undefined, cleanupPending = false, backgrounded = document.visibilityState !== 'visible';
    let resultState = 'fail', message = '';
    const onVisibility = () => { if (document.visibilityState !== 'visible') backgrounded = true; };
    document.addEventListener('visibilitychange', onVisibility);
    const bounded = async <T>(start: () => Promise<T>, label: string): Promise<T> => {
      if (backgrounded) throw new Error('Page was backgrounded; measurement is invalid');
      const remaining = deadline - performance.now();
      if (remaining <= 0) throw new Error('Deadline expired before ' + label);
      let timer = 0;
      try {
        const operation = start();
        operations.add(operation);
        void operation.then(() => operations.delete(operation), () => operations.delete(operation));
        return await Promise.race([operation, new Promise<never>((_, reject) => {
          timer = window.setTimeout(() => reject(new Error(label + ' timed out')), remaining);
        })]);
      } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { resultState = 'skip'; message = 'WebGPU unavailable'; return; }
      const adapter = await bounded(() => navigator.gpu.requestAdapter(), 'adapter');
      if (!adapter) { resultState = 'skip'; message = 'No WebGPU adapter'; return; }
      const openingDevice = adapter.requestDevice();
      try { device = await bounded(() => openingDevice, 'device'); }
      catch (error) {
        retirements.push(() => openingDevice.then(late => late.destroy(), () => undefined));
        throw error;
      }
      const sharedDevice = device;
      if (sharedDevice.limits.maxTextureDimension2D < 1920) throw new Error('Device does not support 1920x1080 textures');
      sharedDevice.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void sharedDevice.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      const scene = buildPublicGpuLodScaleGlb();
      let sceneChecksum = 0x811c9dc5;
      for (const byte of scene) sceneChecksum = Math.imul(sceneChecksum ^ byte, 0x01000193) >>> 0;
      for (const mode of ['legacy', 'compact'] as const) {
        const canvas = canvases[mode];
        if (canvas.width !== 1920 || canvas.height !== 1080) throw new Error('Backing-store dimensions changed');
        const opening = createTerraStaticGlbRenderer(canvas, { device: sharedDevice, gpuLod: true,
          ...(mode === 'compact' ? { gpuLodCompaction: true as const } : {}) });
        try { renderers[mode] = await bounded(() => opening, mode + ' renderer setup'); }
        catch (error) {
          retirements.push(() => opening.then(late => late.dispose(), () => undefined));
          throw error;
        }
        await bounded(() => renderers[mode]!.setScene(scene), mode + ' scene');
        if (renderers[mode]!.activeDrawCount !== 1024) throw new Error(mode + ' expected 1,024 draws');
      }
      const fov = 1, near = 0.1, far = 1000, f = 1 / Math.tan(fov / 2), aspect = 1920 / 1080;
      const projection = new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0,
        far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
      const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const frameCounts: Record<BenchmarkLodMode, number> = { legacy: 0, compact: 0 };
      async function render(mode: BenchmarkLodMode, measured: boolean): Promise<void> {
        const renderer = renderers[mode]!;
        if (canvasDimensionsChanged()) throw new Error('Canvas dimensions changed during measurement');
        const start = performance.now();
        const result = await bounded(() => renderer.renderWithGpuLod({
          viewFromWorld: view, projectionFromView: projection, cameraPosition: [0, 0, 0],
          timestampSeconds: ++frameCounts[mode] / 60, verticalFovRadians: fov, nearPlane: near, pixelTolerance: 2,
        }), mode + ' frame');
        if (result.mode !== 'gpu-indirect' ||
            (mode === 'compact' ? result.compacted !== true : result.compacted !== undefined)) {
          throw new Error(mode + ' path mismatch: ' + JSON.stringify(result));
        }
        await bounded(() => sharedDevice.queue.onSubmittedWorkDone(), mode + ' queue completion');
        const wallMs = performance.now() - start;
        if (measured) samples.push({ sequence: samples.length, mode, wallMs, compacted: result.compacted === true });
        await bounded(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'diagnostics publication');
      }
      function canvasDimensionsChanged() {
        return (['legacy', 'compact'] as const).some(mode => canvases[mode].width !== 1920 || canvases[mode].height !== 1080);
      }
      for (const mode of balancedLodSchedule(LONG_WARMUPS_PER_MODE)) await render(mode, false);
      for (const mode of balancedLodSchedule(LONG_SAMPLES_PER_MODE)) await render(mode, true);
      // A final untimed frame and browser snapshot per renderer. Actual indirect readback
      // must be available from a submitted frame; GPU readback is sampled every 30 frames.
      const captures: Partial<Record<BenchmarkLodMode, Uint8Array>> = {};
      for (const mode of ['legacy', 'compact'] as const) {
        await render(mode, false);
        const sample = renderers[mode]!.gpuLodDiagnostics;
        if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 1024 ||
            sample.submittedTriangleInstances === null || sample.submittedTriangleInstances <= 0 ||
            sample.submittedTriangleInstances >= 5_120_000 || !sample.visibleInstancesByLevel?.slice(1).some(n => n > 0)) {
          throw new Error(mode + ' lacks valid reduced indirect diagnostics: ' + JSON.stringify(sample));
        }
        diagnostics[mode] = sample;
        captures[mode] = await bounded(() => capture(canvases[mode]), mode + ' canvas capture');
      }
      const a = diagnostics.legacy as NonNullable<TerraStaticGlbRenderer['gpuLodDiagnostics']>;
      const b = diagnostics.compact as NonNullable<TerraStaticGlbRenderer['gpuLodDiagnostics']>;
      if (a.submittedTriangleInstances !== b.submittedTriangleInstances ||
          JSON.stringify(a.visibleInstancesByLevel) !== JSON.stringify(b.visibleInstancesByLevel)) {
        throw new Error('Actual indirect counts differ between modes');
      }
      if (backgrounded) throw new Error('Page was backgrounded; measurement is invalid');
      if (errors.length) throw new Error('GPU errors: ' + errors.join(' | '));
      const info = sharedDevice.adapterInfo;
      resultState = 'pass';
      message = 'Measured 100 wall samples per mode; comparison is not a statistical guarantee.';
      const report = {
        state: resultState, message, width: 1920, height: 1080, scene: '5,000 triangles x 1,024 instances',
        sceneBytes: scene.length, sceneFnv1a32: sceneChecksum.toString(16).padStart(8, '0'),
        camera: { fov, near, far, aspect, pixelTolerance: 2 }, warmupsPerMode: LONG_WARMUPS_PER_MODE,
        order: 'ABBA repeated; A=legacy, B=compact',
        adapterInfo: { vendor: info?.vendor, architecture: info?.architecture, device: info?.device, description: info?.description },
        deviceFeatures: [...sharedDevice.features], maxTextureDimension2D: sharedDevice.limits.maxTextureDimension2D,
        browser: navigator.userAgent, deadlineMs: DEADLINE_MS,
        wallMethod: 'performance.now before async render until queue completion; not CPU encode or GPU time',
        gpuTime: null, gpuTimeReason: 'Renderer does not expose internal pass timestamp writes',
        legacyWallMs: summarizeLongWallSamples(samples.filter(s => s.mode === 'legacy').map(s => s.wallMs)),
        compactWallMs: summarizeLongWallSamples(samples.filter(s => s.mode === 'compact').map(s => s.wallMs)),
        rawSequence: samples, diagnostics, rgbDifference: compareScaleRgbPixels(captures.legacy!, captures.compact!),
        imageMethod: 'untimed browser canvas PNG after queue fence; no fidelity guarantee',
      };
      message = JSON.stringify(report, null, 2);
    } catch (error) {
      resultState = 'fail';
      message = (error instanceof Error ? error.stack ?? error.message : String(error)) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      document.removeEventListener('visibilitychange', onVisibility);
      for (const renderer of Object.values(renderers)) retirements.push(() => renderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => device?.destroy());
      const timeoutError = new Error('cleanup timed out; waiting for late resources');
      let timer = 0, timedOut = false;
      try {
        await Promise.race([cleanup, new Promise<never>((_, reject) => {
          timer = window.setTimeout(() => reject(timeoutError), CLEANUP_MS);
        })]);
      } catch (error) {
        cleanupPending = true; timedOut = error === timeoutError; resultState = 'fail';
        message += '\nCleanup ' + (timedOut ? 'pending: ' : 'failed: ') + String(error);
      } finally { clearTimeout(timer); }
      const publish = (cleanupStatus: string) => {
        const finalReport = resultState === 'pass' ? JSON.stringify({ ...JSON.parse(message), cleanupStatus }, null, 2) : JSON.stringify({
          state: resultState, message, partial: true, backgrounded, rawSequence: samples, cleanupStatus,
          gpuTime: null, gpuTimeReason: 'Renderer does not expose internal pass timestamp writes',
        }, null, 2);
        output.dataset.state = resultState; output.textContent = finalReport;
        if (reportUrl) URL.revokeObjectURL(reportUrl);
        reportUrl = URL.createObjectURL(new Blob([finalReport], { type: 'application/json' }));
        download.href = reportUrl; download.hidden = false;
      };
      publish(cleanupPending ? (timedOut ? 'pending' : 'failed') : 'complete');
      button.disabled = cleanupPending;
      if (timedOut) {
        void cleanup.then(() => {
          cleanupPending = false;
          message += '\nLate cleanup completed; device released.';
          publish('completed after timeout');
          button.disabled = false;
        }, error => {
          message += '\nLate cleanup failed: ' + String(error);
          publish('failed');
        });
      }
    }
  })();
});
