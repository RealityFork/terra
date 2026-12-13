import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildPublicGpuLodScaleGlb } from './terra-public-gpu-lod-scale-fixture.ts';
import { summarizeScaleWallSamples } from './terra-public-gpu-lod-scale-statistics.ts';
import { compareScaleRgbPixels } from './terra-public-gpu-lod-scale-image-difference.ts';
import { requireScaleLodMode, scaleLodOptions } from './terra-public-gpu-lod-scale-mode.ts';

const button = document.querySelector<HTMLButtonElement>('#run')!;
const modeSelect = document.querySelector<HTMLSelectElement>('#lod-mode')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const LIMIT_MS = 90_000;
const SETTLE_MS = 5_000;
function timeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  let timer = 0;
  return Promise.race([promise, new Promise<never>((_, reject) => {
    timer = window.setTimeout(() => reject(new Error(label + ' timed out')), Math.max(0, ms));
  })]).finally(() => clearTimeout(timer));
}
async function captureCanvasPixels(source: HTMLCanvasElement): Promise<Uint8Array> {
  const width = source.width, height = source.height;
  if (!width || !height) throw new Error('Canvas capture has zero dimensions');
  const blob = await new Promise<Blob>((resolve, reject) => source.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture returned no image')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== width || bitmap.height !== height) throw new Error('Canvas capture dimensions changed');
    const scratch = document.createElement('canvas');
    scratch.width = width; scratch.height = height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas capture 2D context is unavailable');
    context.drawImage(bitmap, 0, 0);
    const pixels = new Uint8Array(context.getImageData(0, 0, width, height).data);
    // A blank/solid image cannot demonstrate that this scene was captured.
    let varied = false;
    for (let i = 4; i < pixels.length; i += 4) {
      if (pixels[i] !== pixels[0] || pixels[i + 1] !== pixels[1] || pixels[i + 2] !== pixels[2]) { varied = true; break; }
    }
    if (!varied) throw new Error('Canvas capture is empty or solid; scene image unavailable');
    return pixels;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true;
  modeSelect.disabled = true;
  const requestedMode = modeSelect.value;
  output.dataset.state = 'running';
  output.textContent = 'RUNNING: requesting WebGPU…';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let failed: unknown;
    let cleanupPending = false;
    const gpuErrors: string[] = [];
    const deadline = performance.now() + LIMIT_MS;
    const checkDeadline = () => {
      if (performance.now() >= deadline) throw new Error('Benchmark deadline expired');
    };
    const bounded = <T>(start: () => Promise<T>, label: string) => {
      checkDeadline();
      return timeout(start(), deadline - performance.now(), label);
    };
    try {
      const selection = scaleLodOptions(requestedMode);
      if (!navigator.gpu) { output.dataset.state = 'skip'; output.textContent = 'SKIP: WebGPU unavailable'; return; }
      if (!await bounded(() => navigator.gpu.requestAdapter(), 'adapter request')) {
        output.dataset.state = 'skip'; output.textContent = 'SKIP: no WebGPU adapter'; return;
      }
      checkDeadline();
      const opening = createTerraStaticGlbRenderer(canvas, selection.options);
      try { renderer = await bounded(() => opening, 'renderer setup'); }
      catch (error) {
        // If setup finishes after timeout, retire the late device owner as well.
        cleanupPending = true;
        void opening.then(late => late.dispose()).catch(() => undefined);
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => gpuErrors.push(event.error.message));
      void owned.device.lost.then(info => gpuErrors.push('device lost: ' + info.reason + ' ' + info.message));
      const bytes = buildPublicGpuLodScaleGlb();
      checkDeadline();
      await bounded(() => owned.setScene(bytes), 'scene setup');
      if (owned.activeDrawCount !== 1024) throw new Error('Expected 1,024 source draws');
      const fov = 1, near = 0.1, far = 1000, f = 1 / Math.tan(fov / 2);
      const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0,
        far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
      const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const directFrame = { viewProjectionMatrix: projection, cameraPosition: [0, 0, 0] as const };
      const lodFrame = { viewFromWorld: view, projectionFromView: projection, cameraPosition: [0, 0, 0] as const,
        timestampSeconds: 0, verticalFovRadians: fov, nearPlane: near, pixelTolerance: 2 };
      const directTimes: number[] = [];
      const lodTimes: number[] = [];
      // One warmup plus five serialized wall-latency samples per path.
      for (let index = 0; index < 6; index++) {
        checkDeadline();
        const start = performance.now();
        owned.render(directFrame);
        await bounded(() => owned.device.queue.onSubmittedWorkDone(), 'direct frame');
        if (index) directTimes.push(performance.now() - start);
      }
      const direct = owned.lastFrameDiagnostics;
      if (direct?.sourceTriangleInstances !== 5_120_000 || direct.submittedTriangleInstances !== 5_120_000) {
        throw new Error('Unexpected direct triangle-instances: ' + JSON.stringify(direct));
      }
      // Separate untimed captures; browser canvas encoding is not a raw GPU texture copy.
      checkDeadline();
      owned.render(directFrame);
      await bounded(() => owned.device.queue.onSubmittedWorkDone(), 'direct capture completion');
      const directPixels = await bounded(() => captureCanvasPixels(canvas), 'direct canvas capture');
      let sample = null as typeof owned.gpuLodDiagnostics;
      let frame = 0;
      while (frame < 120 && (!sample || lodTimes.length < 5)) {
        checkDeadline();
        frame++;
        const start = performance.now();
        const outcome = await bounded(() => owned.renderWithGpuLod({ ...lodFrame, timestampSeconds: frame / 60 }), 'LOD frame');
        requireScaleLodMode(selection.mode, outcome);
        await bounded(() => owned.device.queue.onSubmittedWorkDone(), 'LOD completion');
        if (frame > 1 && lodTimes.length < 5) lodTimes.push(performance.now() - start);
        await bounded(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'readback publication');
        sample = owned.gpuLodDiagnostics;
      }
      if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 1024 ||
          sample.submittedTriangleInstances === null || sample.submittedTriangleInstances <= 0 ||
          sample.submittedTriangleInstances >= 5_120_000 ||
          !sample.visibleInstancesByLevel?.slice(1).some(count => count > 0)) {
        throw new Error('Missing valid reduced GPU indirect sample for all instances: ' + JSON.stringify(sample));
      }
      const captureFrame = await bounded(() => owned.renderWithGpuLod({ ...lodFrame, timestampSeconds: (frame + 1) / 60 }), 'LOD capture frame');
      requireScaleLodMode(selection.mode, captureFrame);
      await bounded(() => owned.device.queue.onSubmittedWorkDone(), 'LOD capture completion');
      const lodPixels = await bounded(() => captureCanvasPixels(canvas), 'LOD canvas capture');
      const rgbDifference = compareScaleRgbPixels(directPixels, lodPixels);
      if (gpuErrors.length) throw new Error('GPU errors: ' + gpuErrors.join(' | '));
      output.dataset.state = 'pass';
      output.textContent = 'PASS: source triangle-instances=5,120,000 (5,000 unique triangles × 1,024 instances)\n' +
        'visibleInstanceCount counts nonzero indirect commands, not visible pixels.\n' +
        JSON.stringify({ requestedLodMode: selection.mode, observedLodMode: captureFrame.mode,
          compacted: captureFrame.compacted === true, gpuIndirectReadback: sample, rgbDifference,
          imageMethod: 'untimed browser canvas PNG capture after queue fence; display-encoded RGB byte differences; not a fidelity guarantee',
          directWallMs: summarizeScaleWallSamples(directTimes),
          lodWallMs: summarizeScaleWallSamples(lodTimes), wallMethod: 'serialized submission plus queue completion; 1 warmup, 5 measured samples; not GPU time',
          lodFramesUntilReadback: frame }, null, 2);
    } catch (error) {
      failed = error;
      output.dataset.state = 'fail';
      output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error)) +
        (gpuErrors.length ? '\nGPU diagnostics: ' + gpuErrors.join(' | ') : '');
    } finally {
      if (renderer) {
        try { await timeout(renderer.dispose(), SETTLE_MS, 'cleanup'); }
        catch (error) {
          cleanupPending = true;
          output.dataset.state = 'fail';
          output.textContent += '\nCleanup pending or failed: ' + String(error);
        }
      }
      if (failed) console.error(failed);
      button.disabled = cleanupPending;
      modeSelect.disabled = cleanupPending;
    }
  })();
});
