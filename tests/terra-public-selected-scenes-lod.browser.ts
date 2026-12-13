import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { selectedScenesLodFixture } from './terra-public-selected-scenes-lod-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Invalid capture size');
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Readback context unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const renderers: TerraStaticGlbRenderer[] = [], operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [], errors: string[] = [];
    let status = 'fail', message = '', cleanupPending = false;
    const deadline = performance.now() + 90000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const f = 1 / Math.tan(.5), near = .1, far = 1000;
      const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
      const identity = new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
      const directFrame = { viewProjectionMatrix: projection, cameraPosition: [0,0,0] as const };
      const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
        timestampSeconds: 1, verticalFovRadians: 1, nearPlane: near };
      const compare = (a: Uint8ClampedArray, b: Uint8ClampedArray) => {
        if (!a.length || a.length !== b.length) throw new Error('Capture size mismatch');
        let changed = 0, max = 0;
        for (let p = 0; p < a.length; p += 4) {
          let different = false;
          for (let c = 0; c < 3; c++) { const d = Math.abs(a[p+c]! - b[p+c]!); max = Math.max(max, d); if (d > 2) different = true; }
          if (different) changed++;
        }
        return { changed, max };
      };
      const colors = (image: Uint8ClampedArray, cx: number, cy: number) => {
        const count = [0, 0, 0];
        for (let y = cy - 18; y < cy + 18; y++) for (let x = cx - 18; x < cx + 18; x++) {
          const p = (y * canvas.width + x) * 4;
          for (let c = 0; c < 3; c++) if (image[p+c]! > 12 && image[p+c]! > image[p+(c+1)%3]! + 8 &&
              image[p+c]! > image[p+(c+2)%3]! + 8) count[c]!++;
        }
        return count;
      };
      const bytes = selectedScenesLodFixture(), runs = [];
      for (const compact of [false, true]) {
        const opening = createTerraStaticGlbRenderer(canvas, { gpuLod: true, ...(compact ? { gpuLodCompaction: true as const } : {}) });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await wait(() => opening, 'renderer setup'); }
        catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
        const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2.1269;
        await wait(() => renderer.setDiffuseEnvironmentSH(sh), 'diffuse environment');
        const images: Uint8ClampedArray[] = [], diagnostics = [];
        let lastGeneration = -1;
        for (const sceneIndex of [0, 1, 0] as const) {
          await wait(() => renderer.setScene(bytes, sceneIndex), 'scene selection');
          if (renderer.activeDrawCount !== 2 || renderer.gpuLodDiagnostics !== null) throw new Error('Unexpected selected-scene state');
          renderer.render(directFrame);
          await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'direct fence');
          const direct = await wait(capture, 'direct capture');
          const regions = { left: colors(direct, 61, 94), right: colors(direct, 195, 94), shared: colors(direct, 128, 212) };
          if (regions.shared[2]! < 20 || (sceneIndex === 0
            ? regions.left[0]! < 20 || regions.right[1]! !== 0
            : regions.right[1]! < 20 || regions.left[0]! !== 0)) throw new Error('Selected material/geometry ROI failed: ' + JSON.stringify({sceneIndex, regions}));
          const readDiagnostics = () => renderer.gpuLodDiagnostics;
          let sample: TerraStaticGlbRenderer['gpuLodDiagnostics'] = null;
          for (let i = 0; i < 120 && !sample; i++) {
            const result = await wait(() => renderer.renderWithGpuLod({ ...frame, pixelTolerance: .00001 }), 'LOD frame');
            if (result.mode !== 'gpu-indirect' || result.occluderDepthMode !== 'disabled' ||
              (compact ? result.compacted !== true : result.compacted !== undefined)) throw new Error('Unexpected LOD mode: ' + JSON.stringify(result));
            await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'LOD fence');
            await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'diagnostic delivery');
            const candidate = readDiagnostics();
            if (candidate?.state === 'available') sample = candidate;
          }
          if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 2 ||
              sample.visibleInstancesByLevel?.[0] !== 2 || sample.visibleInstancesByLevel.slice(1).some(n => n !== 0) ||
              !sample.submittedTriangleInstances || sample.sceneGeneration === undefined || sample.sceneGeneration <= lastGeneration) {
            throw new Error('Source indirect readback missing or stale: ' + JSON.stringify(sample));
          }
          lastGeneration = sample.sceneGeneration;
          const lod = await wait(capture, 'LOD capture'), parity = compare(direct, lod);
          if (parity.changed) throw new Error('Direct/source LOD mismatch: ' + JSON.stringify(parity));
          images.push(lod); diagnostics.push({sceneIndex, regions, sample, parity});
        }
        const changedScene = compare(images[0]!, images[1]!), restoredScene = compare(images[0]!, images[2]!);
        if (changedScene.changed < 40 || restoredScene.changed) throw new Error('Scene replacement mismatch: ' + JSON.stringify({changedScene, restoredScene}));
        const failure = await wait(() => renderer.setScene(bytes, 999).then(() => false, () => true), 'invalid scene');
        if (!failure) throw new Error('Invalid scene selection unexpectedly succeeded');
        renderer.render(directFrame);
        await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'retained-scene fence');
        const retained = compare(images[0]!, await wait(capture, 'retained capture'));
        if (retained.changed) throw new Error('Failed selection changed the active scene: ' + JSON.stringify(retained));
        runs.push({compact, diagnostics, changedScene, restoredScene, retained});
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = JSON.stringify({ runs, scope: 'two static OPAQUE glTF scenes, shared instance, source-level LOD; no general culling or performance claim' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) + (errors.length ? '\nGPU: ' + errors.join(' | ') : '');
    } finally {
      for (const renderer of renderers) retirements.push(() => renderer.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => { for (const renderer of renderers) renderer.device.destroy(); });
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => { message += '\nLate cleanup complete.'; publish(); button.disabled = false; },
        error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
