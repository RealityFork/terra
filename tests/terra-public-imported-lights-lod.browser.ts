import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { importedLightsLodFixture } from './terra-public-imported-lights-lod-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== canvas.width || bitmap.height !== canvas.height || !bitmap.width || !bitmap.height) throw new Error('Invalid capture size');
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width; scratch.height = bitmap.height;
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
      const lodFrame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
        timestampSeconds: 1, verticalFovRadians: 1, nearPlane: near, pixelTolerance: .00001 };
      const compare = (a: Uint8ClampedArray, b: Uint8ClampedArray) => {
        if (!a.length || a.length !== b.length) throw new Error('Capture size mismatch');
        let max = 0, changed = 0;
        for (let p = 0; p < a.length; p += 4) {
          let different = false;
          for (let c = 0; c < 3; c++) { const d = Math.abs(a[p+c]! - b[p+c]!); max = Math.max(max, d); if (d > 2) different = true; }
          if (different) changed++;
        }
        return { max, changed };
      };
      const outcomes = [], sourceCaptures: Uint8ClampedArray[] = [];
      for (const compact of [false, true]) {
        const opening = createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded', gltfPunctualLights: true,
          gpuLod: true, directionalShadow: { mapSize: 64 }, ...(compact ? { gpuLodCompaction: true as const } : {}) });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await wait(() => opening, 'renderer setup'); }
        catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
        const images: Uint8ClampedArray[] = [];
        let diagnostic: typeof renderer.gpuLodDiagnostics = null;
        for (const [index, lightX, intensity] of [[0,0,150],[1,0,0],[2,20,150]] as const) {
          await wait(() => renderer.setScene(importedLightsLodFixture(lightX, intensity)), 'scene replacement');
          renderer.render(directFrame);
          await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'direct fence');
          const direct = await wait(capture, 'direct capture');
          let sample: typeof renderer.gpuLodDiagnostics = null;
          for (let i = 0; i < (index === 0 ? 120 : 1); i++) {
            const result = await wait(() => renderer.renderWithGpuLod(lodFrame), 'LOD frame');
            if (result.mode !== 'gpu-indirect' || result.occluderDepthMode !== 'disabled' ||
                (compact ? result.compacted !== true : result.compacted !== undefined)) throw new Error('Unexpected LOD mode: ' + JSON.stringify(result));
            await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'LOD fence');
            if (index === 0) {
              await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'diagnostic delivery');
              const candidate = renderer.gpuLodDiagnostics;
              if (candidate?.state === 'available') { sample = candidate; break; }
            }
          }
          if (index === 0) {
            if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 2 ||
                sample.visibleInstancesByLevel?.[0] !== 2 || sample.visibleInstancesByLevel.slice(1).some(n => n !== 0) ||
                !sample.submittedTriangleInstances) throw new Error('Source indirect diagnostics missing: ' + JSON.stringify(sample));
            diagnostic = sample;
          }
          const lod = await wait(capture, 'LOD capture'), parity = compare(direct, lod);
          if (parity.changed) throw new Error('Direct/source LOD mismatch: ' + JSON.stringify(parity));
          images.push(lod);
        }
        const noLight = compare(images[0]!, images[1]!), moved = compare(images[0]!, images[2]!);
        if (noLight.changed < 20 || moved.changed < 20) throw new Error('Imported light controls did not change visible pixels: ' + JSON.stringify({ noLight, moved }));
        const shadow = await wait(() => renderer.renderWithGpuLodAndDirectionalShadow(lodFrame,
          { direction: [0,0,1], radiance: [1,1,1] }), 'combined fallback');
        if (shadow.mode !== 'shadow-fallback' || !/imported glTF lights/i.test(shadow.reason ?? '')) throw new Error('Expected shadow fallback: ' + JSON.stringify(shadow));
        sourceCaptures.push(images[0]!);
        outcomes.push({ compact, diagnostic, noLight, moved, shadow });
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      const parity = compare(sourceCaptures[0]!, sourceCaptures[1]!);
      if (parity.changed) throw new Error('Legacy/compact source mismatch: ' + JSON.stringify(parity));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = JSON.stringify({ outcomes, parity, scope: 'synthetic static OPAQUE point-light scene; source LOD only; shadow fallback uses explicit shadow light' }, null, 2);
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
