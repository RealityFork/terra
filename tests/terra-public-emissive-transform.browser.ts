import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { emissiveTransformFixture, type EmissiveTransformVariant } from './terra-public-emissive-transform-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [];
    const operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 60_000;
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
      const opening = createTerraStaticGlbRenderer(canvas, { textureTransform: 'base-mr-uv0', directLighting: 'bounded' });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) {
        retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      const frame = { viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 1, 0, 0, 0, 0.5, 1]), cameraPosition: [0, 0, 5] as const };
      const draw = async (variant: EmissiveTransformVariant) => {
        await wait(() => owned.setScene(emissiveTransformFixture(variant)), variant + ' scene');
        if (owned.activeDrawCount !== 1) throw new Error('Expected one draw: ' + variant);
        owned.render(frame, { directLights: [] });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), variant + ' GPU fence');
        return wait(capture, variant + ' canvas capture');
      };
      const transformed = await draw('transformed'), reference = await draw('reference');
      const untransformed = await draw('untransformed');
      if (!transformed.length || transformed.length !== reference.length || transformed.length !== untransformed.length) throw new Error('Capture sizes differ');
      let parityMax = 0, changedPixels = 0, variationMin = 255, variationMax = 0;
      for (let i = 0; i < transformed.length; i += 4) {
        let changed = false;
        for (let c = 0; c < 3; c++) {
          const value = transformed[i + c]!;
          variationMin = Math.min(variationMin, value); variationMax = Math.max(variationMax, value);
          parityMax = Math.max(parityMax, Math.abs(value - reference[i + c]!));
          if (Math.abs(value - untransformed[i + c]!) > 3) changed = true;
        }
        if (changed) changedPixels++;
      }
      if (variationMax - variationMin < 8) throw new Error('Capture lacks visible emissive variation');
      if (parityMax > 2) throw new Error('Emissive transform differs from baked UV0 control: ' + parityMax);
      if (changedPixels < 20) throw new Error('No-transform negative control did not differ: ' + changedPixels);
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU error delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'OPAQUE emissive UV0 transform matches baked UV0 control; no-transform differs.\n' +
        JSON.stringify({ parityMax, changedPixels, variationMin, variationMax,
          capture: 'browser canvas PNG after queue completion; not direct texture readback' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => renderer?.device.destroy());
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => {
        message += '\nLate cleanup completed; device released.'; publish(); button.disabled = false;
      }, error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
