import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { aoUv1Fixture, type AoUv1Variant } from './terra-public-ao-uv1-fixture.ts';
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
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}
function linear(value: number): number {
  const c = value / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [], operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 60_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const op = start(); operations.add(op);
      void op.then(() => operations.delete(op), () => operations.delete(op));
      let timer = 0;
      try { return await Promise.race([op, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const opening = createTerraStaticGlbRenderer(canvas, { textureTransform: 'pbr-uv1', directLighting: 'bounded' });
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
      const sh = new Float32Array(27);
      sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.4;
      const draw = async (variant: AoUv1Variant) => {
        await wait(() => owned.setScene(aoUv1Fixture(variant)), variant + ' scene');
        if (owned.activeDrawCount !== 1) throw new Error('Expected one draw');
        await wait(() => owned.setDiffuseEnvironmentSH(sh), 'diffuse environment');
        owned.render(frame, { directLights: [] });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), variant + ' GPU fence');
        return wait(capture, variant + ' canvas capture');
      };
      const actual = await draw('uv1'), reference = await draw('reference');
      const wrong = await draw('wrong-uv'), untransformed = await draw('no-transform'), white = await draw('white');
      if (!actual.length || [reference, wrong, untransformed, white].some(pixels => pixels.length !== actual.length)) throw new Error('Capture dimensions differ');
      let parityMax = 0, wrongChanged = 0, transformChanged = 0, darkPixels = 0, litPixels = 0, whiteGood = 0;
      for (let i = 0; i < actual.length; i += 4) {
        let wrongDiff = false, transformDiff = false;
        for (let c = 0; c < 3; c++) {
          parityMax = Math.max(parityMax, Math.abs(actual[i + c]! - reference[i + c]!));
          if (Math.abs(actual[i + c]! - wrong[i + c]!) > 3) wrongDiff = true;
          if (Math.abs(actual[i + c]! - untransformed[i + c]!) > 3) transformDiff = true;
        }
        if (wrongDiff) wrongChanged++;
        if (transformDiff) transformChanged++;
        const value = linear(actual[i]!);
        if (Math.abs(value - 0.02) < 0.012) darkPixels++;
        if (Math.abs(value - 0.212) < 0.025) litPixels++;
        if (Math.abs(linear(white[i]!) - 0.212) < 0.025) whiteGood++;
      }
      if (parityMax > 2) throw new Error('UV1 AO does not match equivalent UV0: max RGB delta ' + parityMax);
      if (wrongChanged < 100 || transformChanged < 100) throw new Error('UV/transform negative controls lack contrast: ' + JSON.stringify({ wrongChanged, transformChanged }));
      if (darkPixels < 100 || litPixels < 100 || whiteGood < 100) throw new Error('AO output disagrees with analytic linear SH oracle: ' + JSON.stringify({ darkPixels, litPixels, whiteGood }));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostic delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'AO UV1 + KHR transform matches equivalent UV0 and analytic SH; wrong UV and no-transform controls differ.\n' +
        JSON.stringify({ parityMax, wrongChanged, transformChanged, darkPixels, litPixels, whiteGood,
          capture: 'browser canvas PNG after queue completion; linear oracle after sRGB decode' }, null, 2);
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
