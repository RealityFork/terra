import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { shadowUvFixture, type ShadowUvVariant } from './terra-public-pbr-uv0-shadow-fixture.ts';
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
      const opening = createTerraStaticGlbRenderer(canvas, { textureTransform: 'pbr-uv0', directLighting: 'bounded', directionalShadow: { mapSize: 256 } });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) {
        retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      const frame = { viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0,
        0, 0, -0.5, 0, 0, 0, 0.7, 1]), cameraPosition: [0, 0, 5] as const };
      const sh = new Float32Array(27);
      sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.4;
      const light = { direction: [0.7, 0, 1] as const, radiance: [1, 1, 1] as const };
      const directLight = [{ kind: 'directional' as const, light: {
        directionToLight: light.direction, irradiance: light.radiance,
      } }];
      await wait(() => owned.setDiffuseEnvironmentSH(sh), 'diffuse environment');
      const draw = async (variant: ShadowUvVariant, useShadow: boolean) => {
        await wait(() => owned.setScene(shadowUvFixture(variant)), variant + ' scene');
        if (owned.activeDrawCount !== 2) throw new Error('Expected receiver and caster draws');
        if (useShadow) {
          const result = await wait(() => owned.renderWithDirectionalShadow(frame, light), variant + ' shadow');
          if (result.mode !== 'shadow') throw new Error('Unexpected shadow fallback: ' + JSON.stringify(result));
        } else owned.render(frame, { directLights: directLight });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), variant + ' GPU fence');
        return wait(capture, variant + ' canvas capture');
      };
      const direct = await draw('transformed', false);
      const shadow = await draw('transformed', true);
      const normalIdentity = await draw('normal-identity', true);
      const aoIdentity = await draw('ao-identity', true);
      const aoZero = await draw('ao-zero', true);
      if (!shadow.length || [direct, normalIdentity, aoIdentity, aoZero].some(p => p.length !== shadow.length)) throw new Error('Capture sizes differ');
      const diff = (a: Uint8ClampedArray, b: Uint8ClampedArray) => {
        let changedPixels = 0, maxRgb = 0;
        for (let i = 0; i < a.length; i += 4) {
          let changed = false;
          for (let c = 0; c < 3; c++) {
            const delta = Math.abs(a[i+c]! - b[i+c]!);
            maxRgb = Math.max(maxRgb, delta);
            if (delta > 3) changed = true;
          }
          if (changed) changedPixels++;
        }
        return { changedPixels, maxRgb };
      };
      let shadowPixels = 0, maxDarkening = 0;
      // On the receiver left of the caster: shadow is offset by ~0.35 world units.
      for (let y = Math.floor(canvas.height * 0.43); y < Math.floor(canvas.height * 0.57); y++) {
        for (let x = Math.floor(canvas.width * 0.23); x < Math.floor(canvas.width * 0.38); x++) {
          const i = (y * canvas.width + x) * 4;
          const delta = linear(direct[i]!) - linear(shadow[i]!);
          if (delta > 0.01) shadowPixels++;
          maxDarkening = Math.max(maxDarkening, delta);
        }
      }
      const normalEffect = diff(shadow, normalIdentity), aoEffect = diff(shadow, aoIdentity), aoStrengthEffect = diff(shadow, aoZero);
      if (shadowPixels < 10) throw new Error('No darkened exposed receiver shadow ROI: ' + JSON.stringify({ shadowPixels, maxDarkening }));
      if (normalEffect.changedPixels < 20 || aoEffect.changedPixels < 20 || aoStrengthEffect.changedPixels < 20) {
        throw new Error('Normal/AO transform or AO strength controls lack contrast: ' + JSON.stringify({ normalEffect, aoEffect, aoStrengthEffect }));
      }
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostic delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'PBR UV0 directional shadow changes exposed receiver; normal and AO controls differ.\\n' +
        JSON.stringify({ shadowPixels, maxDarkening, normalEffect, aoEffect, aoStrengthEffect,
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
