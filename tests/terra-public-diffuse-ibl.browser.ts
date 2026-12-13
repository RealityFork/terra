import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { diffuseIblFixture } from './terra-public-diffuse-ibl-fixture.ts';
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
    return context.getImageData(Math.floor(bitmap.width / 2), Math.floor(bitmap.height / 2), 1, 1).data;
  } finally { bitmap.close(); }
}

const linear = (value: number) => {
  const encoded = value / 255;
  return encoded <= 0.04045 ? encoded / 12.92 : Math.pow((encoded + 0.055) / 1.055, 2.4);
};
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
      const opening = createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded' });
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
      const light = [{ kind: 'directional' as const, light: {
        directionToLight: [0, 0, 1] as const, irradiance: [0.2, 0.2, 0.2] as const,
      } }];
      const sh = new Float32Array(27);
      sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.4;
      const draw = async (red: 0 | 128 | 255, strength: 0 | 1, enabled: boolean, direct: boolean) => {
        await wait(() => owned.setScene(diffuseIblFixture(red, strength)), 'scene setup');
        if (owned.activeDrawCount !== 1) throw new Error('Expected one draw');
        await wait(() => owned.setDiffuseEnvironmentSH(enabled ? sh : null), 'diffuse environment');
        owned.render(frame, { directLights: direct ? light : [] });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), 'GPU fence');
        const rgba = await wait(capture, 'canvas capture');
        if (rgba[3] !== 255) throw new Error('Invalid canvas alpha: ' + rgba[3]);
        return Array.from(rgba.slice(0, 3), linear);
      };
      const off = await draw(255, 1, false, false);
      const white = await draw(255, 1, true, false);
      const black = await draw(0, 1, true, false);
      const mid = await draw(128, 1, true, false);
      const strengthZero = await draw(0, 0, true, false);
      const directWhite = await draw(255, 1, false, true);
      const directBlack = await draw(0, 1, false, true);
      const directBlackIbl = await draw(0, 1, true, true);
      const near = (a: number[], b: number[], tolerance: number, label: string) => {
        if (a.some((value, i) => Math.abs(value - b[i]!) > tolerance)) throw new Error(label + ': ' + JSON.stringify({ a, b }));
      };
      near(black, off, 0.01, 'AO black should suppress only indirect');
      near(strengthZero, white, 0.01, 'AO strength zero should preserve indirect');
      near(directWhite, directBlack, 0.01, 'AO must not affect direct and emissive');
      near(directBlackIbl, directBlack, 0.01, 'black AO must leave direct and emissive unchanged');
      for (let c = 0; c < 3; c++) {
        const full = white[c]! - off[c]!, half = mid[c]! - off[c]!;
        if (full < 0.08 || Math.abs(half / full - 128 / 255) > 0.06) throw new Error('AO linear ratio mismatch: ' + JSON.stringify({ off, white, mid }));
        // Constant radiance 0.4, dielectric F0=0.04, base color 0.5, emissive 0.02.
        if (Math.abs(white[c]! - (0.02 + 0.4 * 0.5 * 0.96)) > 0.025) throw new Error('Constant SH differs from analytic Lambertian oracle: ' + JSON.stringify(white));
        if (directWhite[c]! - off[c]! < 0.01) throw new Error('Direct-light control has no measurable contribution');
      }
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostic delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Public static diffuse SH + AO controls match analytic constant-environment oracle.\n' +
        JSON.stringify({ off, white, black, mid, strengthZero, directWhite, directBlack, directBlackIbl,
          capture: 'center pixel from browser canvas PNG after queue completion, converted from sRGB to linear' }, null, 2);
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
