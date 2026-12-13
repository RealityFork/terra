import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { diffuseIblFixture } from './terra-public-diffuse-ibl-fixture.ts';
import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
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
      await wait(() => owned.setScene(diffuseIblFixture(255, 1)), 'scene setup');
      if (owned.activeDrawCount !== 1) throw new Error('Expected one draw');
      const width = 16, height = 8;
      const pixels = new Float32Array(width * height * 3);
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const index = (y * width + x) * 3;
        pixels[index] = 0.2 + x / (width - 1) * 0.25;
        pixels[index + 1] = 0.15 + y / (height - 1) * 0.2;
        pixels[index + 2] = 0.3;
      }
      const projected = projectDiffuseEnvironmentSH(pixels, width, height);
      if (!(projected.coefficients instanceof Float64Array)) throw new Error('Projection did not produce Float64 coefficients');
      const float32 = new Float32Array(projected.coefficients);
      const renderAndCapture = async (label: string) => {
        owned.render(frame, { directLights: [] });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), label + ' GPU fence');
        const rgba = await wait(capture, label + ' canvas capture');
        if (rgba[3] !== 255) throw new Error('Invalid canvas alpha');
        return Array.from(rgba.slice(0, 3));
      };
      await wait(() => owned.setDiffuseEnvironmentSH(null), 'disable environment');
      const off = await renderAndCapture('off');
      // The setter must snapshot before its queued operation, even if the caller mutates immediately.
      await wait(() => {
        const pending = owned.setDiffuseEnvironmentSH(projected.coefficients);
        projected.coefficients.fill(0);
        return pending;
      }, 'Float64 environment');
      const from64 = await renderAndCapture('Float64');
      await wait(() => owned.setDiffuseEnvironmentSH(float32), 'Float32 environment');
      const from32 = await renderAndCapture('Float32');
      const delta = Math.max(...from64.map((value, i) => Math.abs(value - from32[i]!)));
      const contribution = Math.max(...from32.map((value, i) => Math.abs(linear(value) - linear(off[i]!))));
      if (delta > 1) throw new Error('Float64/Float32 pixel mismatch: ' + JSON.stringify({ from64, from32, delta }));
      if (contribution < 0.03) throw new Error('Frame is insensitive to environment: ' + JSON.stringify({ off, from32, contribution }));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostic delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Real Float64 SH projection matches Float32 control and survives caller mutation. This is parity, not a projection accuracy proof.\n' +
        JSON.stringify({ off, from64, from32, delta, contribution,
          capture: 'center pixel from browser canvas PNG after queue completion' }, null, 2);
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
