import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { normalUv1Fixture, type NormalUv1Variant } from './terra-public-normal-uv1-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const image = await createImageBitmap(blob);
  try {
    if (!image.width || !image.height || image.width !== canvas.width || image.height !== canvas.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas');
    scratch.width = image.width; scratch.height = image.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(image, 0, 0);
    return context.getImageData(0, 0, image.width, image.height).data;
  } finally { image.close(); }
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
      const opening = createTerraStaticGlbRenderer(canvas, {
        textureTransform: 'pbr-uv1', directLighting: 'bounded',
      });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) {
        retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      const frame = {
        viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.5, 1]),
        cameraPosition: [0, 0, 5] as const,
      };
      const lights = [{ kind: 'directional' as const, light: {
        directionToLight: [0.6, 0.3, 1] as const, irradiance: [2, 2, 2] as const,
      } }];
      const draw = async (variant: NormalUv1Variant) => {
        await wait(() => owned.setScene(normalUv1Fixture(variant)), variant + ' scene');
        if (owned.activeDrawCount !== 1) throw new Error('Expected one draw: ' + variant);
        owned.render(frame, { directLights: lights });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), variant + ' GPU fence');
        return wait(capture, variant + ' canvas capture');
      };
      const actual = await draw('uv1'), reference = await draw('reference');
      const wrong = await draw('wrong-uv'), noTransform = await draw('no-transform');
      const aoUv0 = await draw('occlusion-uv0');
      if (!actual.length || [reference, wrong, noTransform, aoUv0].some(data => data.length !== actual.length)) throw new Error('Capture sizes differ');
      let parityMax = 0, aoMax = 0, wrongChanged = 0, transformChanged = 0, min = 255, max = 0;
      for (let i = 0; i < actual.length; i += 4) {
        let wrongPixel = false, transformPixel = false;
        for (let c = 0; c < 3; c++) {
          const value = actual[i + c]!;
          min = Math.min(min, value); max = Math.max(max, value);
          parityMax = Math.max(parityMax, Math.abs(value - reference[i + c]!));
          aoMax = Math.max(aoMax, Math.abs(value - aoUv0[i + c]!));
          if (Math.abs(value - wrong[i + c]!) > 3) wrongPixel = true;
          if (Math.abs(value - noTransform[i + c]!) > 3) transformPixel = true;
        }
        if (wrongPixel) wrongChanged++;
        if (transformPixel) transformChanged++;
      }
      if (max - min < 8) throw new Error('UV1 frame is empty or lacks visible variation');
      if (parityMax > 2) throw new Error('UV1 normal does not match UV0 reference: ' + parityMax);
      if (wrongChanged < 20 || transformChanged < 20) throw new Error('UV selector/transform negative controls were not visible: ' + JSON.stringify({ wrongChanged, transformChanged }));
      if (aoMax > 2) throw new Error('Occlusion unexpectedly changed direct lighting: ' + aoMax);
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU error delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'UV1 normal matches UV0 reference; UV and transform negative controls differ. AO sampling is NOT validated: direct lighting has no IBL.\n' +
        JSON.stringify({ parityMax, aoMax, wrongChanged, transformChanged, min, max,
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
