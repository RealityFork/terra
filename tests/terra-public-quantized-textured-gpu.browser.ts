import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { publicQuantizedTexturedFixture } from './terra-public-quantized-textured-fixture.ts';

const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const image = await createImageBitmap(blob);
  try {
    if (image.width !== canvas.width || image.height !== canvas.height || !image.width || !image.height) {
      throw new Error('Canvas capture dimensions are invalid');
    }
    const scratch = document.createElement('canvas');
    scratch.width = image.width; scratch.height = image.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback context unavailable');
    context.drawImage(image, 0, 0);
    return context.getImageData(0, 0, image.width, image.height).data;
  } finally { image.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true;
  output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const deadline = performance.now() + 60_000;
    let renderer: TerraStaticGlbRenderer | undefined;
    let cleanupPending = false;
    const errors: string[] = [];
    const bounded = async <T>(start: () => Promise<T>, label: string): Promise<T> => {
      const remaining = deadline - performance.now();
      if (remaining <= 0) throw new Error('Deadline expired before ' + label);
      let timer = 0;
      try {
        return await Promise.race([start(), new Promise<never>((_, reject) => {
          timer = window.setTimeout(() => reject(new Error(label + ' timed out')), remaining);
        })]);
      } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) {
        output.dataset.state = 'skip'; output.textContent = 'SKIP: WebGPU unavailable'; return;
      }
      const adapter = await bounded(() => navigator.gpu.requestAdapter(), 'adapter');
      if (!adapter) { output.dataset.state = 'skip'; output.textContent = 'SKIP: no WebGPU adapter'; return; }
      const opening = createTerraStaticGlbRenderer(canvas, {
        meshQuantization: 'position-normal', textureTransform: 'base-mr-uv0',
      });
      try { renderer = await bounded(() => opening, 'renderer setup'); }
      catch (error) {
        cleanupPending = true;
        void opening.then(late => late.dispose()).catch(() => undefined);
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      // World node maps the decoded local triangle to x=[8,12], y=[0,3].
      const frame = {
        viewProjectionMatrix: new Float32Array([0.4, 0, 0, 0, 0, 0.533333333, 0, 0,
          0, 0, 0.1, 0, -4, -0.8, 0.5, 1]),
        cameraPosition: [10, 1.5, 5] as const,
      };
      async function draw(variant: 'quantized' | 'float' | 'quantized-no-transform') {
        await bounded(() => owned.setScene(publicQuantizedTexturedFixture(variant)), variant + ' scene');
        if (owned.activeDrawCount !== 1) throw new Error(variant + ' expected exactly one draw');
        owned.render(frame);
        await bounded(() => owned.device.queue.onSubmittedWorkDone(), variant + ' fence');
        return bounded(capture, variant + ' browser canvas capture');
      }
      const quant = await draw('quantized');
      const reference = await draw('float');
      const identity = await draw('quantized-no-transform');
      if (!quant.length || quant.length !== reference.length || quant.length !== identity.length) {
        throw new Error('Captured images have incompatible sizes');
      }
      let foreground = 0, parityMax = 0, transformChanged = 0, transformMax = 0;
      const background = [quant[0]!, quant[1]!, quant[2]!];
      for (let i = 0; i < quant.length; i += 4) {
        if ([0, 1, 2].some(c => Math.abs(quant[i + c]! - background[c]!) > 3)) foreground++;
        let changed = false;
        for (let channel = 0; channel < 3; channel++) {
          parityMax = Math.max(parityMax, Math.abs(quant[i + channel]! - reference[i + channel]!));
          const delta = Math.abs(quant[i + channel]! - identity[i + channel]!);
          transformMax = Math.max(transformMax, delta);
          if (delta > 3) changed = true;
        }
        if (changed) transformChanged++;
      }
      if (foreground < 100) throw new Error('Quantized frame lacks visible geometry: foreground=' + foreground);
      if (parityMax > 2) throw new Error('Quantized/FLOAT RGB mismatch: max delta=' + parityMax);
      if (transformChanged < 20) throw new Error('Removing texture transform did not visibly change enough pixels: ' + transformChanged);
      if (errors.length) throw new Error('GPU errors: ' + errors.join(' | '));
      output.dataset.state = 'pass';
      output.textContent = 'PASS: public renderer textured quantized GLB matches independent FLOAT control; UV-transform negative control differs.\n' +
        JSON.stringify({ foregroundPixels: foreground, maxRgbDeltaQuantizedVsFloat: parityMax,
          changedPixelsWithoutTransform: transformChanged, maxRgbDeltaWithoutTransform: transformMax,
          capture: 'browser canvas PNG after queue completion; not direct texture readback' }, null, 2);
    } catch (error) {
      output.dataset.state = 'fail';
      output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error)) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      if (renderer) {
        let timer = 0;
        try {
          await Promise.race([renderer.dispose(), new Promise<never>((_, reject) => {
            timer = window.setTimeout(() => reject(new Error('cleanup timed out')), 5000);
          })]);
        } catch (error) {
          cleanupPending = true; output.dataset.state = 'fail'; output.textContent += '\nCleanup: ' + String(error);
        } finally { clearTimeout(timer); }
      }
      button.disabled = cleanupPending;
    }
  })();
});
