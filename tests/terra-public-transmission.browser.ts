import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildTransmissionGlb } from './terra-transmission-fixture.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function captureCenter(): Promise<number[]> {
  const blob = await new Promise<Blob>((resolve, reject) =>
    canvas.toBlob(value => value ? resolve(value) : reject(new Error('Canvas capture unavailable'))));
  const bitmap = await createImageBitmap(blob);
  try {
    const scratch = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = scratch.getContext('2d', { willReadFrequently: true })!;
    context.drawImage(bitmap, 0, 0);
    const pixel = context.getImageData(Math.floor(bitmap.width / 2), Math.floor(bitmap.height / 2), 1, 1).data;
    return [...pixel.slice(0, 3)];
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true;
  output.dataset.state = 'running';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    const errors: string[] = [];
    try {
      if (!await navigator.gpu?.requestAdapter()) {
        output.dataset.state = 'skip';
        output.textContent = 'WebGPU adapter unavailable';
        return;
      }
      renderer = await createTerraStaticGlbRenderer(canvas, { transmission: 'screen-space', outputColor: 'hdr-reinhard' });
      renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      const frame = {
        viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0.8, 1]),
        cameraPosition: [0, 0, 4] as const,
      };
      const samples: number[][] = [];
      for (const state of ['thin', 'volume', 'blocked'] as const) {
        await renderer.setScene(buildTransmissionGlb(state));
        if (renderer.activeDrawCount !== 2) throw new Error('Expected one opaque draw and one glass draw');
        renderer.render(frame);
        await renderer.device.queue.onSubmittedWorkDone();
        samples.push(await captureCenter());
      }

      // At this nearly normal incidence, 4% Fresnel leaves about 96% of the background.
      // The thickness map's green channel is 128/255 so its path is about one attenuation distance.
      const tone = (value: number) => Math.round(255 * (1.055 * (value / (1 + value)) ** (1 / 2.4) - 0.055));
      const expectThin = [1, 0.25, 0.1].map(value => tone(value * 0.96));
      const expectVolume = [0.25, 0.125, 0.1].map(value => tone(value * 0.96));
      const [thin, volume, blocked] = samples as [number[], number[], number[]];
      if (thin.some((value, channel) => Math.abs(value - expectThin[channel]!) > 7) ||
          volume.some((value, channel) => Math.abs(value - expectVolume[channel]!) > 7) ||
          blocked[0]! >= volume[0]! - 25) {
        throw new Error('Pixel comparison failed ' + JSON.stringify({ thin, volume, blocked, expectThin, expectVolume }));
      }
      if (errors.length) throw new Error(errors.join(' | '));
      output.dataset.state = 'pass';
      output.textContent = JSON.stringify({ thin, volume, blocked, expectThin, expectVolume }, null, 2);
    } catch (error) {
      output.dataset.state = 'fail';
      output.textContent = String(error) + '\n' + errors.join('\n');
    } finally {
      if (renderer) {
        await renderer.dispose();
        renderer.device.destroy();
      }
      button.disabled = false;
    }
  })();
});
