import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererMixedIorSpecularGlb } from './terra-static-scene-ior-specular-fixture.ts';

const result = document.querySelector<HTMLElement>('#result');
const canvas = document.querySelector<HTMLCanvasElement>('#canvas');

async function readPixel(x: number, y: number): Promise<Uint8ClampedArray> {
  if (!canvas) throw new Error('fixture canvas is missing');
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error('canvas readback failed')));
  });
  const bitmap = await createImageBitmap(blob);
  try {
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width;
    scratch.height = bitmap.height;
    const context = scratch.getContext('2d');
    if (!context) throw new Error('2D canvas context is unavailable for readback');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(x, y, 1, 1).data;
  } finally {
    bitmap.close();
  }
}

function maxRgbDelta(a: Uint8ClampedArray, b: Uint8ClampedArray): number {
  return Math.max(Math.abs(a[0]! - b[0]!), Math.abs(a[1]! - b[1]!), Math.abs(a[2]! - b[2]!));
}

async function run(): Promise<void> {
  if (!result || !canvas) throw new Error('fixture DOM is incomplete');
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const renderer = await createTerraStaticGlbRenderer(canvas, { iorSpecular: 'factor-only-direct' });
  try {
    const frame = {
      viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      cameraPosition: [0, 0, 4] as const,
    };
    const baselineGlb = buildStaticRendererMixedIorSpecularGlb({ withoutExtension: true });
    await renderer.setScene(baselineGlb);
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const baselineLeft = await readPixel(Math.floor(canvas.width * 0.25), Math.floor(canvas.height * 0.5));
    const baselineRight = await readPixel(Math.floor(canvas.width * 0.75), Math.floor(canvas.height * 0.5));

    const extensionGlb = buildStaticRendererMixedIorSpecularGlb();
    await renderer.setScene(extensionGlb);
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const extensionLeft = await readPixel(Math.floor(canvas.width * 0.25), Math.floor(canvas.height * 0.5));
    const extensionRight = await readPixel(Math.floor(canvas.width * 0.75), Math.floor(canvas.height * 0.5));

    const unchangedBaseline = maxRgbDelta(baselineLeft, extensionLeft);
    if (unchangedBaseline > 2) {
      throw new Error('baseline primitive changed when IOR/specular was enabled: ' +
        Array.from(baselineLeft).join(',') + ' → ' + Array.from(extensionLeft).join(','));
    }
    const extensionDelta = maxRgbDelta(baselineRight, extensionRight);
    if (extensionDelta < 3) {
      throw new Error('factor-only IOR/specular production pipeline did not change the matching material pixel: ' +
        Array.from(baselineRight).join(',') + ' → ' + Array.from(extensionRight).join(','));
    }
    if (renderer.activeDrawCount !== 2) throw new Error('mixed GLB should produce separate baseline and IOR/specular draws');
    result.textContent = 'PASS: production static renderer compiled and drew mixed baseline/IOR+specular GLB; left baseline delta=' +
      unchangedBaseline + ', right extension delta=' + extensionDelta + '; pixels baseline=' +
      Array.from(baselineRight).join(',') + ' extension=' + Array.from(extensionRight).join(',');
    result.dataset.state = 'pass';
  } finally {
    await renderer.dispose();
  }
}

void run().catch((error: unknown) => {
  if (result) {
    result.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    result.dataset.state = 'fail';
  }
});
