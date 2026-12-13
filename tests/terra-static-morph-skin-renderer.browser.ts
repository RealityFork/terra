import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';

const output = document.querySelector<HTMLElement>('#result');
const canvas = document.querySelector<HTMLCanvasElement>('#canvas');

async function readCanvas(canvasElement: HTMLCanvasElement): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvasElement.toBlob(value => value ? resolve(value) : reject(new Error('Canvas readback failed')));
  });
  const bitmap = await createImageBitmap(blob);
  try {
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d');
    if (!context) throw new Error('2D readback context is unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, scratch.width, scratch.height).data;
  } finally { bitmap.close(); }
}

function changedPixels(a: Uint8ClampedArray, b: Uint8ClampedArray, threshold: number): number {
  if (a.length !== b.length) throw new Error('Readback dimensions changed');
  let count = 0;
  for (let i = 0; i < a.length; i += 4) {
    if (Math.max(Math.abs(a[i]! - b[i]!), Math.abs(a[i + 1]! - b[i + 1]!),
      Math.abs(a[i + 2]! - b[i + 2]!)) > threshold) count++;
  }
  return count;
}

function foregroundPixels(image: Uint8ClampedArray): number {
  let count = 0;
  for (let i = 0; i < image.length; i += 4) {
    if (Math.max(Math.abs(image[i]! - image[0]!), Math.abs(image[i + 1]! - image[1]!),
      Math.abs(image[i + 2]! - image[2]!)) > 8) count++;
  }
  return count;
}

async function run(): Promise<void> {
  if (!output || !canvas) throw new Error('Fixture DOM is incomplete');
  if (!navigator.gpu) { output.textContent = 'SKIP: WebGPU is unavailable'; output.dataset.state = 'skip'; return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { output.textContent = 'SKIP: no WebGPU adapter'; output.dataset.state = 'skip'; return; }
  const device = await adapter.requestDevice();
  let renderer: Awaited<ReturnType<typeof createTerraStaticGlbRenderer>> | undefined;
  let scopeOpen = false;
  try {
    renderer = await createTerraStaticGlbRenderer(canvas, {
      device, morphSkinPnt: 'single-draw', directionalShadow: { mapSize: 64 },
    });
    await renderer.setScene(buildMorphSkinPntAnimatedGlb({ normalMap: true, singularEndpointOnly: true }));
    if (renderer.morphSkinClips.length < 3 || renderer.morphSkinClip?.index !== 0) {
      throw new Error('Expected three source clips and initial clip 0');
    }
    const frame = {
      viewProjectionMatrix: new Float32Array([
        0.9, 0, 0, 0, 0, 0.9, 0, 0, 0, 0, 0.5, 0, 0, 0, 0.5, 1,
      ]),
      cameraPosition: [0, 0, 4] as const,
    };
    device.pushErrorScope('validation');
    scopeOpen = true;
    const sample = async (clip: number, elapsed: number) => {
      await renderer!.selectMorphSkinClip(clip);
      await renderer!.setMorphSkinTime(elapsed);
      renderer!.render(frame);
      await device.queue.onSubmittedWorkDone();
      return readCanvas(canvas!);
    };
    const start = await sample(0, 0);
    const posed = await sample(0, 0.8);
    const alternate = await sample(1, 0.8);
    const visible = [start, posed, alternate].map(foregroundPixels);
    const poseDelta = changedPixels(start, posed, 8);
    const clipDelta = changedPixels(posed, alternate, 8);
    if (visible.some(count => count < 100) || poseDelta < 40 || clipDelta < 40) {
      throw new Error('Morph+skin pixel response too small: visible=' + visible.join(',') +
        ', poseChanges=' + poseDelta + ', clipChanges=' + clipDelta);
    }
    const shadow = await renderer.renderWithDirectionalShadow(frame, {
      direction: [0, 1, 1], radiance: [1, 1, 1],
    });
    if (shadow.mode !== 'direct-fallback' || !/morph\+skin/i.test(shadow.reason ?? '')) {
      throw new Error('Expected morph+skin direct fallback for directional shadows');
    }
    await device.queue.onSubmittedWorkDone();
    const fallback = await readCanvas(canvas);
    if (changedPixels(alternate, fallback, 2) > 8) {
      throw new Error('Shadow fallback changed the current deformed direct image');
    }
    const priorModels = renderer.getInstances().map(item => Array.from(item.worldMatrix));
    await renderer.selectMorphSkinClip(2);
    await renderer.setMorphSkinTime(1);
    let rejected = false;
    try { renderer.render(frame); } catch { rejected = true; }
    if (!rejected) throw new Error('Singular joint pose was not rejected before draw');
    const afterModels = renderer.getInstances().map(item => Array.from(item.worldMatrix));
    if (JSON.stringify(afterModels) !== JSON.stringify(priorModels)) {
      throw new Error('Invalid pose changed last submitted instance matrices');
    }
    const validation = await device.popErrorScope();
    scopeOpen = false;
    if (validation) throw new Error('WebGPU validation: ' + validation.message);
    const info = device.adapterInfo;
    const adapterLabel = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' / ') || 'not disclosed';
    output.textContent = 'PASS: public morph+skin pixel poses and clip switch; shadow direct fallback; singular pose rejected. ' +
      'visible=' + visible.join(',') + '; poseChanges=' + poseDelta + '; clipChanges=' + clipDelta + '; adapter=' + adapterLabel;
    output.dataset.state = 'pass';
  } finally {
    if (scopeOpen) await device.popErrorScope().catch(() => null);
    await renderer?.dispose();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  if (output) {
    output.textContent = 'FAIL: ' + (error instanceof Error ? (error.stack ?? error.message) : String(error));
    output.dataset.state = 'fail';
  }
});
