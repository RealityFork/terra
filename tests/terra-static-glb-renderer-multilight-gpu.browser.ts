import {
  createTerraStaticGlbRenderer,
  type TerraStaticGlbRendererPatchGiFrameOptions,
} from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

const result = document.querySelector<HTMLElement>('#result');
const canvas = document.querySelector<HTMLCanvasElement>('#canvas');

async function readCenter(canvasElement: HTMLCanvasElement): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvasElement.toBlob((value) => value ? resolve(value) : reject(new Error('Canvas readback failed')));
  });
  const bitmap = await createImageBitmap(blob);
  try {
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width;
    scratch.height = bitmap.height;
    const context = scratch.getContext('2d');
    if (!context) throw new Error('2D readback context unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(Math.floor(bitmap.width / 2), Math.floor(bitmap.height / 2), 1, 1).data;
  } finally {
    bitmap.close();
  }
}

function rgbEnergy(pixel: Uint8ClampedArray): number {
  return pixel[0]! + pixel[1]! + pixel[2]!;
}

function report(message: string, state: 'running' | 'pass' | 'fail'): void {
  if (!result) return;
  result.textContent = message;
  result.dataset.state = state;
}

async function run(): Promise<void> {
  if (!result || !canvas) throw new Error('Fixture DOM is incomplete');
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    patchGi: { radius: 12, minNormalDot: 0.25, historyWeight: 0 },
  });
  try {
    const scene = buildStaticRendererGlb({ baseColor: [0.8, 0.25, 0.12, 1] });
    await renderer.setScene(scene);
    if (renderer.patchGiStatus.state !== 'ready') {
      throw new Error('Patch GI scene is unavailable: ' + (renderer.patchGiStatus.reason ?? 'unknown reason'));
    }
    const frame = {
      viewProjectionMatrix: new Float32Array([
        0.8, 0, 0, 0,
        0, 0.8, 0, 0,
        0, 0, 0.5, 0,
        0, 0, 0.5, 1,
      ]),
      cameraPosition: [0, 0, 4] as const,
    };
    const renderAndRead = async (directLights?: TerraStaticGlbRendererPatchGiFrameOptions['directLights']) => {
      await renderer.renderWithPatchGi(frame, directLights === undefined ? {} : { directLights });
      await renderer.device.queue.onSubmittedWorkDone();
      return readCenter(canvas);
    };

    const noLight = await renderAndRead([]);
    const spotBase = {
      kind: 'spot' as const,
      light: {
        type: 'spot' as const,
        position: [0, 0, 3] as const,
        emissionDirection: [0, 0, -1] as const,
        color: [1, 1, 1] as const,
        intensity: 20,
        range: 8,
        innerConeAngle: 0.2,
        outerConeAngle: 0.45,
      },
    };
    const outsideCone = await renderAndRead([{
      ...spotBase,
      light: { ...spotBase.light, emissionDirection: [0, 0, 1] as const },
    }]);
    const inCone = await renderAndRead([spotBase]);
    const mixed = await renderAndRead([
      { kind: 'directional' as const, light: { directionToLight: [0, 0, 1] as const, irradiance: [5, 5, 5] as const } },
      spotBase,
      { kind: 'point' as const, light: { position: [0, 0, 3] as const, intensity: [2, 2, 2] as const } },
    ]);
    const details = [
      'no-light=' + Array.from(noLight).join(','),
      'outside-cone=' + Array.from(outsideCone).join(','),
      'in-cone=' + Array.from(inCone).join(','),
      'mixed=' + Array.from(mixed).join(','),
    ].join('\n');
    if (rgbEnergy(noLight) > 6) throw new Error('No-light GI unexpectedly produced a nonzero center pixel: ' + details);
    if (rgbEnergy(outsideCone) > rgbEnergy(noLight) + 3) {
      throw new Error('Spot source outside its cone contributed visible direct/indirect energy: ' + details);
    }
    if (rgbEnergy(inCone) < rgbEnergy(outsideCone) + 18) {
      throw new Error('Moving spot emission into the cone did not brighten the production renderer pixel: ' + details);
    }
    if (rgbEnergy(mixed) < rgbEnergy(inCone) + 12) {
      throw new Error('Adding directional and point sources did not add their direct contributions: ' + details);
    }
    report('PASS\n' + details, 'pass');
  } finally {
    await renderer.dispose();
  }
}

void run().catch((error) => report(error instanceof Error ? error.stack ?? error.message : String(error), 'fail'));
