import { createTerraStaticGlbRenderer, type TerraStaticGlbRendererFrame } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { buildGltfPbrTextureGlb } from './terra-gltf-pbr-texture-fixture.ts';
import { buildTerraStaticRendererEmissiveFixture } from './terra-static-glb-renderer-emissive-strength-fixture.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';
import { terraStaticRendererLinearToSrgbCpu } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererIorClearcoatGlb } from './terra-static-glb-renderer-ior-clearcoat-fixture.ts';

const output = document.querySelector<HTMLElement>('#result');
const canvas = document.querySelector<HTMLCanvasElement>('#canvas');

async function assertRejects(promise: Promise<unknown>, pattern: RegExp): Promise<void> {
  try { await promise; } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (pattern.test(message)) return;
    throw new Error('Expected rejection matching ' + pattern + ', got: ' + message);
  }
  throw new Error('Expected operation to reject with ' + pattern);
}

async function readCanvasPixel(canvas: HTMLCanvasElement, x: number, y: number): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error('Canvas texture readback failed')));
  });
  const bitmap = await createImageBitmap(blob);
  try {
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width;
    scratch.height = bitmap.height;
    const context = scratch.getContext('2d');
    if (!context) throw new Error('2D context unavailable for readback verification');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(x, y, 1, 1).data;
  } finally {
    bitmap.close();
  }
}

async function run(): Promise<void> {
  if (!output || !canvas) throw new Error('Renderer fixture DOM is incomplete');
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const renderer = await createTerraStaticGlbRenderer(canvas);
  const info = renderer.device.adapterInfo;
  const adapterLabel = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' / ') || 'not disclosed by browser';
  const adapterOutput = document.createElement('p');
  adapterOutput.textContent = 'WebGPU adapter: ' + adapterLabel;
  output.insertAdjacentElement('beforebegin', adapterOutput);
  try {
    const frame = {
      viewProjectionMatrix: new Float32Array([
        0.8, 0, 0, 0,
        0, 0.8, 0, 0,
        0, 0, 0.5, 0,
        0, 0, 0.5, 1,
      ]),
      cameraPosition: [0, 0, 4] as const,
    };
    await renderer.setScene(buildStaticRendererGlb({ baseColor: [0.8, 0.15, 0.08, 1] }));
    if (renderer.activeDrawCount !== 2) throw new Error('Scene A expected two independent mesh-instance draws');
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();

    const maskedPixel = async (glb: Uint8Array) => {
      await renderer.setScene(glb);
      renderer.render(frame);
      await renderer.device.queue.onSubmittedWorkDone();
      return readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
    };
    const maskedBelow = await maskedPixel(buildStaticRendererGlb({
      alphaMode: 'MASK', baseColor: [0.8, 0.25, 0.12, 0.49],
    }));
    const maskedAtCutoff = await maskedPixel(buildStaticRendererGlb({
      alphaMode: 'MASK', baseColor: [0.8, 0.25, 0.12, 0.5],
    }));
    const maskedTexture = await maskedPixel(buildStaticRendererGlb({
      alphaMode: 'MASK', baseColor: [0.8, 0.25, 0.12, 1],
      texture: true, textureColor: [255, 255, 255, 0],
    }));
    const maskEnergy = (pixel: Uint8ClampedArray) => pixel[0]! + pixel[1]! + pixel[2]!;
    if (maskEnergy(maskedAtCutoff) <= maskEnergy(maskedBelow) + 8 ||
        Math.max(...Array.from(maskedBelow, (value, index) => Math.abs(value - maskedTexture[index]!))) > 2) {
      throw new Error('MASK factor/cutoff/texture alpha readback mismatch: ' +
        [maskedBelow, maskedAtCutoff, maskedTexture].map(pixel => Array.from(pixel).join(',')).join(' / '));
    }

    await renderer.setScene(buildStaticRendererGlb({ baseColor: [0.08, 0.25, 0.9, 1] }));
    if (renderer.activeDrawCount !== 2) throw new Error('Scene B expected two independent mesh-instance draws');
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const texturedGlb = buildStaticRendererGlb({
      texture: true,
      textureColor: [0, 0, 255, 255],
      baseColor: [1, 1, 1, 1],
      minFilter: 9987,
    });
    await renderer.setScene(texturedGlb);
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const center = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
    if (center[2]! <= center[0]! + 20) throw new Error('Embedded blue sRGB baseColorTexture did not affect the rendered center pixel: ' + Array.from(center).join(','));

    const baseOnly = buildGltfPbrTextureGlb({
      baseColorSharesMrTexture: true,
      includeMetallicRoughness: false,
      includeNormal: false,
      includeOcclusion: false,
    });
    await renderer.setScene(baseOnly);
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const baseOnlyPixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));

    await renderer.setScene(buildGltfPbrTextureGlb({
      baseColorSharesMrTexture: true,
      includeMetallicRoughness: false,
      includeNormal: false,
      includeOcclusion: true,
    }));
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const occlusionOnlyPixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
    const occlusionDelta = Math.max(...baseOnlyPixel.map((value, index) => Math.abs(value - occlusionOnlyPixel[index]!)));
    if (occlusionDelta > 1) throw new Error('Occlusion texture changed direct-only lighting; max RGBA delta=' + occlusionDelta);

    await renderer.setScene(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true }));
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const fullPbrPixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
    const pbrDelta = Math.max(...baseOnlyPixel.map((value, index) => Math.abs(value - fullPbrPixel[index]!)));
    if (pbrDelta < 3) throw new Error('MR/normal maps did not affect the public renderer output; max RGBA delta=' + pbrDelta);

    const emissiveGlb = buildTerraStaticRendererEmissiveFixture({ strength: 8, required: true });
    const emissiveScene = parseStaticSceneGLB(emissiveGlb, undefined, { emissiveStrengthHandling: 'external' });
    const emissive = prepareTerraStaticRendererEmissiveMaterial(emissiveScene.materials[0]!);
    await renderer.setScene(emissiveGlb);
    renderer.render(frame);
    await renderer.device.queue.onSubmittedWorkDone();
    const emissivePixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
    const expectedSrgb = Array.from(emissive.evaluate(), (value) => Math.round(terraStaticRendererLinearToSrgbCpu(value) * 255));
    for (let channel = 0; channel < 3; channel += 1) {
      if (Math.abs(emissivePixel[channel]! - expectedSrgb[channel]!) > 2) {
        throw new Error('Public renderer emissiveStrength GPU pixel mismatch in channel ' + channel + ': GPU=' + emissivePixel[channel] + ' CPU=' + expectedSrgb[channel]);
      }
    }
    if (renderer.status !== 'ready') throw new Error('Renderer did not remain ready after emissiveStrength scene replacement');

    await renderer.dispose();
    const giRenderer = await createTerraStaticGlbRenderer(canvas, { patchGi: { radius: 1 } });
    try {
      if (giRenderer.patchGiStatus.state === 'unsupported') throw new Error('Opt-in GI pipeline is unavailable: ' + giRenderer.patchGiStatus.reason);
      await giRenderer.setScene(buildTerraStaticRendererEmissiveFixture({ strength: 0, required: true }));
      if (giRenderer.patchGiStatus.state !== 'ready') throw new Error('Emissive-strength zero fixture should enter the bounded GI subset: ' + giRenderer.patchGiStatus.reason);
      await giRenderer.renderWithPatchGi(frame, { directLights: [] });
      await giRenderer.device.queue.onSubmittedWorkDone();
      const noAmbientPixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
      if (noAmbientPixel[0]! > 1 || noAmbientPixel[1]! > 1 || noAmbientPixel[2]! > 1) {
        throw new Error('Opt-in GI produced a nonzero ambient fallback with no light or emission: ' + Array.from(noAmbientPixel).join(','));
      }
      await giRenderer.setScene(emissiveGlb);
      if (giRenderer.patchGiStatus.state !== 'ready') throw new Error('Emissive GLB lost GI scene eligibility: ' + giRenderer.patchGiStatus.reason);
      await giRenderer.renderWithPatchGi(frame, { directLights: [] });
      await giRenderer.device.queue.onSubmittedWorkDone();
      const giEmissivePixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
      if (giEmissivePixel[0]! <= 0 || giEmissivePixel[1]! <= 0 || giEmissivePixel[2]! <= 0) {
        throw new Error('Opt-in GI PBR lost factor-only emissiveStrength output: ' + Array.from(giEmissivePixel).join(','));
      }
    } finally {
      await giRenderer.dispose();
    }

    const iorRenderer = await createTerraStaticGlbRenderer(canvas, { iorClearcoat: 'factor-only-direct', directLighting: 'bounded' });
    try {
      const coatedGlb = buildStaticRendererIorClearcoatGlb({ ior: 2.1, clearcoatFactor: 0.9, clearcoatRoughnessFactor: 0.18 });
      await iorRenderer.setScene(coatedGlb);
      iorRenderer.render(frame);
      await iorRenderer.device.queue.onSubmittedWorkDone();
      const coatedPixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
      if (coatedPixel[0]! + coatedPixel[1]! + coatedPixel[2]! <= 12) {
        throw new Error('Public renderer 192-byte IOR+clearcoat pipeline produced no visible direct response: ' + Array.from(coatedPixel).join(','));
      }
      const light = { kind: 'directional' as const, light: {
        directionToLight: [0, 0, 1] as const, irradiance: [0.3, 0.3, 0.3] as const,
      } };
      const renderLit = async (directLights: readonly (typeof light)[]) => {
        iorRenderer.render(frame, { directLights });
        await iorRenderer.device.queue.onSubmittedWorkDone();
        return readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
      };
      const dark = await renderLit([]);
      const one = await renderLit([light]);
      const two = await renderLit([light, light]);
      const energy = (pixel: Uint8ClampedArray) => pixel[0]! + pixel[1]! + pixel[2]!;
      if (!(energy(one) > energy(dark) + 4 && energy(two) > energy(one) + 4)) {
        throw new Error('Bounded IOR+clearcoat lighting did not respond to zero/one/two sources: ' +
          [dark, one, two].map(pixel => Array.from(pixel).join(',')).join(' / '));
      }
      iorRenderer.render(frame);
      await iorRenderer.device.queue.onSubmittedWorkDone();
      const activeDrawCount = iorRenderer.activeDrawCount;
      const beforeRejectedCandidate = Array.from(coatedPixel);
      await assertRejects(
        iorRenderer.setScene(buildStaticRendererIorClearcoatGlb({ texture: true, ior: 2.1, clearcoatFactor: 0.9 })),
        /factor-only direct material textures are unsupported/,
      );
      if (iorRenderer.activeDrawCount !== activeDrawCount) throw new Error('Rejected IOR+clearcoat candidate replaced the active scene');
      iorRenderer.render(frame);
      await iorRenderer.device.queue.onSubmittedWorkDone();
      const retainedPixel = await readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
      const retainedDelta = Math.max(...beforeRejectedCandidate.map((value, index) => Math.abs(value - retainedPixel[index]!)));
      if (retainedDelta > 1) throw new Error('Rejected IOR+clearcoat candidate changed the active rendered scene; max pixel delta=' + retainedDelta);
      if (iorRenderer.status !== 'ready') throw new Error('IOR+clearcoat public renderer did not remain ready after transactional rejection');
    } finally {
      await iorRenderer.dispose();
    }

    const doubleRenderer = await createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded' });
    try {
      const doubleGlb = buildStaticRendererGlb({ doubleSided: true, alphaMode: 'MASK' });
      await doubleRenderer.setScene(doubleGlb);
      const frontFrame = { ...frame, cameraPosition: [0, 0, 4] as const };
      const backMatrix = new Float32Array(frame.viewProjectionMatrix);
      backMatrix[0] = -backMatrix[0]!;
      const backFrame = { viewProjectionMatrix: backMatrix, cameraPosition: [0, 0, -4] as const };
      const readLit = async (camera: TerraStaticGlbRendererFrame, z: number) => {
        doubleRenderer.render(camera, { directLights: [
          { kind: 'directional', light: { directionToLight: [0, 0, z], irradiance: [1, 1, 1] } },
        ] });
        await doubleRenderer.device.queue.onSubmittedWorkDone();
        return readCanvasPixel(canvas, Math.floor(canvas.width / 2), Math.floor(canvas.height / 2));
      };
      const front = await readLit(frontFrame, 1);
      const back = await readLit(backFrame, -1);
      await doubleRenderer.setScene(buildStaticRendererGlb({ doubleSided: false, alphaMode: 'MASK' }));
      const culledBack = await readLit(backFrame, -1);
      const energy = (pixel: Uint8ClampedArray) => pixel[0]! + pixel[1]! + pixel[2]!;
      if (energy(front) <= energy(culledBack) + 8 || energy(back) <= energy(culledBack) + 8) {
        throw new Error('Double-sided front/back response did not exceed the single-sided culled back: ' +
          [front, back, culledBack].map(pixel => Array.from(pixel).join(',')).join(' / '));
      }
    } finally {
      await doubleRenderer.dispose();
    }

    output.textContent = 'PASS: public renderer routed factor-only IOR+clearcoat GLB through its 192-byte direct pipeline; rejected textured candidate preserved prior scene. PBR/emissive/GI checks passed.';
    output.dataset.state = 'pass';
  } finally {
    await renderer.dispose();
  }
}

void run().catch((error: unknown) => {
  if (output) {
    output.textContent = 'FAIL: ' + (error instanceof Error ? (error.stack ?? error.message) : String(error));
    output.dataset.state = 'fail';
  }
});
