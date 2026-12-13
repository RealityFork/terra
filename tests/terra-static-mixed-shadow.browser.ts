import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';

function buildScene(blocker: boolean, glass = false, blockerHeight = 1): Uint8Array {
  const floor = [[-2.5, -2.5, 0], [2.5, -2.5, 0], [2.5, 2.5, 0], [-2.5, 2.5, 0]];
  const occluder = [[-0.3, -0.3, blockerHeight], [0.3, -0.3, blockerHeight], [0.3, 0.3, blockerHeight], [-0.3, 0.3, blockerHeight]];
  const opaqueQuads = blocker ? [floor, occluder] : [floor];
  const glassQuad = floor.map(([x, y]) => [x, y, 1.6]);
  const quads = glass ? [...opaqueQuads, glassQuad] : opaqueQuads;
  const positions = new Float32Array(quads.flatMap(quad =>
    [0, 1, 2, 0, 2, 3].flatMap(index => quad[index]!)));
  const normals = new Float32Array(positions.length);
  for (let i = 2; i < normals.length; i += 3) normals[i] = 1;
  const opaqueVertexCount = opaqueQuads.length * 6;
  const transmission = 'KHR_materials_transmission';
  const ior = 'KHR_materials_ior';
  const document = {
    asset: { version: '2.0' },
    extensionsUsed: glass ? ['KHR_lights_punctual', transmission, ior] : ['KHR_lights_punctual'],
    ...(glass ? { extensionsRequired: [transmission, ior] } : {}),
    extensions: { KHR_lights_punctual: { lights: [
      { type: 'point', color: [0, 1, 0], intensity: 12, range: 16 },
      { type: 'spot', color: [0, 0, 1], intensity: 36, range: 16, spot: { innerConeAngle: 0.7, outerConeAngle: 0.9 } },
    ] } },
    scene: 0,
    scenes: [{ nodes: glass ? [0, 2, 3, 4] : [0, 2, 3] }, { nodes: [1] }],
    nodes: [
      { mesh: 0 },
      { translation: [2, 0, 4], extensions: { KHR_lights_punctual: { light: 1 } } },
      { translation: [0, 0, 4], extensions: { KHR_lights_punctual: { light: 0 } } },
      { translation: [-2, 0, 4], extensions: { KHR_lights_punctual: { light: 1 } } },
      ...(glass ? [{ mesh: 1 }] : []),
    ],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, material: 0 }] },
      ...(glass ? [{ primitives: [{ attributes: { POSITION: 2, NORMAL: 3 }, material: 1 }] }] : []),
    ],
    materials: [
      { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 0.9 } },
      ...(glass ? [{
        pbrMetallicRoughness: { baseColorFactor: [0.35, 1, 0.35, 1], metallicFactor: 0, roughnessFactor: 0 },
        extensions: { [transmission]: { transmissionFactor: 1 }, [ior]: { ior: 1 } },
      }] : []),
    ],
    buffers: [{ byteLength: positions.byteLength + normals.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: opaqueVertexCount * 12 },
      { buffer: 0, byteOffset: positions.byteLength, byteLength: opaqueVertexCount * 12 },
      ...(glass ? [
        { buffer: 0, byteOffset: opaqueVertexCount * 12, byteLength: 72 },
        { buffer: 0, byteOffset: positions.byteLength + opaqueVertexCount * 12, byteLength: 72 },
      ] : []),
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: opaqueVertexCount, type: 'VEC3', min: [-2.5, -2.5, 0], max: [2.5, 2.5, blocker ? blockerHeight : 0] },
      { bufferView: 1, componentType: 5126, count: opaqueVertexCount, type: 'VEC3' },
      ...(glass ? [
        { bufferView: 2, componentType: 5126, count: 6, type: 'VEC3', min: [-2.5, -2.5, 1.6], max: [2.5, 2.5, 1.6] },
        { bufferView: 3, componentType: 5126, count: 6, type: 'VEC3' },
      ] : []),
    ],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonBytes = Math.ceil(json.byteLength / 4) * 4;
  const binBytes = positions.byteLength + normals.byteLength;
  const result = new Uint8Array(28 + jsonBytes + binBytes);
  const header = new DataView(result.buffer);
  const binHeader = 20 + jsonBytes;
  for (const [offset, value] of [[0, 0x46546c67], [4, 2], [8, result.byteLength], [12, jsonBytes],
    [16, 0x4e4f534a], [binHeader, binBytes], [binHeader + 4, 0x004e4942]]) header.setUint32(offset!, value!, true);
  result.fill(0x20, 20, binHeader);
  result.set(json, 20);
  result.set(new Uint8Array(positions.buffer), binHeader + 8);
  result.set(new Uint8Array(normals.buffer), binHeader + 8 + positions.byteLength);
  return result;
}

const result = document.querySelector<HTMLElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const camera = {
  viewProjectionMatrix: new Float32Array([
    0.4, 0, 0, 0,
    0, 0.4, 0, 0,
    0, 0, -0.1, 0,
    0, 0, 0.5, 1,
  ]),
  cameraPosition: [0, 0, 8] as const,
};
const directional = { direction: [0.7, 0, 1] as const, radiance: [1.5, 0, 0] as const };

async function readPixels(probes: readonly (readonly [number, number])[] = [[-0.7, 0], [2 / 3, 0], [0, 1.2]]): Promise<number[][]> {
  const bitmap = await createImageBitmap(canvas);
  try {
    const scratch = new OffscreenCanvas(canvas.width, canvas.height);
    const ctx = scratch.getContext('2d')!;
    ctx.drawImage(bitmap, 0, 0);
    return probes.map(([x, y]) => Array.from(ctx.getImageData(
      Math.floor((0.5 + x! * 0.2) * canvas.width), Math.floor((0.5 - y! * 0.2) * canvas.height), 1, 1,
    ).data.slice(0, 3)));
  } finally {
    bitmap.close();
  }
}

async function run() {
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    directLighting: 'bounded', gltfPunctualLights: true,
    directionalShadow: { mapSize: 256 }, spotShadow: { mapSize: 256 },
    transmission: 'screen-space', outputColor: 'hdr-reinhard',
  });
  const gpuErrors: string[] = [];
  renderer.device.addEventListener('uncapturederror', event => gpuErrors.push((event as GPUUncapturedErrorEvent).error.message));
  try {
    const render = async (blocker: boolean, glass = false, blockerHeight = 1, probes?: Parameters<typeof readPixels>[0]) => {
      await renderer.setScene(buildScene(blocker, glass, blockerHeight));
      const state = await renderer.renderWithMixedShadows(camera, directional, { spotNodeIndex: 3 });
      if (state.mode !== 'mixed-shadow' || renderer.lastFrameDiagnostics?.mode !== 'mixed-shadow') throw new Error(state.reason ?? 'Unexpected renderer mode');
      return await readPixels(probes);
    };
    const contactProbe = [[0.4, 0]] as const;
    const [openContact] = await render(false, false, 1, contactProbe);
    const [blockedContact] = await render(true, false, 0.3, contactProbe);
    if (openContact![2]! < 35 || blockedContact![2]! > openContact![2]! - 35) {
      throw new Error('The low blocker must cast a spotlight contact shadow: ' + JSON.stringify({ openContact, blockedContact }));
    }
    const original = await render(false);
    const occluded = await render(true);
    // Translate the spot to the other side. The light and the silhouette must both move.
    const pose = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 2,0,4,1]);
    const shifted = renderer.renderWithMixedShadows(camera, directional, { spotNodeIndex: 3, spotWorldMatrix: pose });
    pose[12] = -2; // The frame must own a snapshot even while it waits on the render queue.
    if ((await shifted).mode !== 'mixed-shadow') throw new Error('Moving spotlight unavailable');
    const moved = await readPixels();
    await renderer.renderWithMixedShadows(camera, directional, { spotNodeIndex: 3 });
    const after = await readPixels();
    if (moved[0]![2]! > moved[1]![2]! - 35 || Math.abs(moved[1]![2]! - occluded[0]![2]!) > 8 ||
        after.some((pixel, i) => pixel.some((v, j) => Math.abs(v - occluded[i]![j]!) > 2))) {
      throw new Error('Frame-local spotlight did not move or restore correctly: ' + JSON.stringify({ moved, occluded, after }));
    }
    pose[15] = 0;
    await renderer.renderWithMixedShadows(camera, directional, { spotNodeIndex: 3, spotWorldMatrix: pose }).then(
      () => { throw new Error('Non-affine spot pose accepted'); },
      error => { if (!String(error).includes('affine')) throw error; },
    );
    const restored = await render(false);
    const tinted = await render(false, true);
    const tintedOccluded = await render(true, true);

    // The floor is one plane. At a grazing angle its depth changes across each
    // PCF footprint, but it has no blocker and should receive the full red light.
    await renderer.setScene(buildScene(false));
    const grazing = { direction: [1, 0, 0.12] as const, radiance: [8, 0, 0] as const };
    const floorProbes = Array.from({ length: 24 }, (_, i) => [-1.5 + i * 0.125, 0.45] as const);
    const grazingState = await renderer.renderWithMixedShadows(camera, grazing, { spotNodeIndex: 3 });
    if (grazingState.mode !== 'mixed-shadow') throw new Error(grazingState.reason ?? 'Grazing shadow unavailable');
    const shadowedFloor = await readPixels(floorProbes);
    renderer.render(camera, { directLights: [{ kind: 'directional', light: {
      directionToLight: grazing.direction, irradiance: grazing.radiance,
    } }] });
    const unshadowedFloor = await readPixels(floorProbes);
    const grazingFloorMaxError = Math.max(...shadowedFloor.map((pixel, i) =>
      Math.abs(pixel[0]! - unshadowedFloor[i]![0]!)));
    if (unshadowedFloor.some(pixel => pixel[0]! < 35) || grazingFloorMaxError > 5) {
      throw new Error('A grazing light must illuminate the unoccluded floor: ' + JSON.stringify({
        grazingFloorMaxError, shadowed: shadowedFloor.map(pixel => pixel[0]), unshadowed: unshadowedFloor.map(pixel => pixel[0]),
      }));
    }
    const invalid = await renderer.renderWithMixedShadows(camera, directional, { spotNodeIndex: 1 });
    if (invalid.mode !== 'direct-fallback') throw new Error('An inactive spot must not cast shadows');
    await renderer.device.queue.onSubmittedWorkDone();
    const details = JSON.stringify({ original, occluded, restored, tinted, tintedOccluded, openContact, blockedContact, grazingFloorMaxError, gpuErrors });
    if (gpuErrors.length) throw new Error(details);
    const close = (a: number, b: number) => Math.abs(a - b) <= 5;
    const [left, right, open] = original;
    const [leftShadow, rightShadow, openShadow] = occluded;
    if (left!.some(channel => channel < 25) || right!.some(channel => channel < 25)) throw new Error('Both shadowed sources and the fill must illuminate the receiver: ' + details);
    if (leftShadow![0]! > left![0]! - 35 || !close(leftShadow![1]!, left![1]!) || !close(leftShadow![2]!, left![2]!)) {
      throw new Error('Directional blocker must remove only red at the left probe: ' + details);
    }
    if (rightShadow![2]! > right![2]! - 35 || !close(rightShadow![0]!, right![0]!) || !close(rightShadow![1]!, right![1]!)) {
      throw new Error('Spot blocker must remove only blue at the right probe: ' + details);
    }
    if (!open!.every((channel, i) => close(channel, openShadow![i]!)) ||
        !original.every((pixel, i) => pixel.every((channel, j) => close(channel, restored[i]![j]!)))) {
      throw new Error('Open pixels must stay stable and both maps must clear after scene replacement: ' + details);
    }
    if (tinted[2]![0]! >= open![0]! - 14 || !close(tinted[2]![1]!, open![1]!) || tinted[2]![2]! >= open![2]! - 14) {
      throw new Error('Glass must tint the captured color while transmitting green: ' + details);
    }
    if (tintedOccluded[0]![0]! >= tinted[0]![0]! - 12 || tintedOccluded[1]![2]! >= tinted[1]![2]! - 12) {
      throw new Error('Both opaque shadow maps must remain visible through glass: ' + details);
    }
    result.textContent = 'PASS ' + details;
    result.dataset.state = 'pass';
  } finally {
    await renderer.dispose();
  }
}
void run().catch(error => {
  result.textContent = error instanceof Error ? error.stack ?? error.message : String(error);
  result.dataset.state = 'fail';
});
