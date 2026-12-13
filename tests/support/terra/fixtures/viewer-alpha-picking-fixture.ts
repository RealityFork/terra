import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { buildViewerTextureTransformFixtureGlb } from './viewer-texture-transform-fixture.ts';

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

/** Build a self-authored overlapping MASK/OPAQUE GLB for CPU picking demos. */
export function buildViewerAlphaPickingFixtureGlb(): Uint8Array {
  const source = parseGLB(buildViewerTextureTransformFixtureGlb());
  if (!source.bin) throw new Error('Alpha picking fixture requires an embedded GLB BIN chunk.');
  const document = structuredClone(source.json) as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>> | undefined;
  const meshes = document.meshes as Array<Record<string, unknown>> | undefined;
  if (!materials?.[0] || !meshes?.[0]) throw new Error('Base texture fixture is malformed.');

  const mask = materials[0]!;
  mask.alphaMode = 'MASK';
  mask.alphaCutoff = 0.5;
  const pbr = mask.pbrMetallicRoughness as Record<string, unknown>;
  pbr.baseColorFactor = [1, 1, 1, 0];
  const opaque = structuredClone(mask);
  opaque.alphaMode = 'OPAQUE';
  (opaque.pbrMetallicRoughness as Record<string, unknown>).baseColorFactor = [1, 1, 1, 1];
  materials.push(opaque);

  const sourceMesh = meshes[0]!;
  meshes.push({
    ...structuredClone(sourceMesh),
    primitives: (sourceMesh.primitives as Array<Record<string, unknown>>).map(primitive => ({
      ...primitive,
      material: 1,
    })),
  });
  document.nodes = [
    { name: 'Front transparent MASK', mesh: 0, translation: [0, 0, 0.2] },
    { name: 'Rear OPAQUE', mesh: 1, translation: [0, 0, 0.5] },
  ];
  document.scenes = [{ nodes: [0, 1] }];
  document.scene = 0;

  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(source.bin.length);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeaderOffset = 20 + jsonLength;
  view.setUint32(binHeaderOffset, binLength, true);
  view.setUint32(binHeaderOffset + 4, 0x004e4942, true);
  glb.set(source.bin, binHeaderOffset + 8);
  return glb;
}
