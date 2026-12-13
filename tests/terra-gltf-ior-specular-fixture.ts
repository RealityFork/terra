import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

export const TERRA_IOR_SPECULAR_FIXTURE_CASES = [
  { name: 'defaults', ior: 1.5, specularFactor: 1, specularColorFactor: [1, 1, 1] },
  { name: 'colored-mid', ior: 1.33, specularFactor: 0.5, specularColorFactor: [2, 0.5, 10] },
  { name: 'ior-zero-compatibility', ior: 0, specularFactor: 0.3, specularColorFactor: [2, 2, 2] },
  { name: 'specular-disabled', ior: 2.42, specularFactor: 0, specularColorFactor: [2.5, 0.25, 8] },
  { name: 'large-finite-ior', ior: 3.4028234663852886e38, specularFactor: 0.75, specularColorFactor: [1, 0.5, 0.1] },
] as const;

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binChunkOffset = 20 + jsonLength;
  view.setUint32(binChunkOffset, binLength, true);
  view.setUint32(binChunkOffset + 4, 0x004e4942, true);
  bytes.set(bin, binChunkOffset + 8);
  return bytes;
}

/** Self-contained, valid GLB with actual nodes/primitive and five combined IOR/specular materials. */
export function createGltfIorSpecularFixtureGlb(): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('IOR+specular fixture base GLB must contain a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  document.extensionsUsed = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR];
  document.extensionsRequired = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR];

  document.materials = TERRA_IOR_SPECULAR_FIXTURE_CASES.map((fixtureCase, index) => ({
    name: 'IOR plus specular fixture ' + index + ' ' + fixtureCase.name,
    extensions: {
      [KHR_MATERIALS_IOR]: { ior: fixtureCase.ior },
      [KHR_MATERIALS_SPECULAR]: {
        specularFactor: fixtureCase.specularFactor,
        specularColorFactor: fixtureCase.specularColorFactor,
      },
    },
  }));
  return packGlb(document, parsed.bin);
}
