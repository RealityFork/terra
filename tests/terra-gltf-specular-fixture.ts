import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

export const TERRA_SPECULAR_FIXTURE_CASES = [
  { name: 'defaults', payload: {} },
  { name: 'zero-strength', payload: { specularFactor: 0, specularColorFactor: [9, 3, 1] } },
  { name: 'colored-and-above-one', payload: { specularFactor: 0.5, specularColorFactor: [2, 0.5, 50] } },
  { name: 'clamped-f0', payload: { specularFactor: 1, specularColorFactor: [3.4028234663852886e38, 1, 0] } },
] as const;

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

export function createGltfSpecularGpuFixtureGlb(): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('Specular fixture base GLB must have a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  document.extensionsUsed = [KHR_MATERIALS_SPECULAR];
  document.extensionsRequired = [KHR_MATERIALS_SPECULAR];
  document.materials = TERRA_SPECULAR_FIXTURE_CASES.map(({ name, payload }) => ({
    name: 'Specular GPU ' + name,
    extensions: { [KHR_MATERIALS_SPECULAR]: payload },
  }));
  return packGlb(document, parsed.bin);
}
