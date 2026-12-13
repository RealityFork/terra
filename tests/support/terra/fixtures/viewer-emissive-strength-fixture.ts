import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../../../../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { KHR_TEXTURE_TRANSFORM } from '../../../../src/terra/gltf/materials/gltf-texture-transform.ts';
import { buildViewerTextureTransformFixtureGlb } from './viewer-texture-transform-fixture.ts';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(binary.length);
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
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(binary, binHeader + 8);
  return bytes;
}

/** Self-contained static GLB with an sRGB emissive map and HDR emissive strength. */
export function buildViewerEmissiveStrengthFixtureGlb(): Uint8Array {
  const source = parseGLB(buildViewerTextureTransformFixtureGlb());
  if (!source.bin) throw new Error('Emissive-strength fixture source GLB must include a BIN chunk.');
  const document = structuredClone(source.json) as Record<string, unknown>;
  const extensionsUsed = Array.isArray(document.extensionsUsed)
    ? [...document.extensionsUsed as string[]]
    : [];
  document.extensionsUsed = [
    ...extensionsUsed.filter((name) => name !== KHR_TEXTURE_TRANSFORM),
    KHR_MATERIALS_EMISSIVE_STRENGTH,
  ];

  const materials = document.materials as Array<Record<string, unknown>>;
  const material = materials?.[0];
  if (!material) throw new Error('Emissive-strength fixture source GLB has no material.');
  const pbr = material.pbrMetallicRoughness as Record<string, unknown>;
  const baseColorTexture = pbr.baseColorTexture as Record<string, unknown>;
  delete baseColorTexture.extensions;
  material.emissiveTexture = { index: 0 };
  material.emissiveFactor = [0.8, 0.8, 0.8];
  material.extensions = {
    ...(material.extensions as Record<string, unknown> | undefined),
    [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 4 },
  };

  return packGlb(document, source.bin);
}
