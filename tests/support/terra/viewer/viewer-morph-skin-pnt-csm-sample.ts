import { buildMorphSkinPntAnimatedGlb } from '../fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { parseGLB } from '../../../../src/terra/gltf/glb.ts';

type JsonObject = Record<string, unknown>;

/**
 * Build the small user-loadable morph+skin CSM sample.
 * It keeps two finite, supported animation clips and an embedded tangent-space
 * normal map; the singular failure clip from the broader test fixture is omitted.
 */
export function buildTerraMorphSkinPntCsmSampleGlb(): Uint8Array {
  const parsed = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  if (!parsed.bin) throw new Error('morph+skin sample source GLB has no BIN chunk');
  const document = JSON.parse(JSON.stringify(parsed.json)) as JsonObject;
  if (!Array.isArray(document.animations) || document.animations.length < 2) {
    throw new Error('morph+skin sample source must contain two supported clips');
  }
  document.animations = document.animations.slice(0, 2);
  const asset = document.asset as JsonObject | undefined;
  if (asset && typeof asset === 'object') {
    asset.generator = 'Terra viewer morph+skin CSM sample';
  }
  return encodeGlb(document, new Uint8Array(parsed.bin));
}

function encodeGlb(document: JsonObject, bin: Uint8Array): Uint8Array {
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonChunk = new Uint8Array((jsonBytes.byteLength + 3) & ~3);
  jsonChunk.fill(0x20);
  jsonChunk.set(jsonBytes);
  const binChunk = new Uint8Array((bin.byteLength + 3) & ~3);
  binChunk.set(bin);
  const totalLength = 12 + 8 + jsonChunk.byteLength + 8 + binChunk.byteLength;
  const glb = new Uint8Array(totalLength);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonChunk.byteLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.set(jsonChunk, 20);
  const binHeader = 20 + jsonChunk.byteLength;
  header.setUint32(binHeader, binChunk.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binChunk, binHeader + 8);
  return glb;
}
