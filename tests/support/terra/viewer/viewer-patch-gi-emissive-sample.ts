import { parseGLB } from '../../../../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../../../../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './viewer-csm-off-camera-sample.ts';

/**
 * Build the bounded GLB GI demo scene with a constant linear emissive ground
 * source. The OPAQUE cube remains a separately movable blocker/receiver.
 */
export function createViewerPatchGiEmissiveSampleGlb(): Uint8Array {
  const parsed = parseGLB(createViewerCsmOffCameraCasterSampleGlb());
  if (!parsed.bin) throw new Error('generated GLB sample must contain a binary chunk');
  const document = structuredClone(parsed.json);
  const materials = document.materials;
  if (!Array.isArray(materials) || !materials[0] || typeof materials[0] !== 'object') {
    throw new Error('generated GLB sample is missing its ground material');
  }
  const ground = materials[0] as Record<string, unknown>;
  ground.emissiveFactor = [0.5, 0.25, 0.1];
  ground.extensions = {
    ...(ground.extensions && typeof ground.extensions === 'object' ? ground.extensions as Record<string, unknown> : {}),
    [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 4 },
  };
  const used = Array.isArray(document.extensionsUsed) ? [...document.extensionsUsed] : [];
  if (!used.includes(KHR_MATERIALS_EMISSIVE_STRENGTH)) used.push(KHR_MATERIALS_EMISSIVE_STRENGTH);
  document.extensionsUsed = used;

  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const binLength = (parsed.bin.byteLength + 3) & ~3;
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
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  glb.set(parsed.bin, binOffset + 8);
  return glb;
}
