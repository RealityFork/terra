import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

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
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

/** Generated two-material GLB; optional variant strips the IOR/specular extension for A/B pixels. */
export function buildStaticRendererMixedIorSpecularGlb(options: { readonly withoutExtension?: boolean } = {}): Uint8Array {
  const parsed = parseGLB(buildStaticRendererGlb());
  if (!parsed.bin) throw new Error('static renderer base fixture must contain a GLB BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  document.extensionsUsed = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR];
  document.extensionsRequired = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR];

  const materials = document.materials as Array<Record<string, unknown>>;
  const baseline = structuredClone(materials[0]!);
  const baselinePbr = baseline.pbrMetallicRoughness as Record<string, unknown>;
  baselinePbr.baseColorFactor = [0.1, 0.75, 0.15, 1];
  const extensionMaterial = {
    ...structuredClone(materials[0]!),
    name: 'IOR plus specular material',
    pbrMetallicRoughness: { ...structuredClone(materials[0]!.pbrMetallicRoughness as Record<string, unknown>), baseColorFactor: [0.8, 0.15, 0.1, 1] },
    ...(options.withoutExtension ? {} : { extensions: {
      [KHR_MATERIALS_IOR]: { ior: 1.33 },
      [KHR_MATERIALS_SPECULAR]: { specularFactor: 0.55, specularColorFactor: [1.8, 0.7, 4] },
    } }),
  };
  document.materials = [baseline, extensionMaterial];

  const meshes = document.meshes as Array<Record<string, unknown>>;
  const sourceMesh = meshes[0]!;
  const sourcePrimitive = (sourceMesh.primitives as Array<Record<string, unknown>>)[0]!;
  document.meshes = [
    { ...structuredClone(sourceMesh), primitives: [{ ...structuredClone(sourcePrimitive), material: 0 }] },
    { ...structuredClone(sourceMesh), primitives: [{ ...structuredClone(sourcePrimitive), material: 1 }] },
  ];
  document.nodes = [
    { mesh: 0, translation: [-0.6, 0, 0], scale: [0.45, 0.45, 0.45] },
    { mesh: 1, translation: [0.6, 0, 0], scale: [0.45, 0.45, 0.45] },
  ];
  document.scenes = [{ nodes: [0, 1] }];
  document.scene = 0;
  if (options.withoutExtension) {
    delete document.extensionsUsed;
    delete document.extensionsRequired;
  }
  return packGlb(document, parsed.bin);
}
