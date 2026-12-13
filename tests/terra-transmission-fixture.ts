import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME } from '../src/terra/gltf/materials/gltf-transmission-materials.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

type GlassState = 'thin' | 'volume' | 'blocked';

/** Opaque emissive background and mirrored transmissive foreground share indexed geometry. */
export function buildTransmissionGlb(state: GlassState): Uint8Array {
  const { json, bin } = parseGLB(buildStaticRendererGlb({
    texture: true,
    textureColor: state === 'blocked' ? [0, 128, 0, 255] : [255, 128, 0, 255],
    minFilter: 9987,
  }));
  const materials = [
    { pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 1 }, emissiveFactor: [1, 0.25, 0.1] },
    {
      pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.06 },
      extensions: {
        [KHR_MATERIALS_IOR]: { ior: 1.5 },
        [KHR_MATERIALS_TRANSMISSION]: { transmissionFactor: 1, transmissionTexture: { index: 0 } },
        [KHR_MATERIALS_VOLUME]: {
          thicknessFactor: state === 'thin' ? 0 : 1,
          thicknessTexture: { index: 0 },
          attenuationDistance: 0.5,
          attenuationColor: [0.25, 0.5, 1],
        },
      },
    },
  ];
  const declaration = [KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME, KHR_MATERIALS_IOR];
  const geometry = (json.meshes as Array<{ primitives: Record<string, unknown>[] }>)[0]!.primitives[0]!;
  const document = {
    ...json,
    extensionsUsed: declaration,
    extensionsRequired: declaration,
    materials,
    nodes: [{ mesh: 0 }, { mesh: 1, translation: [0, 0, 0.3], scale: [-1, 1, 1] }],
    meshes: [{ primitives: [geometry] }, { primitives: [{ ...geometry, material: 1 }] }],
  };
  const bytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonSize = Math.ceil(bytes.length / 4) * 4;
  const binary = bin!;
  const result = new Uint8Array(28 + jsonSize + binary.length);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, result.length, true);
  view.setUint32(12, jsonSize, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonSize);
  result.set(bytes, 20);
  view.setUint32(20 + jsonSize, binary.length, true);
  view.setUint32(24 + jsonSize, 0x004e4942, true);
  result.set(binary, 28 + jsonSize);
  return result;
}
