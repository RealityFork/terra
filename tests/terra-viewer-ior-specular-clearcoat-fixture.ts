import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { createGltfIorSpecularFixtureGlb } from './terra-gltf-ior-specular-fixture.ts';

export interface IorSpecularClearcoatFixtureOptions {
  readonly ior?: number;
  readonly specularFactor?: number;
  readonly specularColorFactor?: readonly [number, number, number];
  readonly clearcoatFactor?: number;
  readonly clearcoatRoughnessFactor?: number;
  readonly alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly doubleSided?: boolean;
  readonly texture?: boolean;
  readonly otherMaterialExtension?: boolean;
  readonly unknownRequiredExtension?: boolean;
  readonly omitClearcoatUsed?: boolean;
  readonly separateMaterials?: boolean;
}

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
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

export function createGltfIorSpecularClearcoatFixtureGlb(
  options: IorSpecularClearcoatFixtureOptions = {},
): Uint8Array {
  const base = parseGLB(createGltfIorSpecularFixtureGlb());
  if (!base.bin) throw new Error('Combined material fixture requires the base GLB BIN chunk');
  const document = structuredClone(base.json) as Record<string, unknown>;
  const used = [
    KHR_MATERIALS_IOR,
    KHR_MATERIALS_SPECULAR,
    ...(options.omitClearcoatUsed ? [] : [KHR_MATERIALS_CLEARCOAT]),
  ];
  if (options.unknownRequiredExtension) used.push('KHR_materials_transmission');
  document.extensionsUsed = used;
  document.extensionsRequired = options.unknownRequiredExtension
    ? [...used]
    : [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, ...(options.omitClearcoatUsed ? [] : [KHR_MATERIALS_CLEARCOAT])];

  const materials = document.materials as Array<Record<string, unknown>>;
  const source = materials[0]!;
  const sourceExtensions = source.extensions as Record<string, unknown>;
  const clearcoatDescriptor = {
    clearcoatFactor: options.clearcoatFactor ?? 0.72,
    clearcoatRoughnessFactor: options.clearcoatRoughnessFactor ?? 0.28,
  };
  if (options.separateMaterials) {
    const mesh = (document.meshes as Array<Record<string, unknown>>)[0]!;
    const primitives = mesh.primitives as Array<Record<string, unknown>>;
    const primitive = primitives[0]!;
    mesh.primitives = [{ ...primitive, material: 0 }, { ...primitive, material: 1 }];
    const coatMaterial = structuredClone(source);
    coatMaterial.name = 'IOR plus clearcoat material';
    coatMaterial.extensions = {
      [KHR_MATERIALS_IOR]: { ior: options.ior ?? 1.8 },
      [KHR_MATERIALS_CLEARCOAT]: clearcoatDescriptor,
    };
    materials[1] = coatMaterial;
  } else {
    sourceExtensions[KHR_MATERIALS_CLEARCOAT] = clearcoatDescriptor;
  }
  const specular = sourceExtensions[KHR_MATERIALS_SPECULAR] as Record<string, unknown>;
  const ior = sourceExtensions[KHR_MATERIALS_IOR] as Record<string, unknown>;
  ior.ior = options.ior ?? 1.8;
  specular.specularFactor = options.specularFactor ?? 0.6;
  specular.specularColorFactor = options.specularColorFactor ?? [1.5, 0.35, 2.25];
  if (options.alphaMode) source.alphaMode = options.alphaMode;
  if (options.doubleSided) source.doubleSided = true;
  if (options.texture) {
    source.pbrMetallicRoughness = { baseColorTexture: { index: 0 } };
    document.textures = [{ source: 0 }];
  }
  if (options.otherMaterialExtension) {
    sourceExtensions.KHR_materials_transmission = { transmissionFactor: 0.2 };
  }
  return packGlb(document, base.bin);
}
