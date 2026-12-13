import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { buildStaticRendererGlb, type StaticRendererGlbOptions } from './terra-static-glb-renderer-fixture.ts';

export interface StaticRendererIorClearcoatGlbOptions extends StaticRendererGlbOptions {
  readonly ior?: number;
  readonly clearcoatFactor?: number;
  readonly clearcoatRoughnessFactor?: number;
  readonly emissiveStrength?: number;
  readonly doubleSided?: boolean;
  readonly extraExtension?: string;
}

function pad4(value: number): number { return (value + 3) & ~3; }

/** Build a real self-contained GLB with factor-only IOR/clearcoat on the renderer fixture material. */
export function buildStaticRendererIorClearcoatGlb(
  options: StaticRendererIorClearcoatGlbOptions = {},
): Uint8Array {
  const parsed = parseGLB(buildStaticRendererGlb(options));
  if (!parsed.bin) throw new Error('static renderer fixture has no BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  const material = materials[0]!;
  material.doubleSided = options.doubleSided ?? false;
  const extensions: Record<string, unknown> = {
    [KHR_MATERIALS_IOR]: options.ior === undefined ? {} : { ior: options.ior },
    [KHR_MATERIALS_CLEARCOAT]: {
      clearcoatFactor: options.clearcoatFactor ?? 0.7,
      clearcoatRoughnessFactor: options.clearcoatRoughnessFactor ?? 0.25,
    },
  };
  const used = new Set(document.extensionsUsed as string[] | undefined);
  const required = new Set(document.extensionsRequired as string[] | undefined);
  for (const name of [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]) {
    used.add(name);
    required.add(name);
  }
  if (options.emissiveStrength !== undefined) {
    extensions[KHR_MATERIALS_EMISSIVE_STRENGTH] = { emissiveStrength: options.emissiveStrength };
    used.add(KHR_MATERIALS_EMISSIVE_STRENGTH);
    required.add(KHR_MATERIALS_EMISSIVE_STRENGTH);
  }
  if (options.extraExtension) {
    extensions[options.extraExtension] = {};
    used.add(options.extraExtension);
    required.add(options.extraExtension);
  }
  material.extensions = extensions;
  document.extensionsUsed = [...used];
  document.extensionsRequired = [...required];

  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = pad4(json.byteLength), binLength = pad4(parsed.bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(total), view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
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
