import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import {
  prepareTerraStaticGlbRendererIorClearcoatMaterialRows,
  prepareTerraStaticGlbRendererIorSpecularMaterialRows,
} from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

function align4(size: number): number { return Math.ceil(size / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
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

function buildIorGlb(options: { readonly specular?: boolean; readonly clearcoat?: boolean } = {}): Uint8Array {
  const parsed = parseGLB(buildStaticRendererGlb());
  if (!parsed.bin) throw new Error('base static GLB must have BIN');
  const document = structuredClone(parsed.json) as Record<string, any>;
  const material = document.materials[0] as Record<string, any>;
  material.extensions = { [KHR_MATERIALS_IOR]: { ior: 1.33 } };
  const used = [KHR_MATERIALS_IOR];
  if (options.specular) {
    material.extensions[KHR_MATERIALS_SPECULAR] = { specularFactor: 0.6, specularColorFactor: [0.8, 0.7, 0.5] };
    used.push(KHR_MATERIALS_SPECULAR);
  }
  if (options.clearcoat) {
    material.extensions[KHR_MATERIALS_CLEARCOAT] = { clearcoatFactor: 0.4, clearcoatRoughnessFactor: 0.2 };
    used.push(KHR_MATERIALS_CLEARCOAT);
  }
  document.extensionsUsed = used;
  document.extensionsRequired = [...used];
  return packGlb(document, parsed.bin);
}

function prepareRows(glb: Uint8Array, options: { readonly clearcoat: boolean; readonly specular: boolean }) {
  const document = parseGLB(glb).json as Record<string, unknown>;
  const parsed = parseStaticSceneGLB(glb, undefined, {
    iorClearcoatHandling: options.clearcoat ? 'external' : 'reject',
    iorSpecularHandling: options.specular ? 'external' : 'reject',
  });
  return {
    clearcoat: prepareTerraStaticGlbRendererIorClearcoatMaterialRows(
      parsed,
      document,
      options.clearcoat,
      options.specular,
    ),
    specular: prepareTerraStaticGlbRendererIorSpecularMaterialRows(
      parsed,
      document,
      options.specular,
      options.clearcoat && !options.specular,
    ),
  };
}

test('actual IOR-only GLB deterministically routes by enabled capability without duplicate rows', () => {
  const glb = buildIorGlb();

  const clearcoatOnly = prepareRows(glb, { clearcoat: true, specular: false });
  assert.equal(clearcoatOnly.clearcoat.get(0)?.byteLength, 192);
  assert.equal(clearcoatOnly.specular.size, 0);

  const specularOnly = prepareRows(glb, { clearcoat: false, specular: true });
  assert.equal(specularOnly.clearcoat.size, 0);
  assert.equal(specularOnly.specular.get(0)?.byteLength, 176);

  const both = prepareRows(glb, { clearcoat: true, specular: true });
  assert.equal(both.clearcoat.size, 0);
  assert.equal(both.specular.get(0)?.byteLength, 176);
});

test('explicit same-material specular plus clearcoat remains rejected', () => {
  const glb = buildIorGlb({ specular: true, clearcoat: true });
  assert.throws(() => parseStaticSceneGLB(glb, undefined, {
    iorClearcoatHandling: 'external',
    iorSpecularHandling: 'external',
  }), /combines KHR_materials_specular with clearcoat/);
});
