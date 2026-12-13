import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import {
  assertTerraViewerClearcoatPbrAbi,
  assertTerraViewerClearcoatPbrContext,
  composeTerraViewerClearcoatPbrShader,
  prepareTerraViewerClearcoatPbrMaterial,
  TerraViewerClearcoatPbrError,
  TERRA_VIEWER_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID,
} from '../src/terra/viewer/materials/viewer-clearcoat-pbr.ts';

function buildGlb(material: Record<string, unknown>): Uint8Array {
  const json = {
    asset: { version: '2.0', generator: 'Terra clearcoat PBR integration test' },
    extensionsUsed: [KHR_MATERIALS_CLEARCOAT],
    buffers: [{ byteLength: 0 }],
    meshes: [{ primitives: [{ attributes: {}, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
    images: [{ uri: 'data:image/png;base64,iVBORw0KGgo=' }],
    textures: [{ source: 0 }],
    materials: [material],
  };
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = Math.ceil(encoded.byteLength / 4) * 4;
  const totalLength = 20 + jsonLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, totalLength);
  bytes.set(encoded, 20);
  return bytes;
}

const baseAbi = () => new Float32Array(40);

test('actual GLB material maps into the standalone 176-byte clearcoat ABI', () => {
  const parsed = parseGLB(buildGlb({
    alphaMode: 'OPAQUE',
    extensions: {
      [KHR_MATERIALS_CLEARCOAT]: {
        clearcoatFactor: 0.72,
        clearcoatRoughnessFactor: 0.31,
      },
    },
  }));
  const prepared = prepareTerraViewerClearcoatPbrMaterial(parsed.json, 0, baseAbi());
  assert.equal(prepared.abi, TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID);
  assert.equal(prepared.byteLength, TERRA_VIEWER_CLEARCOAT_ABI_BYTES);
  assert.equal(prepared.values.byteLength, 176);
  assert.equal(prepared.values[40], Math.fround(0.72));
  assert.equal(prepared.values[41], Math.fround(0.31));
  assert.deepEqual(Array.from(prepared.values.slice(42)), [0, 0]);
  assert.equal(prepared.clearcoat.textures.clearcoat, null);
});

test('defaults and factor-only data are preserved while unsupported combinations fail closed', () => {
  const noCoat = parseGLB(buildGlb({}));
  assert.equal(prepareTerraViewerClearcoatPbrMaterial(noCoat.json, 0, baseAbi()).values[40], 0);

  const unsupported = [
    { alphaMode: 'MASK', extensions: { [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.5 } } },
    { alphaMode: 'BLEND', extensions: { [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.5 } } },
    { extensions: { [KHR_MATERIALS_CLEARCOAT]: { clearcoatTexture: { index: 0 } } } },
    { extensions: { [KHR_MATERIALS_CLEARCOAT]: { clearcoatNormalTexture: { index: 0 } } } },
    { extensions: { [KHR_MATERIALS_CLEARCOAT]: {}, KHR_materials_unlit: {} } },
  ];
  for (const material of unsupported) {
    const parsed = parseGLB(buildGlb(material));
    assert.throws(
      () => prepareTerraViewerClearcoatPbrMaterial(parsed.json, 0, baseAbi()),
      TerraViewerClearcoatPbrError,
    );
  }
  assert.throws(
    () => prepareTerraViewerClearcoatPbrMaterial(noCoat.json, 0, new Float32Array(56)),
    /160-byte viewer material ABI/,
  );
});

test('clearcoat runtime gate excludes unsupported alpha, lighting, render and deformation paths', () => {
  const supported = {
    alphaMode: 'OPAQUE', baseMaterialAbi: 'viewer-pbr-160', renderPath: 'direct',
    lightingPath: 'single-punctual', punctualLightCount: 1, shadowPath: 'none',
    deformed: false, lodEnabled: false, uv1Material: false, hasUnlitMaterial: false,
  } as const;
  assert.doesNotThrow(() => assertTerraViewerClearcoatPbrContext(supported));
  const invalids = [
    { ...supported, alphaMode: 'MASK' },
    { ...supported, renderPath: 'cluster' },
    { ...supported, lightingPath: 'ibl' },
    { ...supported, shadowPath: 'csm' },
    { ...supported, deformed: true },
    { ...supported, baseMaterialAbi: 'viewer-normal-occlusion-224' },
    { ...supported, punctualLightCount: 2 },
    { ...supported, lodEnabled: true },
    { ...supported, uv1Material: true },
    { ...supported, hasUnlitMaterial: true },
  ] as const;
  for (const invalid of invalids) {
    assert.throws(() => assertTerraViewerClearcoatPbrContext(invalid), TerraViewerClearcoatPbrError);
  }
});

test('clearcoat shader is derived from production PBR and carries an isolated ABI marker', () => {
  const shader = composeTerraViewerClearcoatPbrShader();
  assert.match(shader, /clearcoatFactors: vec4<f32>/);
  assert.match(shader, /terraPbrDirectLighting\(/);
  assert.match(shader, /terraGltfClearcoatDirect\(/);
  assert.match(shader, /let coatedRadiance = terraGltfClearcoatDirect/);
  assert.doesNotMatch(shader, /if \(diffuseSh\.controls\.x > 0\.5\)/);
  assert.doesNotMatch(shader, /linearRadiance \+ emissiveLinear/);
  assert.throws(
    () => assertTerraViewerClearcoatPbrAbi('terra.viewer.pbr.baseline.v1', 160),
    /requires terra.viewer.pbr.clearcoat.direct.v1/,
  );
  assert.doesNotThrow(
    () => assertTerraViewerClearcoatPbrAbi(TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID, 176),
  );
});
