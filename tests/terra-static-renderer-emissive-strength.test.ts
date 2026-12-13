import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { createTerraPatchGiPbrRasterShader } from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  assertTerraStaticRendererEmissiveGiShader,
  prepareTerraStaticRendererEmissiveMaterial,
  TerraStaticRendererEmissiveError,
  TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH,
} from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';

function align4(n: number): number { return Math.ceil(n / 4) * 4; }
function buildGlb(strength?: number, required = false): Uint8Array {
  const positions = new Float32Array([-1,-1,0, 1,-1,0, 0,1,0]);
  const bin = new Uint8Array(positions.buffer.slice(0));
  const material: Record<string, unknown> = {
    pbrMetallicRoughness: { baseColorFactor: [0.7,0.6,0.5,1], metallicFactor: 0, roughnessFactor: 0.5 },
    emissiveFactor: [0.2,0.5,1], alphaMode: 'OPAQUE',
  };
  const document: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'Terra static emissive strength fixture' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bin.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1,-1,0], max: [1,1,0] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }], scene: 0,
    materials: [material],
  };
  if (strength !== undefined) {
    document.extensionsUsed = [KHR_MATERIALS_EMISSIVE_STRENGTH];
    if (required) document.extensionsRequired = [KHR_MATERIALS_EMISSIVE_STRENGTH];
    material.extensions = { [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: strength } };
  }
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength=align4(json.byteLength), binLength=align4(bin.byteLength), total=12+8+jsonLength+8+binLength;
  const out=new Uint8Array(total), view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,total,true);
  view.setUint32(12,jsonLength,true);view.setUint32(16,0x4e4f534a,true);
  out.fill(0x20,20,20+jsonLength);out.set(json,20);
  const offset=20+jsonLength;view.setUint32(offset,binLength,true);view.setUint32(offset+4,0x004e4942,true);out.set(bin,offset+8);
  return out;
}

test('actual GLB required emissiveStrength opt-in flows to bounded public-renderer uniform', () => {
  const parsedGLB = parseGLB(buildGlb(8, true));
  assert.equal(parsedGLB.json.extensionsRequired instanceof Array, true);
  const parsed = parseStaticSceneGLB(buildGlb(8, true), undefined, { emissiveStrengthHandling: 'external' });
  const prepared = prepareTerraStaticRendererEmissiveMaterial(parsed.materials[0]!);
  assert.equal(prepared.strength, 8);
  assert.deepEqual([...prepared.uniform], [Math.fround(0.2),0.5,1,8]);
  assert.deepEqual([...prepared.evaluate()], [Math.fround(1.6),4,8]);
  const withTextureSample = prepared.evaluate([0.25,0.5,0.75]);
  assert.deepEqual([...withTextureSample], [Math.fround(0.4),2,6]);
});

test('default strength remains one and the default parser path rejects the extension', () => {
  const baseline = parseStaticSceneGLB(buildGlb());
  const prepared = prepareTerraStaticRendererEmissiveMaterial(baseline.materials[0]!);
  assert.equal(prepared.strength, 1);
  assert.deepEqual([...prepared.evaluate()], [Math.fround(0.2),0.5,1]);
  assert.throws(() => parseStaticSceneGLB(buildGlb(4)), /KHR_materials_emissive_strength/);
  const external = parseStaticSceneGLB(buildGlb(), undefined, { emissiveStrengthHandling: 'external' });
  assert.equal(prepareTerraStaticRendererEmissiveMaterial(external.materials[0]!).strength, 1);
});

test('strict cap and supported material conditions reject before shader upload', () => {
  const scene = parseStaticSceneGLB(buildGlb(TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH + 1), undefined, {
    emissiveStrengthHandling: 'external',
  });
  assert.throws(() => prepareTerraStaticRendererEmissiveMaterial(scene.materials[0]!), /HDR cap/);
  const baseline = parseStaticSceneGLB(buildGlb());
  const masked = { ...baseline.materials[0]!, alphaMode: 'MASK' as const };
  assert.doesNotThrow(() => prepareTerraStaticRendererEmissiveMaterial(masked));
  const blended = { ...baseline.materials[0]!, alphaMode: 'BLEND' as const };
  assert.doesNotThrow(() => prepareTerraStaticRendererEmissiveMaterial(blended));
  const emissiveTexture = {
    ...baseline.materials[0]!,
    textureInfos: { baseColor: null, metallicRoughness: null, normal: null, occlusion: null, emissive: { index: 0 } },
  };
  assert.throws(() => prepareTerraStaticRendererEmissiveMaterial(emissiveTexture), /emissive textures are unsupported/);
  const badFactor = { ...baseline.materials[0]!, emissiveFactor: new Float32Array([0, Number.NaN, 1]) };
  assert.throws(() => prepareTerraStaticRendererEmissiveMaterial(badFactor), /must be finite and in \[0, 1\]/);
});

test('ordinary PBR retains separate direct and emissive terms; opt-in GI adds no ambient substitute', () => {
  const ordinary = terraViewerShader;
  const gi = createTerraPatchGiPbrRasterShader();
  assert.match(ordinary, /let emissiveLinear = terraGltfEmissiveRadiance/);
  assert.match(ordinary, /let linearColor = clamp\(linearRadiance \+ emissiveLinear/);
  assertTerraStaticRendererEmissiveGiShader(gi);
  assert.match(gi, /linearRadiance \+= terraPatchGiSurface\[input.patchIndex\]\.rgb/);
  assert.doesNotMatch(gi, /linearRadiance \+= emissiveLinear/);
  assert.throws(() => assertTerraStaticRendererEmissiveGiShader(ordinary), TerraStaticRendererEmissiveError);
  assert.throws(
    () => assertTerraStaticRendererEmissiveGiShader(gi.replace('linearRadiance + emissiveLinear', 'linearRadiance')),
    /must add indirect radiance separately/,
  );
});
