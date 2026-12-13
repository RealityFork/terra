import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfIorSpecularMaterialDescriptors } from '../src/terra/gltf/materials/gltf-ior-specular-pbr.ts';
import {
  composeTerraViewerIorSpecularShader,
  prepareTerraViewerIorSpecularMaterial,
  TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_BYTES,
} from '../src/terra/viewer/materials/viewer-ior-specular-pbr.ts';
import { buildStaticRendererMixedIorSpecularGlb } from './terra-static-scene-ior-specular-fixture.ts';

test('production direct shader uses separate dielectric F0/F90 and leaves metallic Fresnel independent', () => {
  const shader = composeTerraViewerIorSpecularShader();
  assert.match(shader, /iorSpecular: vec4<f32>/);
  assert.match(shader, /material\.iorSpecular\.rgb/);
  assert.match(shader, /material\.iorSpecular\.w/);
  assert.match(shader, /terraGltfIorSpecularFresnel\(dielectricF0, dielectricF90, fresnelWeight\)/);
  assert.match(shader, /terraGltfIorSpecularMetalFresnel\(albedo, fresnelWeight\)/);
  assert.match(shader, /mix\(dielectricFresnel, metallicFresnel, metalness\)/);
  assert.match(shader, /max\(1\.0 - dielectricFresnelMax, 0\.0\) \* \(1\.0 - metalness\)/);
  assert.doesNotMatch(shader, /if \(diffuseSh\.controls\.x > 0\.5\)/);
});

test('packs a 176-byte variant from source GLB factors without changing the 160-byte prefix', () => {
  const document = parseGLB(buildStaticRendererMixedIorSpecularGlb()).json;
  const descriptors = resolveGltfIorSpecularMaterialDescriptors(document);
  const base = new Float32Array(40);
  base[0] = 0.25;
  base[8] = 0.4;
  const packed = prepareTerraViewerIorSpecularMaterial(base, descriptors.materials[1]!);
  assert.equal(packed.byteLength, TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_BYTES);
  assert.deepEqual(Array.from(packed.slice(0, 40)), Array.from(base));
  assert.deepEqual(Array.from(packed.slice(40, 43)), Array.from(descriptors.materials[1]!.dielectricF0));
  assert.equal(packed[43], descriptors.materials[1]!.dielectricF90);
});
