import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareTerraViewerIorSpecularClearcoatMaterial } from '../src/terra/viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';
import { createTerraIorSpecularClearcoatGpuGlb } from './terra-viewer-ior-specular-clearcoat-gpu.browser.ts';
import { evaluateIorSpecularClearcoatReference, type IorSpecularClearcoatReferenceInput } from './terra-ior-specular-clearcoat-reference.ts';

const CASES: readonly IorSpecularClearcoatReferenceInput[] = [
  {
    baseColor: [0.7, 0.4, 0.2], metallic: 0.15, roughness: 0.45,
    ior: 1.8, specularFactor: 0.6, specularColorFactor: [0.8, 0.35, 0.95],
    clearcoatFactor: 0.72, clearcoatRoughnessFactor: 0.28,
    normal: [0, 0, 1], clearcoatNormal: [0, 0, 1], viewDirection: [0, 0, 2], lightPosition: [0.4, 0, 2],
    lightRadiance: [8, 6, 4], lightRange: 10,
  },
  {
    baseColor: [0.24, 0.62, 0.38], metallic: 0.55, roughness: 0.62,
    ior: 1.33, specularFactor: 0.15, specularColorFactor: [0.2, 0.8, 0.4],
    clearcoatFactor: 0.25, clearcoatRoughnessFactor: 0.65,
    normal: [0, 0, 1], clearcoatNormal: [0, 0, 1], viewDirection: [0, 0, 2], lightPosition: [0.4, 0, 2],
    lightRadiance: [8, 6, 4], lightRange: 10,
  },
  {
    baseColor: [0.82, 0.36, 0.12], metallic: 0, roughness: 0.25,
    ior: 2.42, specularFactor: 1, specularColorFactor: [1, 0.5, 0.25],
    clearcoatFactor: 0.95, clearcoatRoughnessFactor: 0.1,
    normal: [0, 0, 1], clearcoatNormal: [0, 0, 1], viewDirection: [0, 0, 2], lightPosition: [0.4, 0, 2],
    lightRadiance: [8, 6, 4], lightRange: 10,
  },
];

test('actual required-extension GLB decodes five 208-byte rows consumed by the composed fixture', () => {
  const glb = createTerraIorSpecularClearcoatGpuGlb();
  const parsedGlb = parseGLB(glb);
  assert.deepEqual(parsedGlb.json.extensionsRequired, [
    'KHR_materials_ior', 'KHR_materials_specular', 'KHR_materials_clearcoat',
  ]);
  const scene = parseStaticSceneGLB(glb, undefined, { iorSpecularClearcoatHandling: 'external' });
  assert.equal(scene.primitives.length, 5);
  assert.equal(scene.primitives[0]!.positions.length / 3, 96);
  const document = parsedGlb.json as Record<string, unknown>;
  const material = document.materials as unknown[];
  assert.equal(material.length, 5);
  for (let index = 0; index < material.length; index += 1) {
    const source = material[index] as Record<string, any>;
    const core = source.pbrMetallicRoughness;
    const row = new Float32Array(40);
    row.set(core.baseColorFactor, 0);
    row.set([0, 0, 0, 1], 4);
    row.set([core.metallicFactor, core.roughnessFactor, 0, 1], 8);
    row.set([0, 0.5, 1, 0], 12);
    for (const offset of [16, 24, 32]) row.set([1, 0, 0, 0, 0, 1, 0, 0], offset);
    const prepared = prepareTerraViewerIorSpecularClearcoatMaterial(document, index, row);
    assert.equal(prepared.values.byteLength, 208);
    const extension = source.extensions;
    const ior = extension.KHR_materials_ior.ior as number;
    const specular = extension.KHR_materials_specular;
    const f0 = Math.fround(((ior - 1) / (ior + 1)) ** 2);
    const expectedF0 = specular.specularColorFactor.map((channel: number) =>
      Math.fround(Math.min(Math.fround(f0 * Math.fround(channel)), 1) * Math.fround(specular.specularFactor)));
    for (let channel = 0; channel < 3; channel += 1) {
      assert.ok(Math.abs(prepared.values[40 + channel]! - expectedF0[channel]!) < 1e-9,
        'packed F0 channel ' + channel + ' should match the Float32 extension factors');
    }
    assert.equal(prepared.values[43], Math.fround(specular.specularFactor));
    assert.equal(prepared.values[48], Math.fround(extension.KHR_materials_clearcoat.clearcoatFactor));
    assert.equal(prepared.values[49], Math.fround(extension.KHR_materials_clearcoat.clearcoatRoughnessFactor));
  }
});

test('independent direct GGX reference covers dielectric, metallic mix, and clearcoat energy layering', () => {
  const output = CASES.map((input) => evaluateIorSpecularClearcoatReference(input));
  const expectedPixels = [
    [0.7693964360879124, 0.3564922806939272, 0.18455989273861514],
    [0.1926335416368966, 0.3642113463839611, 0.15027402313041624],
    [0.9324022051704123, 0.33405069233370466, 0.09856895192877951],
  ] as const;
  for (let index = 0; index < output.length; index += 1) {
    const pixel = output[index]!;
    assert.equal(pixel.length, 3);
    assert.ok(pixel.every((channel) => Number.isFinite(channel) && channel >= 0 && channel <= 65504));
    for (let channel = 0; channel < 3; channel += 1) {
      assert.ok(Math.abs(pixel[channel]! - expectedPixels[index]![channel]!) < 1e-12);
    }
  }
  assert.notDeepEqual(output[0], output[1]);
  assert.notDeepEqual(output[1], output[2]);

  const first = CASES[0]!;
  const noCoat = evaluateIorSpecularClearcoatReference({ ...first, clearcoatFactor: 0 });
  const withCoat = evaluateIorSpecularClearcoatReference(first);
  assert.ok(withCoat.some((channel, index) => Math.abs(channel - noCoat[index]!) > 1e-5));

  const grazingMetal = {
    ...first,
    metallic: 1,
    viewDirection: [0.984807753, 0, 0.173648178] as const,
    lightPosition: [-1.969615506, 0, 0.347296356] as const,
  };
  const specularOff = evaluateIorSpecularClearcoatReference({ ...grazingMetal, specularFactor: 0.1 });
  const specularOn = evaluateIorSpecularClearcoatReference({ ...grazingMetal, specularFactor: 1 });
  for (let channel = 0; channel < 3; channel += 1) {
    assert.ok(Math.abs(specularOff[channel]! - specularOn[channel]!) < 1e-12,
      'KHR_materials_specular must not attenuate the metallic Fresnel lobe, including at grazing incidence');
  }
  const halfVector = [0, 0, 1] as const;
  const voH = grazingMetal.viewDirection[0] * halfVector[0] +
    grazingMetal.viewDirection[1] * halfVector[1] + grazingMetal.viewDirection[2] * halfVector[2];
  const fresnelWeight = (1 - voH) ** 5;
  assert.ok(fresnelWeight > 0.3, 'grazing case must exercise a material F90 contribution');
  const oldIncorrectRed = grazingMetal.baseColor[0] +
    (0.1 - grazingMetal.baseColor[0]) * fresnelWeight;
  const correctRed = grazingMetal.baseColor[0] +
    (1 - grazingMetal.baseColor[0]) * fresnelWeight;
  assert.ok(Math.abs(oldIncorrectRed - correctRed) > 0.2,
    'the former mixed-F0/F90 equation must differ substantially in this probe');
});
