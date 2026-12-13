import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateTerraGltfClearcoatDirect } from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR, gltfDielectricF0FromIor } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import {
  composeTerraViewerIorClearcoatShader,
  prepareTerraViewerIorClearcoatMaterial,
} from '../src/terra/viewer/materials/viewer-ior-clearcoat-pbr.ts';

const baseAbi = () => new Float32Array(40);
function materialDocument(ior: number, coat: number, roughness: number) {
  return {
    extensionsUsed: [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT],
    materials: [{
      extensions: {
        [KHR_MATERIALS_IOR]: { ior },
        [KHR_MATERIALS_CLEARCOAT]: {
          clearcoatFactor: coat,
          clearcoatRoughnessFactor: roughness,
        },
      },
    }],
  };
}
function close(actual: number, expected: number, tolerance = 1e-12): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${actual} ≈ ${expected}`);
}

test('combined material preserves glTF IOR=0 compatibility F0 without changing clearcoat defaults/factors', () => {
  const packed = prepareTerraViewerIorClearcoatMaterial(materialDocument(0, 0.65, 0.3), 0, baseAbi());
  assert.equal(packed.ior.ior, 0);
  assert.equal(packed.ior.dielectricF0, 1);
  assert.equal(packed.values[40], 1);
  assert.equal(packed.values[41], 1, 'IOR=0 compatibility flag is preserved in the ABI');
  assert.equal(packed.values[44], Math.fround(0.65));
  assert.equal(packed.values[45], Math.fround(0.3));
  assert.equal(gltfDielectricF0FromIor(1.5), Math.fround(0.04));
  assert.match(composeTerraViewerIorClearcoatShader(), /mix\(vec3<f32>\(dielectricF0\), albedo, metalness\)/);
});

test('clearcoat Fresnel stays independent of base IOR and attenuates base and emission exactly once', () => {
  const common = {
    emissiveRadiance: [0.05, 0.04, 0.03] as const,
    incidentRadiance: [4, 3, 2] as const,
    clearcoatFactor: 0.8,
    clearcoatRoughnessFactor: 0.35,
    clearcoatNormal: [0, 0, 1] as const,
    viewDirection: [0.6, 0, 0.8] as const,
    lightDirection: [0.2, 0.1, 1] as const,
  };
  const lowIorProxy = evaluateTerraGltfClearcoatDirect({
    ...common,
    baseLayerRadiance: [0.4, 0.3, 0.2],
  });
  const highIorProxy = evaluateTerraGltfClearcoatDirect({
    ...common,
    baseLayerRadiance: [0.9, 0.2, 0.1],
  });
  close(lowIorProxy.fresnel, highIorProxy.fresnel);
  close(lowIorProxy.layerWeight, highIorProxy.layerWeight);
  const baseWeight = 1 - lowIorProxy.layerWeight;
  close(highIorProxy.radiance[0] - lowIorProxy.radiance[0], (0.9 - 0.4) * baseWeight);
  close(highIorProxy.radiance[1] - lowIorProxy.radiance[1], (0.2 - 0.3) * baseWeight);
  close(highIorProxy.radiance[2] - lowIorProxy.radiance[2], (0.1 - 0.2) * baseWeight);

  const withEmission = evaluateTerraGltfClearcoatDirect({
    ...common,
    baseLayerRadiance: [0.4, 0.3, 0.2],
  });
  const withoutEmission = evaluateTerraGltfClearcoatDirect({
    ...common,
    baseLayerRadiance: [0.4, 0.3, 0.2],
    emissiveRadiance: [0, 0, 0],
  });
  for (let channel = 0; channel < 3; channel += 1) {
    close(
      withEmission.radiance[channel]! - withoutEmission.radiance[channel]!,
      common.emissiveRadiance[channel]! * baseWeight,
    );
  }
});
