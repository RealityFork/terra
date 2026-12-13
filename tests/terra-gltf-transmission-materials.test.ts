import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  KHR_MATERIALS_TRANSMISSION as TRANSMISSION, KHR_MATERIALS_VOLUME as VOLUME,
  GltfTransmissionMaterialError, resolveGltfTransmissionMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-transmission-materials.ts';
import { prepareStaticRendererTransmissionMaterials } from '../src/terra/renderer/static/static-renderer-transmission.ts';
import { buildTransmissionGlb } from './terra-transmission-fixture.ts';

test('transmission descriptors preserve defaults and omit opaque materials', () => {
  const [opaque, glass] = resolveGltfTransmissionMaterialDescriptors({
    materials: [{}, { extensions: { [TRANSMISSION]: {}, [VOLUME]: {} } }],
    extensionsUsed: [TRANSMISSION, VOLUME],
  });
  assert.equal(opaque, null);
  assert.ok(glass);
  assert.equal(glass.transmissionFactor, 0);
  assert.equal(glass.transmissionTexture, null);
  assert.equal(glass.thicknessTexture, null);
  assert.equal(glass.thicknessFactor, 0);
  assert.equal(glass.attenuationDistance, Infinity);
  assert.deepEqual(glass.attenuationColor, [1, 1, 1]);
  assert.equal(glass.ior.ior, 1.5);
});

test('transmission descriptors reject invalid optical inputs and incompatible combinations', () => {
  for (const extensions of [
    { [TRANSMISSION]: { transmissionFactor: null } },
    { [TRANSMISSION]: { transmissionFactor: 1.01 } },
    { [TRANSMISSION]: { transmissionTexture: { index: 0 } } },
    { [VOLUME]: { thicknessFactor: 1 } },
    { [TRANSMISSION]: {}, [VOLUME]: { attenuationDistance: 0 } },
    { [TRANSMISSION]: {}, [VOLUME]: { attenuationColor: [1, -0.1, 0.5] } },
    { [TRANSMISSION]: {}, KHR_materials_unlit: {} },
  ]) {
    assert.throws(() => resolveGltfTransmissionMaterialDescriptors({
      materials: [{ extensions }], extensionsUsed: [TRANSMISSION, VOLUME],
    }), GltfTransmissionMaterialError);
  }
  assert.throws(() => resolveGltfTransmissionMaterialDescriptors({
    materials: [{ extensions: { [TRANSMISSION]: {} } }],
  }), /extensionsUsed/);
});

test('static GLB material paths require explicit transmission handling and retain linear maps', () => {
  const bytes = buildTransmissionGlb('volume');
  assert.throws(() => parseStaticSceneGLB(bytes), /Unsupported required/);
  const options = { transmissionHandling: 'external' } as const;
  const scene = parseStaticSceneGLB(bytes, undefined, options);
  const material = scene.materials[1]!.transmission;
  assert.deepEqual(resolveGltfMaterialDescriptors(parseGLB(bytes).json, 1, options).materials[1]!.transmission, material);
  assert.ok(material);
  assert.equal(material.ior.sourceIndex, 1);
  assert.deepEqual(material.transmissionTexture, { index: 0, texCoord: 0, colorSpace: 'linear' });
  assert.deepEqual(material.thicknessTexture, material.transmissionTexture);
  const packed = prepareStaticRendererTransmissionMaterials(scene).get(1)!;
  assert.equal(packed.values.byteLength, 96);
  assert.deepEqual([...packed.values.slice(0, 8)], [1, 1, 1.5, 0.5, 0.25, 0.5, 1, 0]);
  assert.equal(packed.refractive, true);
  assert.equal(packed.volume, true);
});
