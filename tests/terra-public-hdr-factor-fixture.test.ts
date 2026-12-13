import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { hdrFactorFixture, type FactorFamily } from './terra-public-hdr-factor-fixture.ts';

test('all HDR factor fixtures are valid selected OPAQUE extension scenes', () => {
  const families: FactorFamily[] = ['ior-clearcoat', 'ior-specular', 'ior-specular-clearcoat'];
  for (const family of families) {
    const bytes = hdrFactorFixture(family, { ior: 2, specular: 1, clearcoat: 1 });
    const scene = parseStaticSceneGLB(bytes, undefined, {
      iorClearcoatHandling: family === 'ior-clearcoat' ? 'external' : 'reject',
      iorSpecularHandling: family === 'ior-specular' ? 'external' : 'reject',
      iorSpecularClearcoatHandling: family === 'ior-specular-clearcoat' ? 'external' : 'reject',
    });
    assert.equal(scene.scene.meshInstances.length, 1, family);
    assert.equal(scene.materials[0]!.alphaMode, 'OPAQUE', family);
  }
});
