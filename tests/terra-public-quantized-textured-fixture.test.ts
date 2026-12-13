import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { publicQuantizedTexturedFixture } from './terra-public-quantized-textured-fixture.ts';

test('FLOAT control matches decoded positions, normals and node; transform control changes only texture info', () => {
  const options = { textureHandling: 'external' as const, textureTransformHandling: 'external' as const };
  const quant = parseStaticSceneGLB(publicQuantizedTexturedFixture('quantized'), undefined,
    { ...options, meshQuantizationHandling: 'decode' });
  const float = parseStaticSceneGLB(publicQuantizedTexturedFixture('float'), undefined, options);
  assert.deepEqual(quant.primitives[0]!.positions, float.primitives[0]!.positions);
  assert.deepEqual(quant.primitives[0]!.normals, float.primitives[0]!.normals);
  assert.deepEqual([...quant.scene.meshInstances[0]!.node.worldMatrix], [...float.scene.meshInstances[0]!.node.worldMatrix]);
  const original = parseGLB(publicQuantizedTexturedFixture('quantized')).json as any;
  const control = parseGLB(publicQuantizedTexturedFixture('quantized-no-transform')).json as any;
  assert.ok(original.materials[0].pbrMetallicRoughness.baseColorTexture.extensions.KHR_texture_transform);
  assert.equal(control.materials[0].pbrMetallicRoughness.baseColorTexture.extensions, undefined);
  assert.deepEqual(original.nodes, control.nodes);
  assert.deepEqual(original.meshes, control.meshes);
});
