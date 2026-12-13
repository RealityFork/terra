import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { emissiveTransformFixture } from './terra-public-emissive-transform-fixture.ts';

test('emissive UV transform fixture has equivalent baked control and independent negative control', () => {
  const transformedBytes = emissiveTransformFixture('transformed');
  const referenceBytes = emissiveTransformFixture('reference');
  const negativeBytes = emissiveTransformFixture('untransformed');
  const transformed = parseGLB(transformedBytes);
  const reference = parseGLB(referenceBytes);
  const negative = parseGLB(negativeBytes);
  const material = (transformed.json as any).materials[0];
  assert.deepEqual(material.emissiveTexture.extensions.KHR_texture_transform.offset, [0.5, 0]);
  assert.equal((reference.json as any).materials[0].emissiveTexture.extensions, undefined);
  assert.equal((negative.json as any).materials[0].emissiveTexture.extensions, undefined);
  const options = { textureHandling: 'external' as const, textureTransformHandling: 'external' as const };
  const actual = parseStaticGLB(transformedBytes, options).primitives[0]!;
  const control = parseStaticGLB(referenceBytes, options).primitives[0]!;
  const wrong = parseStaticGLB(negativeBytes, options).primitives[0]!;
  const uv = actual.attributes.TEXCOORD_0!.values;
  const ref = control.attributes.TEXCOORD_0!.values;
  assert.deepEqual([...wrong.attributes.TEXCOORD_0!.values], [...uv]);
  for (let i = 0; i < uv.length; i += 2) {
    assert.equal(ref[i], uv[i]! + 0.5);
    assert.equal(ref[i + 1], uv[i + 1]);
  }
  assert.deepEqual([...actual.positions], [...control.positions]);
  assert.deepEqual([...actual.positions], [...wrong.positions]);
  const image = (transformed.json as any).images[1];
  assert.equal(image.mimeType, 'image/png');
  assert.deepEqual(new Uint8Array(transformed.bin!), new Uint8Array(negative.bin!));
});
