import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { quantizedTangentGpuFixture } from './terra-public-quantized-tangent-fixture.ts';

test('quantized tangent GPU controls decode to the same source geometry and tangent frame', () => {
  const options = { meshQuantizationHandling:'decode', textureHandling:'external', textureTransformHandling:'external' } as const;
  const scenes = (['byte','short','float'] as const).map(kind => parseStaticSceneGLB(quantizedTangentGpuFixture(kind),undefined,options));
  const reference = scenes[2]!.primitives[0]!.attributes.TANGENT!;
  for (const scene of scenes) {
    const tangent=scene.primitives[0]!.attributes.TANGENT!;
    assert.equal(tangent.values.length,reference.values.length);
    for(let i=0;i<tangent.values.length;i++) assert.ok(Math.abs(tangent.values[i]!-reference.values[i]!) < 1/32767);
  }
  const flat=parseStaticSceneGLB(quantizedTangentGpuFixture('byte',true),undefined,options);
  assert.equal(flat.primitives.length, scenes[0]!.primitives.length);
});
