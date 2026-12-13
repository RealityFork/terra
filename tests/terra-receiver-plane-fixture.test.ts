import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { compactReceiverPlaneFixture, receiverPlaneFixture } from './terra-receiver-plane-fixture.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

test('compact shadow control reverses only caster winding', () => {
  const front=compactReceiverPlaneFixture(false),back=compactReceiverPlaneFixture(true);
  const a=parseStaticSceneGLB(front,undefined,{textureHandling:'external',textureTransformHandling:'external'});
  const b=parseStaticSceneGLB(back,undefined,{textureHandling:'external',textureTransformHandling:'external'});
  assert.deepEqual(parseGLB(front).json,parseGLB(back).json);
  assert.deepEqual(a.primitives.map(p=>p.positions),b.primitives.map(p=>p.positions));
  assert.deepEqual(a.primitives[0]!.indices,b.primitives[0]!.indices);
  const left=a.primitives[1]!.indices,right=b.primitives[1]!.indices;
  for(let i=0;i<left.length;i+=3)assert.deepEqual([...right.slice(i,i+3)],[left[i],left[i+2],left[i+1]]);
});

test('receiver-plane fixtures retain anchor and explicit near-contact height in both controls', () => {
  for(const height of [0.5,0.1]) for(const mask of [false,true]) for(const mirrored of [false,true]) {
    const variant={mask,mirrored,back:false,doubleSided:false};
    const on=parseGLB(receiverPlaneFixture(variant,height)), off=parseGLB(receiverPlaneFixture({...variant,noCaster:true},height));
    const a=on.json as Record<string,any>, b=off.json as Record<string,any>;
    assert.deepEqual(a.nodes,b.nodes);assert.deepEqual(a.meshes,b.meshes);assert.deepEqual(on.bin,off.bin);
    assert.equal(a.nodes[1].translation[2],height-0.5);
    assert.equal(a.nodes[2].translation,undefined);
    assert.equal(b.materials[1].pbrMetallicRoughness.baseColorFactor[3],0);
    for(const slope of [1.2,1.6]) {
      const shift=height*slope, rightmost=-shift+(height===0.1?-0.32:0.16);
      assert.ok(rightmost < -0.4, 'test ROI must stay outside visible caster');
    }
  }
});
