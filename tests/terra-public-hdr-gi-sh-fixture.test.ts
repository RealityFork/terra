import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';
import { hdrGiMarker, invertHdrByte } from './terra-public-hdr-gi-sh-fixture.ts';

test('marker preserves HDR emissive and explicitly toggles unsupported MASK', () => {
  for(const mask of [false,true]) {
    const scene=parseStaticSceneGLB(hdrGiMarker(mask),undefined,{emissiveStrengthHandling:'external'});
    assert.equal(scene.materials[0]!.alphaMode,mask?'MASK':'OPAQUE');
    assert.deepEqual(Array.from(prepareTerraStaticRendererEmissiveMaterial(scene.materials[0]!).evaluate()),[1,2,4]);
  }
});

test('inverse HDR interval encloses quantization around unsaturated values', () => {
  const forward=(x:number)=>{const y=x/(1+x);return 255*(y<=.0031308?12.92*y:1.055*y**(1/2.4)-.055);};
  for(const x of [0,.01,.05,.1,.2,.5,1,2]) {
    const byte=Math.round(forward(x)), result=invertHdrByte(byte);
    assert.ok(Math.abs(result.value-x)<=result.error,'HDR '+x+' lies outside inverse byte interval');
  }
  assert.throws(()=>invertHdrByte(231),/saturation/);
});
