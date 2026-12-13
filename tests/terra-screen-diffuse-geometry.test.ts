import test from 'node:test';
import assert from 'node:assert/strict';
import {validateScreenDiffuseFlatNormals,validateScreenDiffuseUniformModel} from '../src/terra/gi/screen/screen-diffuse-geometry.ts';
import type {StaticPrimitive} from '../src/terra/gltf/gltf-static-mesh.ts';
test('hybrid admission requires indexed nondegenerate geometric normals',()=>{
 const p={positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])} as StaticPrimitive;
 assert.doesNotThrow(()=>validateScreenDiffuseFlatNormals([p]));
 const smooth={...p,normals:new Float32Array([0,0,1,0,1,0,0,0,1])};
 assert.throws(()=>validateScreenDiffuseFlatNormals([smooth]),/normals/);
 assert.throws(()=>validateScreenDiffuseFlatNormals([{...p,indices:new Uint32Array([0,1,8])}]),/index/);
 assert.throws(()=>validateScreenDiffuseFlatNormals([{...p,indices:new Uint32Array([0,0,0])}]),/degenerate/);
 const mirrored=new Float32Array([-2,0,0,0,0,2,0,0,0,0,2,0,0,0,0,1]);
 assert.doesNotThrow(()=>validateScreenDiffuseUniformModel(mirrored));
 const nonuniform=mirrored.slice();nonuniform[0]=-1;
 assert.throws(()=>validateScreenDiffuseUniformModel(nonuniform),/uniform/);
 const shear=mirrored.slice();shear[4]=.5;
 assert.throws(()=>validateScreenDiffuseUniformModel(shear),/uniform/);
});
