import test from 'node:test';
import assert from 'node:assert/strict';
import {extractStaticGeometry} from '../src/terra/gi/scene-adapter.ts';
import {Node} from '../src/terra/scene/scene-graph.ts';
import type {TexturedSceneGLB} from '../src/terra/gltf/gltf-textured-scene.ts';

function fixture():TexturedSceneGLB {
 const normal=new Node('normal'),mirrored=new Node('mirrored',[-2,0,0,0, 0,1,0,0, 0,0,1,0, 3,0,0,1]);
 const primitive={meshIndex:0,primitiveIndex:0,mode:4,positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:null,
  indices:new Uint32Array([0,1,2]),attributes:{},materialIndex:0};
 const descriptor={sourceIndex:0,parameters:{alphaMode:'MASK',doubleSided:true},textures:{baseColor:{index:5}}};
 return {scene:{meshInstances:[{meshIndex:0,nodeIndex:1,node:normal},{meshIndex:0,nodeIndex:2,node:mirrored}]},
  primitives:[primitive],materialDescriptors:{materials:[descriptor],defaultMaterial:descriptor}} as unknown as TexturedSceneGLB;
}
test('extracts world-space instances with stable IDs, material provenance and mirrored winding',()=>{
 const scene=fixture(),result=extractStaticGeometry(scene);
 assert.equal(result.triangleCount,2);
 assert.deepEqual(Array.from(result.primitives[0]!.indices),[0,1,2]);
 assert.deepEqual(Array.from(result.primitives[1]!.indices),[0,2,1]);
 assert.deepEqual(Array.from(result.primitives[1]!.positions),[3,0,0,1,0,0,3,1,0]);
 assert.deepEqual(Array.from(result.primitives[1]!.triangleIds),[1]);
 assert.strictEqual(result.primitives[0]!.material,scene.materialDescriptors.materials[0]);
 assert.strictEqual(result.primitives[0]!.source,scene.primitives[0]);
});
test('enforces explicit triangle and packed-memory limits',()=>{
 assert.throws(()=>extractStaticGeometry(fixture(),{maxTriangles:1}),/triangle budget/);
 assert.throws(()=>extractStaticGeometry(fixture(),{maxPackedBytes:1}),/geometry budget/);
});
