import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { doubleSidedLodFixture } from './terra-public-double-sided-lod-fixture.ts';

test('normal control changes only the normal-map scale in resolved materials',()=>{
  const read=(disableNormal:boolean)=>{
    const json=parseGLB(doubleSidedLodFixture({disableNormal})).json;
    return resolveGltfMaterialDescriptors(json,2,{textureTransformHandling:'external'}).materials;
  };
  const normal=read(false),flat=read(true);
  for(let i=0;i<2;i++){
    assert.equal(normal[i]!.textures.normal!.scale,.8);
    assert.equal(flat[i]!.textures.normal!.scale,0);
    assert.equal(normal[i]!.textures.normal!.index,flat[i]!.textures.normal!.index);
    assert.deepEqual(normal[i]!.textures.normal!.textureTransform,flat[i]!.textures.normal!.textureTransform);
  }
});

test('double-sided LOD scene retains separate front, back, mirrored and single-sided instances',()=>{
  const scene=parseStaticSceneGLB(doubleSidedLodFixture(),undefined,{textureHandling:'external',textureTransformHandling:'external'});
  assert.equal(scene.scene.meshInstances.length,4);
  assert.equal(scene.primitives.length,2);
  assert.equal(scene.materials[0]!.doubleSided,true);
  assert.equal(scene.materials[1]!.doubleSided,false);
  const matrices=scene.scene.meshInstances.map(i=>i.node.worldMatrix);
  const det=(m:ArrayLike<number>)=>m[0]!*(m[5]!*m[10]!-m[6]!*m[9]!)-m[4]!*(m[1]!*m[10]!-m[2]!*m[9]!)+m[8]!*(m[1]!*m[6]!-m[2]!*m[5]!);
  assert.ok(det(matrices[0]!)>0&&det(matrices[1]!)>0&&det(matrices[2]!)<0&&det(matrices[3]!)>0);
  assert.ok(matrices[0]![10]!>0&&matrices[1]![10]!<0&&matrices[2]![10]!<0&&matrices[3]![10]!<0);
});
