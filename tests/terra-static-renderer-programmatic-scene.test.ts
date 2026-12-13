import test from 'node:test';
import assert from 'node:assert/strict';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { snapshotTerraProgrammaticScene, snapshotTerraProgrammaticSceneUpdate, prepareTerraProgrammaticSceneUpdate, estimateTerraProgrammaticUpdateWorkspaceBytes, createProgrammaticStagedGiScene, estimateProgrammaticStagedGiWorkspaceBytes, type TerraProgrammaticSceneInput } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { prepareTerraPatchGiPbrRasterScene } from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';

const translate = (x:number,y:number,z:number) => new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
function fixture(): TerraProgrammaticSceneInput {
 const root=new Node('root',translate(2,0,0)),left=new Node('left',translate(0,3,0)),right=new Node('right',translate(0,0,4));
 root.add(left).add(right);
 return { roots:[root], meshes:[{positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
  materials:[{pbrMetallicRoughness:{baseColorFactor:[.2,.4,.6,1]}}, {doubleSided:true}],
  meshBindings:[{node:left,meshIndex:0,materialIndex:0},{node:right,meshIndex:0,materialIndex:0},{node:root,meshIndex:0,materialIndex:1}],
  lights:[{node:left,kind:'point',color:[1,.5,0],intensity:4}] };
}
test('snapshot detaches geometry, hierarchy, materials and light while deduplicating mesh/material pairs',()=>{
 const input=fixture(), result=snapshotTerraProgrammaticScene(input);
 assert.equal(result.parsed.primitives.length,2);assert.equal(result.parsed.scene.meshInstances.length,3);
 assert.equal(result.parsed.scene.meshInstances[0]!.meshIndex,result.parsed.scene.meshInstances[1]!.meshIndex);
 assert.notEqual(result.parsed.scene.meshInstances[0]!.meshIndex,result.parsed.scene.meshInstances[2]!.meshIndex);
 assert.deepEqual(Array.from(result.parsed.scene.meshInstances[0]!.node.worldMatrix.slice(12,15)),[2,3,0]);
 assert.equal(result.lights[0]!.kind,'point');
 if(result.lights[0]!.kind==='point')assert.deepEqual(result.lights[0]!.light.position,[2,3,0]);
 input.roots[0]!.setLocalMatrix(translate(90,0,0));input.meshes[0]!.positions[0]=99;input.meshes[0]!.indices[0]=2;
 assert.deepEqual(Array.from(result.parsed.scene.meshInstances[0]!.node.worldMatrix.slice(12,15)),[2,3,0]);
 assert.equal(result.parsed.primitives[0]!.positions[0],0);assert.equal(result.parsed.primitives[0]!.indices[0],0);
 assert.ok(result.snapshotBytes>0 && result.gpuBytes>0);
 assert.doesNotThrow(()=>snapshotTerraProgrammaticScene(fixture(),{maxSnapshotBytes:result.snapshotBytes,maxGpuBytes:result.gpuBytes}));
 assert.throws(()=>snapshotTerraProgrammaticScene(fixture(),{maxSnapshotBytes:result.snapshotBytes-1}),/budget/);
 assert.throws(()=>snapshotTerraProgrammaticScene(fixture(),{maxGpuBytes:result.gpuBytes-1}),/budget/);
});
test('directional light and mirrored child use the snapshotted hierarchy',()=>{
 const root=new Node('parent',translate(3,2,1));
 const child=new Node('mirror',new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]));
 root.add(child);const base=fixture();
 const input={...base,roots:[root],meshBindings:[{node:child,meshIndex:0,materialIndex:0}],
   lights:[{node:child,kind:'directional' as const,color:[1,.5,.25] as const,intensity:2}]};
 const result=snapshotTerraProgrammaticScene(input);
 const world=result.parsed.scene.meshInstances[0]!.node.worldMatrix;
 assert.equal(world[0],-1);assert.deepEqual(Array.from(world.slice(12,15)),[3,2,1]);
 const light=result.lights[0]!;assert.equal(light.kind,'directional');
 if(light.kind==='directional'){assert.deepEqual(light.light.directionToLight.map(value => value + 0),[0,0,1]);assert.deepEqual(light.light.irradiance,[2,1,.5]);}
 root.setLocalMatrix(translate(0,0,0));
 assert.deepEqual(Array.from(result.parsed.scene.meshInstances[0]!.node.worldMatrix.slice(12,15)),[3,2,1]);
});

test('programmatic spot snapshots world direction and atomically validates cone updates',()=>{
 const input=fixture(), root=input.roots[0]!, child=root.children[0]!;
 const scene=snapshotTerraProgrammaticScene({...input,lights:[{node:child,kind:'spot',color:[1,.5,.25],intensity:3,range:5}]});
 const first=scene.lights[0]!; assert.equal(first.kind,'spot');
 if(first.kind!=='spot')return;
 assert.deepEqual(first.light.position,[2,3,0]);
 assert.deepEqual(first.light.emissionDirection.map(v=>v+0),[0,0,-1]);
 assert.equal(first.light.innerConeAngle,0); assert.equal(first.light.outerConeAngle,Math.fround(Math.PI/4));
 const rotation=new Float32Array([0,0,-1,0,0,1,0,0,1,0,0,0,4,0,0,1]);
 const update=snapshotTerraProgrammaticSceneUpdate({sceneGeneration:2,nodes:[{nodeIndex:0,localMatrix:rotation}],
   lights:[{lightIndex:0,innerConeAngle:.2,outerConeAngle:.6,range:null,intensity:4}]});
 rotation[12]=999;
 const changed=prepareTerraProgrammaticSceneUpdate(scene.updateState,update);
 const spot=changed.lights[0]!; assert.equal(spot.kind,'spot');
 if(spot.kind==='spot') {
  assert.deepEqual(spot.light.position,[4,3,0]);assert.deepEqual(spot.light.emissionDirection.map(v=>v+0),[-1,0,0]);
  assert.equal(spot.light.innerConeAngle,Math.fround(.2));assert.equal(spot.light.outerConeAngle,Math.fround(.6));assert.equal(spot.light.range,undefined);
 }
 assert.equal(scene.updateState.lightBindings[0]!.range,5);
 assert.throws(()=>prepareTerraProgrammaticSceneUpdate(changed.updateState,
   snapshotTerraProgrammaticSceneUpdate({sceneGeneration:2,lights:[{lightIndex:0,outerConeAngle:.1}]})),/angle/i);
 assert.equal(changed.updateState.lightBindings[0]!.outerConeAngle,.6);
 assert.throws(()=>snapshotTerraProgrammaticScene({...input,lights:[{node:child,kind:'spot',color:[1,1,1],intensity:1,innerConeAngle:.5,outerConeAngle:.5}]}),/angle/i);
 assert.throws(()=>snapshotTerraProgrammaticScene({...input,lights:[{node:child,kind:'point',color:[1,1,1],intensity:1,innerConeAngle:.1}]}),/spot/);
 const shear=new Float32Array([1,0,0,0,.5,1,0,0,0,0,1,0,0,0,0,1]);
 assert.throws(()=>prepareTerraProgrammaticSceneUpdate(scene.updateState,
   snapshotTerraProgrammaticSceneUpdate({sceneGeneration:2,nodes:[{nodeIndex:0,localMatrix:shear}]})),/shear/i);
});

test('transactional updates snapshot input and update descendants and lights without mutating the active hierarchy',()=>{
 const input=fixture(), original=snapshotTerraProgrammaticScene(input), matrix=translate(8,0,0), color:[number,number,number]=[.5,1,0];
 const pending=snapshotTerraProgrammaticSceneUpdate({sceneGeneration:7,nodes:[{nodeIndex:0,localMatrix:matrix}],lights:[{lightIndex:0,color,intensity:2,range:5}]});
 matrix[12]=100;color[0]=1;
 const candidate=prepareTerraProgrammaticSceneUpdate(original.updateState,pending);
 assert.equal(pending.sceneGeneration,7);
 assert.equal(candidate.workspaceBytes,estimateTerraProgrammaticUpdateWorkspaceBytes(original.updateState));
 assert.deepEqual(Array.from(candidate.updateState.localMatrices[0]!.slice(12,15)),[8,0,0]);
 assert.deepEqual(Array.from(original.parsed.scene.nodes[1]!.worldMatrix.slice(12,15)),[2,3,0]);
 assert.equal(original.updateState.localMatrices[0]![12],2);
 const light=candidate.lights[0]!;assert.equal(light.kind,'point');
 if(light.kind==='point'){assert.deepEqual(light.light.position,[8,3,0]);assert.deepEqual(light.light.intensity,[1,2,0]);assert.equal(light.light.range,5);}
 const next=prepareTerraProgrammaticSceneUpdate(candidate.updateState,snapshotTerraProgrammaticSceneUpdate({sceneGeneration:7,lights:[{lightIndex:0,range:null}]}));
 assert.equal(next.updateState.lightBindings[0]!.range,undefined);
 assert.equal(candidate.updateState.lightBindings[0]!.range,5);
});
test('transactional update validates IDs, duplicate entries, matrices, directional shear and light bounds with rollback',()=>{
 const input=fixture(), root=input.roots[0]!, child=root.children[0]!;
 const scene=snapshotTerraProgrammaticScene({...input,lights:[{node:child,kind:'directional',color:[1,1,1],intensity:1}]});
 const before=scene.updateState.localMatrices[0]!.slice();
 assert.throws(()=>snapshotTerraProgrammaticSceneUpdate({sceneGeneration:0,nodes:[{nodeIndex:0,localMatrix:translate(0,0,0)},{nodeIndex:0,localMatrix:translate(0,0,0)}]}),/duplicate/);
 assert.throws(()=>snapshotTerraProgrammaticSceneUpdate({sceneGeneration:0,nodes:[{nodeIndex:0,localMatrix:new Float32Array(16)}]}),/affine|invertible/);
 assert.throws(()=>snapshotTerraProgrammaticSceneUpdate({sceneGeneration:0,lights:[{lightIndex:0,color:[1,NaN,1]}]}),/color/);
 assert.throws(()=>prepareTerraProgrammaticSceneUpdate(scene.updateState,snapshotTerraProgrammaticSceneUpdate({sceneGeneration:0,nodes:[{nodeIndex:9,localMatrix:translate(0,0,0)}]})),/outside/);
 assert.throws(()=>prepareTerraProgrammaticSceneUpdate(scene.updateState,snapshotTerraProgrammaticSceneUpdate({sceneGeneration:0,lights:[{lightIndex:0,range:1}]})),/directional/);
 const shear=new Float32Array([1,0,0,0,.5,1,0,0,0,0,1,0,0,0,0,1]);
 assert.throws(()=>prepareTerraProgrammaticSceneUpdate(scene.updateState,snapshotTerraProgrammaticSceneUpdate({sceneGeneration:0,nodes:[{nodeIndex:0,localMatrix:shear}]})),/shear/i);
 assert.deepEqual(scene.updateState.localMatrices[0],before);
 assert.deepEqual(Array.from(scene.parsed.scene.nodes[1]!.worldMatrix.slice(12,15)),[2,3,0]);
});

test('staged GI view isolates hierarchy and preserves instance mapping, streams and changed patch positions',()=>{
 const input=fixture();
 const snapshot=snapshotTerraProgrammaticScene({...input,materials:[input.materials[0]!,{}]});
 const update=snapshotTerraProgrammaticSceneUpdate({sceneGeneration:1,nodes:[{nodeIndex:0,localMatrix:translate(5,0,0)}]});
 const prepared=prepareTerraProgrammaticSceneUpdate(snapshot.updateState,update);
 const reserve=estimateProgrammaticStagedGiWorkspaceBytes(snapshot.parsed,prepared.updateState,3);
 assert.equal(reserve,3*256+3*64+3*(1024+3*72));
 const staged=createProgrammaticStagedGiScene(snapshot.parsed,prepared.updateState);
 assert.equal(staged.primitives,snapshot.parsed.primitives);assert.equal(staged.materials,snapshot.parsed.materials);
 assert.notEqual(staged.scene.nodes[0],snapshot.parsed.scene.nodes[0]);
 assert.notEqual(staged.scene.meshInstances[0],snapshot.parsed.scene.meshInstances[0]);
 assert.deepEqual(staged.scene.meshInstances.map(i=>[i.nodeIndex,i.meshIndex]),snapshot.parsed.scene.meshInstances.map(i=>[i.nodeIndex,i.meshIndex]));
 assert.deepEqual(Array.from(staged.scene.meshInstances[0]!.node.worldMatrix.slice(12,15)),[5,3,0]);
 assert.deepEqual(Array.from(snapshot.parsed.scene.meshInstances[0]!.node.worldMatrix.slice(12,15)),[2,3,0]);
 const before=prepareViewerPatchGiScene(snapshot.parsed),after=prepareViewerPatchGiScene(staged);
 const oldRaster=prepareTerraPatchGiPbrRasterScene(snapshot.parsed,before.patches.length),newRaster=prepareTerraPatchGiPbrRasterScene(staged,after.patches.length);
 assert.equal(after.patches.length,3);
 assert.ok(Math.abs(after.patches[0]!.center[0]-before.patches[0]!.center[0]-3)<1e-6);
 for(let i=0;i<oldRaster.draws.length;i++){
  const a=oldRaster.draws[i]!,b=newRaster.draws[i]!;
  assert.deepEqual([b.meshInstanceIndex,b.meshIndex,b.primitiveIndex,b.firstPatchIndex,b.patchCount],[a.meshInstanceIndex,a.meshIndex,a.primitiveIndex,a.firstPatchIndex,a.patchCount]);
  assert.deepEqual(b.patchIndices,a.patchIndices);assert.deepEqual(b.vertices,a.vertices);assert.deepEqual(b.indices,a.indices);
 }
 staged.scene.nodes[0]!.setLocalMatrix(translate(50,0,0));
 assert.equal(snapshot.parsed.scene.nodes[0]!.localMatrix[12],2);
});
test('GI world orientation follows parent and child reflections without changing blockers or patch IDs',()=>{
 const root=new Node('parent'),child=new Node('child');root.add(child);
 const input=fixture();
 const scene=snapshotTerraProgrammaticScene({...input,roots:[root],meshBindings:[{node:child,meshIndex:0,materialIndex:0}],lights:[]});
 const light={directLight:{kind:'directional' as const,light:{directionToLight:[0,0,1] as const,irradiance:[2,2,2] as const}}};
 const flip=new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),id=translate(0,0,0);
 const extract=(parent:Float32Array,local:Float32Array)=>{
  const update=snapshotTerraProgrammaticSceneUpdate({sceneGeneration:1,nodes:[{nodeIndex:0,localMatrix:parent},{nodeIndex:1,localMatrix:local}]});
  const candidate=prepareTerraProgrammaticSceneUpdate(scene.updateState,update);
  const staged=createProgrammaticStagedGiScene(scene.parsed,candidate.updateState);
  const gi=prepareViewerPatchGiScene(staged,light),raster=prepareTerraPatchGiPbrRasterScene(staged,gi.patches.length);
  return {staged,gi,raster};
 };
 const baseline=extract(id,id),singleParent=extract(flip,id),singleChild=extract(id,flip),double=extract(flip,flip);
 assert.equal(baseline.gi.patches.length,1);
 for(const result of [singleParent,singleChild,double]){
  assert.deepEqual(result.gi.patches[0]!.normal.map(v=>v+0),[0,0,1]);
  assert.deepEqual(result.gi.patches[0]!.radiance,baseline.gi.patches[0]!.radiance);
  assert.deepEqual(result.raster.draws[0]!.patchIndices,baseline.raster.draws[0]!.patchIndices);
  assert.deepEqual(result.raster.draws[0]!.indices,baseline.raster.draws[0]!.indices);
  assert.deepEqual(result.raster.draws[0]!.vertices,baseline.raster.draws[0]!.vertices);
 }
 assert.equal(singleParent.staged.scene.meshInstances[0]!.node.worldMatrix[0],-1);
 assert.equal(singleChild.staged.scene.meshInstances[0]!.node.worldMatrix[0],-1);
 assert.equal(double.staged.scene.meshInstances[0]!.node.worldMatrix[0],1);
 for(const key of ['a','b','c'] as const){
  const original=baseline.gi.blockerTriangles[0]![key];
  assert.deepEqual(singleParent.gi.blockerTriangles[0]![key].map(v=>v+0),[-original[0]!,original[1]!,original[2]!].map(v=>v+0));
  assert.deepEqual(double.gi.blockerTriangles[0]![key].map(v=>v+0),original.map(v=>v+0));
 }
 assert.equal(scene.parsed.scene.nodes[0]!.localMatrix[0],1,'staging never mutates active pose');
});

test('staged GI rejects bad topology, identity and count before producing a view',()=>{
 const snapshot=snapshotTerraProgrammaticScene(fixture()), state=snapshot.updateState;
 assert.throws(()=>estimateProgrammaticStagedGiWorkspaceBytes(snapshot.parsed,state,129),/count limit/);
 assert.throws(()=>estimateProgrammaticStagedGiWorkspaceBytes(snapshot.parsed,state,0),/count limit/);
 assert.throws(()=>createProgrammaticStagedGiScene(snapshot.parsed,{...state,parentIndices:[-1,-1,0]}),/hierarchy mismatch/);
 const wrong={...snapshot.parsed,scene:{...snapshot.parsed.scene,meshInstances:snapshot.parsed.scene.meshInstances.map((v,i)=>i===0?{...v,node:snapshot.parsed.scene.nodes[0]!}:v)}};
 assert.throws(()=>createProgrammaticStagedGiScene(wrong,state),/identity mismatch/);
});

test('invalid graph, geometry, materials and lights fail before creating a snapshot',()=>{
 const base=fixture(), child=base.roots[0]!.children[0]!;
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,roots:[base.roots[0]!,base.roots[0]!]}),/unique/);
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,roots:[child]}),/parent/);
 assert.throws(()=>snapshotTerraProgrammaticScene(base,{maxDepth:1}),/depth/);
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,meshBindings:[{node:new Node(),meshIndex:0,materialIndex:0}]}),/outside/);
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,meshes:[{...base.meshes[0]!,indices:new Uint32Array([0,1,3])}]}),/index/);
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,materials:[{alphaMode:'BLEND'},{}]}),/OPAQUE/);
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,materials:[{extensions:{x:1}} as never,{}]}),/unsupported/);
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,lights:[{node:child,kind:'point',color:[1,1,1],intensity:NaN}]}),/light/);
 if (typeof SharedArrayBuffer !== 'undefined') {
  const shared = new Float32Array(new SharedArrayBuffer(base.meshes[0]!.positions.byteLength));
  assert.throws(()=>snapshotTerraProgrammaticScene({...base,meshes:[{...base.meshes[0]!,positions:shared}]}),/non-shared/);
 }
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,lights:new Array(1)}),/dense/);
 const bad=new Node('bad',new Float32Array([0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]));
 assert.throws(()=>snapshotTerraProgrammaticScene({...base,roots:[bad],meshBindings:[],lights:[]}),/invertible/);
});
