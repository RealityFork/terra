import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  prepareTerraPunctualPointShadowFrame,
  resolveTerraPunctualPointShadowFrame,
} from '../src/terra/gltf/lighting/gltf-punctual-point-shadow.ts';
import {
  prepareTerraPunctualSpotShadowFrame,
  resolveTerraPunctualSpotShadowFrame,
} from '../src/terra/gltf/lighting/gltf-punctual-spot-shadow.ts';
import {
  composeTerraGltfPunctualPbrSelectedShadowShader,
  evaluateTerraGltfPunctualPbrSelectedShadowDirectSum,
  selectTerraPunctualShadow,
  TerraPunctualShadowResourceBudget,
  terraPunctualShadowSelectorBindingEntries,
  validateTerraPunctualShadowMapBudget,
  TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_MAPS,
  TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_BYTES,
  TERRA_PUNCTUAL_SHADOW_MAX_REPLACEMENT_PEAK_BYTES,
} from '../src/terra/gltf/lighting/gltf-punctual-shadow-selector.ts';

const glb=buildTerraPunctualLightDemoGlb(),document=parseGLB(glb).json;
const scene=importGltfScene(document,undefined,{externalExtensions:[KHR_LIGHTS_PUNCTUAL]});
const worldMatrices:Array<ArrayLike<number>|undefined>=Array.from(
  {length:(document.nodes as unknown[]).length},(_,i)=>scene.getNode(i)?.worldMatrix,
);
const lights=adaptGltfPunctualLights(document,worldMatrices);
const key={sceneGeneration:12,frameVersion:45};
const pointInput={document,worldMatrices,...key,lightIndex:1,nodeIndex:3};
const spotInput={document,worldMatrices,...key,lightIndex:2,nodeIndex:4};
const pointFrame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(pointInput),pointInput);
const spotFrame=resolveTerraPunctualSpotShadowFrame(prepareTerraPunctualSpotShadowFrame(spotInput),spotInput);
const point=[0.25,0.1,0.2] as const,normal=[0,1,0] as const,view=[0,1,0] as const;
const material={baseColor:[0.68,0.72,0.78] as const,metallic:0,roughness:0.82};

test('selected source routes one point or spot shadow and leaves every other contribution direct',()=>{
  const pointSelection=selectTerraPunctualShadow({
    lights,selectedLightIndex:1,selectedNodeIndex:3,...key,pointFrame,spotFrame,
  });
  assert.equal(pointSelection.kind,'point');
  assert.equal(pointSelection.lightIndex,1);
  const calls:Array<[string,number]>=[];
  const shadowedPoint=evaluateTerraGltfPunctualPbrSelectedShadowDirectSum(
    lights,point,normal,view,material,pointSelection,(kind,index)=>{calls.push([kind,index]);return 0;},
  );
  assert.deepEqual(calls,[['point',1]]);
  const withoutPoint=evaluateGltfPunctualPbrDirectSum(lights.filter((_,i)=>i!==1),point,normal,view,material);
  for(let c=0;c<3;c++)assert.ok(Math.abs(shadowedPoint[c]!-withoutPoint[c]!)<2e-5);

  calls.length=0;
  const spotSelection=selectTerraPunctualShadow({
    lights,selectedLightIndex:2,selectedNodeIndex:4,...key,pointFrame,spotFrame,
  });
  assert.equal(spotSelection.kind,'spot');
  const shadowedSpot=evaluateTerraGltfPunctualPbrSelectedShadowDirectSum(
    lights,point,normal,view,material,spotSelection,(kind,index)=>{calls.push([kind,index]);return 0;},
  );
  assert.deepEqual(calls,[['spot',2]]);
  const withoutSpot=evaluateGltfPunctualPbrDirectSum(lights.filter((_,i)=>i!==2),point,normal,view,material);
  for(let c=0;c<3;c++)assert.ok(Math.abs(shadowedSpot[c]!-withoutSpot[c]!)<2e-5);
});

test('stale, wrong-kind and unsupported selected sources fail open without applying any shadow',()=>{
  const stale=selectTerraPunctualShadow({
    lights,selectedLightIndex:1,selectedNodeIndex:3,sceneGeneration:key.sceneGeneration+1,frameVersion:key.frameVersion,pointFrame,spotFrame,
  });
  assert.equal(stale.kind,'none');
  assert.match(stale.reason??'',/stale|mismatched/);
  const directional=selectTerraPunctualShadow({
    lights,selectedLightIndex:0,...key,pointFrame,spotFrame,
  });
  assert.equal(directional.kind,'none');
  const calls:number[]=[];
  const result=evaluateTerraGltfPunctualPbrSelectedShadowDirectSum(
    lights,point,normal,view,material,stale,(_kind,index)=>{calls.push(index);return 0;},
  );
  assert.deepEqual(calls,[]);
  assert.deepEqual(result,evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material));
  const forged={...selectTerraPunctualShadow({lights,selectedLightIndex:1,selectedNodeIndex:3,...key,pointFrame,spotFrame}),frameVersion:key.frameVersion+1};
  const forgedCalls:number[]=[];
  assert.deepEqual(
    evaluateTerraGltfPunctualPbrSelectedShadowDirectSum(lights,point,normal,view,material,forged,(_kind,index)=>{forgedCalls.push(index);return 0;}),
    evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material),
  );
  assert.deepEqual(forgedCalls,[]);
  const wrongNode=selectTerraPunctualShadow({lights,selectedLightIndex:2,selectedNodeIndex:3,...key,pointFrame,spotFrame});
  assert.equal(wrongNode.kind,'none');
  const forgedSpot={...selectTerraPunctualShadow({lights,selectedLightIndex:2,selectedNodeIndex:4,...key,pointFrame,spotFrame}),nodeIndex:3};
  const forgedSpotCalls:number[]=[];
  assert.deepEqual(
    evaluateTerraGltfPunctualPbrSelectedShadowDirectSum(lights,point,normal,view,material,forgedSpot,(_kind,index)=>{forgedSpotCalls.push(index);return 0;}),
    evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material),
  );
  assert.deepEqual(forgedSpotCalls,[]);
  assert.equal(selectTerraPunctualShadow({lights,...key}).kind,'none');
});

test('selected shader variants use disjoint map bindings and common PBR selection layout',()=>{
  const pointVariant=composeTerraGltfPunctualPbrSelectedShadowShader('point');
  const spotVariant=composeTerraGltfPunctualPbrSelectedShadowShader('spot');
  assert.equal(pointVariant.receiverGroup[0]!.binding,1);
  assert.equal(pointVariant.receiverGroup[0]!.texture?.viewDimension,'2d-array');
  assert.equal(spotVariant.receiverGroup[0]!.binding,0);
  assert.equal(spotVariant.receiverGroup[0]!.texture?.viewDimension,'2d');
  assert.match(pointVariant.shader,/@group\(3\) @binding\(1\) var terraPointShadowDepth/);
  assert.doesNotMatch(pointVariant.shader,/@group\(3\) @binding\(0\) var terraPointShadowDepth/);
  assert.match(spotVariant.shader,/@group\(3\) @binding\(0\) var terraSpotShadowDepth/);
  const common=terraPunctualShadowSelectorBindingEntries();
  assert.deepEqual(common.receiverGroup.map(entry=>entry.binding),[0,1]);
  assert.deepEqual(common.sceneGroup.map(entry=>entry.binding).sort(),[5,6]);
  assert.equal(TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_MAPS,1);
});

test('one active map and one replacement stay within explicit byte bounds',()=>{
  const maxPoint=24*1024*1024,maxSpot=16*1024*1024;
  assert.equal(TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_BYTES,maxPoint);
  assert.equal(TERRA_PUNCTUAL_SHADOW_MAX_REPLACEMENT_PEAK_BYTES,48*1024*1024);
  assert.deepEqual(validateTerraPunctualShadowMapBudget(undefined,0,'point',maxPoint),{
    residentMaps:1,peakBytes:maxPoint,
  });
  assert.deepEqual(validateTerraPunctualShadowMapBudget('point',maxPoint,'spot',maxSpot),{
    residentMaps:2,peakBytes:maxPoint+maxSpot,
  });
  assert.throws(()=>validateTerraPunctualShadowMapBudget('point',maxPoint,'point',maxPoint+1),/byte size/);
  assert.throws(()=>validateTerraPunctualShadowMapBudget('spot',maxSpot+1,undefined,0),/byte size/);
  assert.throws(()=>validateTerraPunctualShadowMapBudget(undefined,1,undefined,0),/byte size/);
});

test('resource budget allows one active map plus one bounded candidate and commits or rolls back atomically',()=>{
  const budget=new TerraPunctualShadowResourceBudget();
  const first=budget.reserveReplacement('point',24*1024*1024);
  assert.equal(budget.active,undefined);
  assert.equal(budget.residentMapCount,1);
  assert.equal(first.commit(),undefined);
  assert.deepEqual(budget.active,{kind:'point',byteLength:24*1024*1024});
  const candidate=budget.reserveReplacement('spot',16*1024*1024);
  assert.equal(budget.residentMapCount,2,'only active+candidate coexist during replacement');
  assert.equal(budget.residentBytes,40*1024*1024);
  assert.throws(()=>budget.reserveReplacement('point',1024),/already reserved/);
  candidate.cancel();
  assert.equal(budget.residentMapCount,1);
  assert.deepEqual(budget.active,{kind:'point',byteLength:24*1024*1024});
  const replacement=budget.reserveReplacement('spot',16*1024*1024);
  assert.deepEqual(replacement.commit(),{kind:'point',byteLength:24*1024*1024});
  assert.equal(budget.residentMapCount,1);
  assert.equal(budget.residentBytes,16*1024*1024);
  assert.deepEqual(budget.active,{kind:'spot',byteLength:16*1024*1024});
});
