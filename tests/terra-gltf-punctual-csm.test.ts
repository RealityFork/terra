import assert from 'node:assert/strict';
import test from 'node:test';
import {
  composeTerraGltfPunctualPbrCsmShader,
  evaluateTerraGltfPunctualPbrCsmDirectSum,
  evaluateTerraPunctualCsmVisibilityBlend,
  prepareTerraPunctualCsmSelectionUniform,
  prepareTerraPunctualCsmShadowUniform,
  resolveTerraPunctualCsmSelection,
  terraPunctualCsmAdditionalBindingEntries,
  TERRA_PUNCTUAL_CSM_DISABLED_LIGHT_INDEX,
  TERRA_PUNCTUAL_CSM_SHADOW_UNIFORMS_BYTES,
} from '../src/terra/gltf/lighting/gltf-punctual-csm.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import type { PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

const lights: PunctualLighting[] = [
  { type:'directional', emissionDirection:[0,0,-1], color:[1,0.8,0.7], intensity:2 },
  { type:'point', position:[0,0,2], color:[0.4,0.7,1], intensity:5, range:6 },
  { type:'spot', position:[1,0,2], emissionDirection:[0,0,-1], color:[1,0.4,0.2], intensity:3,
    innerConeAngle:0.1, outerConeAngle:0.5, range:8 },
  { type:'directional', emissionDirection:[0,-1,0], color:[0.2,1,0.3], intensity:1 },
];
const point:[number,number,number]=[0,0,0];
const normal:[number,number,number]=[0,0,1];
const view:[number,number,number]=[0,0,3];
const material={baseColor:[0.7,0.5,0.3] as const,metallic:0.15,roughness:0.6};
const key={sceneGeneration:9,frameVersion:44};
const source={...key,lightIndex:0,emissionDirection:[0,0,-1] as const};

test('CSM selector binds only an exactly matching directional source in the same scene and frame',()=>{
  const selected=resolveTerraPunctualCsmSelection({lights, ...key, cascadeSource:source});
  assert.equal(selected.enabled,true);
  assert.equal(selected.lightIndex,0);

  assert.equal(resolveTerraPunctualCsmSelection({
    lights,...key,cascadeSource:{...source,sceneGeneration:8},
  }).enabled,false);
  assert.equal(resolveTerraPunctualCsmSelection({
    lights,...key,cascadeSource:{...source,frameVersion:43},
  }).enabled,false);
  assert.equal(resolveTerraPunctualCsmSelection({
    lights,...key,cascadeSource:{...source,emissionDirection:[0,1,0]},
  }).enabled,false);
  assert.equal(resolveTerraPunctualCsmSelection({
    lights,...key,cascadeSource:{...source,lightIndex:1},
  }).enabled,false);
  assert.equal(resolveTerraPunctualCsmSelection({lights,...key}).enabled,false);
});

test('CPU oracle attenuates exactly one chosen directional; point, spot and other directionals remain direct',()=>{
  const unshadowed=evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material);
  let callbacks=0;
  const shadowed=evaluateTerraGltfPunctualPbrCsmDirectSum(
    lights,point,normal,view,material,
    resolveTerraPunctualCsmSelection({lights,...key,cascadeSource:source}),
    (index,position)=>{
      callbacks++;
      assert.equal(index,0);
      assert.deepEqual(position,point);
      return 0;
    },
  );
  assert.equal(callbacks,1);
  const onlyTargetRemoved=evaluateGltfPunctualPbrDirectSum(lights.slice(1),point,normal,view,material);
  for(let channel=0;channel<3;channel++){
    assert.ok(Math.abs(shadowed[channel]-onlyTargetRemoved[channel])<1e-6);
    assert.ok(shadowed[channel]<unshadowed[channel]);
  }
  assert.deepEqual(evaluateTerraGltfPunctualPbrCsmDirectSum(
    lights,point,normal,view,material,
    resolveTerraPunctualCsmSelection({lights,...key}),
    ()=>{throw new Error('disabled selection must not query a shadow');},
  ),unshadowed);
});

test('selection uniform carries the bound light index and frame key with a disabled sentinel',()=>{
  const active=prepareTerraPunctualCsmSelectionUniform(
    resolveTerraPunctualCsmSelection({lights,...key,cascadeSource:source}),
  );
  const activeView=new DataView(active.bytes.buffer,active.bytes.byteOffset,active.bytes.byteLength);
  assert.equal(active.bytes.byteLength,16);
  assert.equal(activeView.getUint32(0,true),0);
  assert.equal(activeView.getUint32(4,true),9);
  assert.equal(activeView.getUint32(8,true),44);
  assert.equal(activeView.getFloat32(12,true),Math.fround(0.001));

  const disabled=prepareTerraPunctualCsmSelectionUniform(
    resolveTerraPunctualCsmSelection({lights,...key,cascadeSource:{...source,frameVersion:1}}),
  );
  assert.equal(new DataView(disabled.bytes.buffer).getUint32(0,true),TERRA_PUNCTUAL_CSM_DISABLED_LIGHT_INDEX);
});

test('shader shares the punctual PBR contribution and gates shadow multiplication to selected directional index',()=>{
  const shader=composeTerraGltfPunctualPbrCsmShader(3);
  assert.match(shader,/@group\(0\) @binding\(3\) var<uniform> terraPunctualCsm/);
  assert.match(shader,/@group\(0\) @binding\(4\) var<uniform> terraPunctualCsmSelection/);
  assert.match(shader,/@group\(3\) @binding\(0\) var terraCascadeDepth0/);
  assert.match(shader,/terraPunctualCsmSelection\.lightIndex == lightIndex && light\.mode\.x == 0u/);
  assert.match(shader,/terraPunctualCsmSelection\.frameVersion != terraPunctualCsm\.frameKey\.y/);
  assert.match(shader,/contribution \* terraPunctualCsmVisibility\(point\)/);
  assert.match(shader,/Point and spot lights, plus every non-selected directional, stay unshadowed/);
  assert.match(shader,/fn terraCascadedDirectionalShadowBlended/);
  assert.match(shader,/return mix\(lowerVisibility, upperVisibility, t\)/);
  assert.throws(()=>composeTerraGltfPunctualPbrCsmShader(1),/cascadeCount.*exactly 3/);
  assert.throws(()=>composeTerraGltfPunctualPbrCsmShader(2),/cascadeCount.*exactly 3/);
  assert.throws(()=>composeTerraGltfPunctualPbrCsmShader(4),/cascadeCount.*exactly 3/);
  assert.throws(()=>composeTerraGltfPunctualPbrCsmShader(3,undefined,{overlapFraction:0.5001}),/overlapFraction/);
});

test('hard split and overlap visibility affect only the selected directional while other lights stay direct',()=>{
  const hardVisibility=evaluateTerraPunctualCsmVisibilityBlend({
    viewDepth:4,splitFarDepths:[4,7,10],visibilities:[0,1,0],valid:[true,true,true],overlapFraction:0,
  });
  const overlapVisibility=evaluateTerraPunctualCsmVisibilityBlend({
    viewDepth:4,splitFarDepths:[4,7,10],visibilities:[0,1,0],valid:[true,true,true],overlapFraction:0.25,
  });
  assert.equal(hardVisibility,0);
  assert.equal(overlapVisibility,0.5);
  assert.equal(evaluateTerraPunctualCsmVisibilityBlend({
    viewDepth:3.5,splitFarDepths:[4,7,10],visibilities:[0,1,0],valid:[true,true,true],overlapFraction:0.25,
  }),0);
  assert.equal(evaluateTerraPunctualCsmVisibilityBlend({
    viewDepth:4.5,splitFarDepths:[4,7,10],visibilities:[0,1,0],valid:[true,true,true],overlapFraction:0.25,
  }),1);

  const selected=resolveTerraPunctualCsmSelection({lights,...key,cascadeSource:source});
  const combined=evaluateTerraGltfPunctualPbrCsmDirectSum(
    lights,point,normal,view,material,selected,
    ()=>evaluateTerraPunctualCsmVisibilityBlend({
      viewDepth:4,splitFarDepths:[4,7,10],visibilities:[0,1,0],valid:[true,true,true],overlapFraction:0.25,
    }),
  );
  const direct=evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material);
  const chosen=evaluateGltfPunctualPbrDirectSum([lights[0]!],point,normal,view,material);
  for(let channel=0;channel<3;channel++){
    assert.ok(Math.abs(combined[channel]-(direct[channel]-0.5*chosen[channel]))<2e-6);
  }

  for(const cascadeSource of [
    {...source,emissionDirection:[0,1,0] as const},
    {...source,frameVersion:key.frameVersion-1},
    {...source,sceneGeneration:key.sceneGeneration-1},
  ]){
    const mismatch=resolveTerraPunctualCsmSelection({lights,...key,cascadeSource});
    assert.equal(mismatch.enabled,false);
    assert.deepEqual(evaluateTerraGltfPunctualPbrCsmDirectSum(
      lights,point,normal,view,material,mismatch,
      ()=>{throw new Error('mismatched cascades must not shadow any punctual light');},
    ),direct);
  }
});

test('CSM uniform embeds the same scene/frame key used by the light selection',()=>{
  const bytes=prepareTerraPunctualCsmShadowUniform({
    view:[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
    splitFarDepths:[1,2,100],
    lightViewProjections:[
      [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
    ],
  },9,44);
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  assert.equal(bytes.byteLength,TERRA_PUNCTUAL_CSM_SHADOW_UNIFORMS_BYTES);
  assert.equal(view.getUint32(272,true),9);
  assert.equal(view.getUint32(276,true),44);
});

test('layout extension has one selected-light uniform plus only the requested cascade receiver bindings',()=>{
  const entries=terraPunctualCsmAdditionalBindingEntries(3);
  assert.deepEqual(entries.sceneGroup.map(entry=>entry.binding),[3,4]);
  assert.deepEqual(entries.receiverGroup.map(entry=>entry.binding),[0,1,2,3]);
  assert.equal(entries.sceneGroup[0]!.buffer!.minBindingSize,336);
  assert.equal(entries.sceneGroup[1]!.buffer!.minBindingSize,16);
  for(const count of [1,2,4]) assert.throws(()=>terraPunctualCsmAdditionalBindingEntries(count),/cascadeCount.*exactly 3/);
});
