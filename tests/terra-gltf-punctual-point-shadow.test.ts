import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL, parseGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  createTerraPunctualPointShadowMap,
  evaluateTerraPunctualPointShadowPcf,
  evaluateTerraGltfPunctualPbrPointShadowDirectSum,
  prepareTerraPunctualPointShadowFrame,
  prepareTerraPunctualPointShadowUniform,
  projectTerraPunctualPointShadow,
  resolveTerraPunctualPointShadowFrame,
  selectTerraPointShadowFace,
  terraPunctualPointShadowAdditionalBindingEntries,
  TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES,
  TERRA_PUNCTUAL_POINT_SHADOW_WGSL,
  TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL,
  composeTerraGltfPunctualPbrPointShadowShader,
  validateTerraPunctualPointShadowFaceSize,
} from '../src/terra/gltf/lighting/gltf-punctual-point-shadow.ts';

const bytes=buildTerraPunctualLightDemoGlb(),doc=parseGLB(bytes).json;
const scene=importGltfScene(doc,undefined,{externalExtensions:[KHR_LIGHTS_PUNCTUAL]});
const matrices:Array<ArrayLike<number>|undefined>=Array.from({length:(doc.nodes as unknown[]).length},(_,i)=>scene.getNode(i)?.worldMatrix);
const input=(overrides:Partial<{sceneGeneration:number;frameVersion:number;lightIndex:number;nodeIndex:number;
  worldMatrices:ReadonlyMap<number,ArrayLike<number>>|readonly (ArrayLike<number>|undefined)[]}>={})=>({
  document:doc,worldMatrices:matrices,sceneGeneration:9,frameVersion:23,lightIndex:1,nodeIndex:3,...overrides,
});

test('generated GLB point node builds six consistent +X/-X/+Y/-Y/+Z/-Z face cameras',()=>{
  assert.equal(parseGltfPunctualLights(doc).nodeBindings[1]!.nodeIndex,3);
  const prepared=prepareTerraPunctualPointShadowFrame(input());
  assert.equal(prepared.validatedForCurrentFrame,false);
  assert.deepEqual(prepared.position,[2.25,2.0999999046325684,2]);
  assert.equal(prepared.faceViewProjections.length,6);
  assert.ok(Object.isFrozen(prepared.faceViewProjections[0]));
  const frame=resolveTerraPunctualPointShadowFrame(prepared,input());
  assert.equal(frame.enabled,true);
  assert.equal(frame.validatedForCurrentFrame,true);
  const directions=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]] as const;
  directions.forEach((direction,face)=>{
    const point=frame.position.map((value,axis)=>value+direction[axis]!*2);
    const projection=projectTerraPunctualPointShadow(frame,point);
    assert.ok(projection);
    assert.equal(projection.face,face);
    assert.ok(Math.abs(projection.uv[0]-0.5)<1e-6&&Math.abs(projection.uv[1]-0.5)<1e-6);
    assert.ok(projection.depth>0&&projection.depth<1);
    assert.ok(Math.abs(projection.distance-2)<1e-6);
  });
  assert.deepEqual([0,1,2,3,4,5].map(face=>selectTerraPointShadowFace(directions[face]!)),[0,1,2,3,4,5]);
  assert.equal(selectTerraPointShadowFace([1,1,1]),0,'ties resolve X, then Y, then Z');
  assert.equal(projectTerraPunctualPointShadow(frame,[frame.position[0],frame.position[1],frame.position[2]]),null);
  assert.equal(projectTerraPunctualPointShadow(frame,[frame.position[0]+frame.farPlane*1.01,frame.position[1],frame.position[2]]),null);
});

test('point shadow accepts singular finite transforms because point position needs no direction frame',()=>{
  const singular=[0,0,0,0,0,0,0,0,0,0,0,0,7,8,9,1];
  const frame=prepareTerraPunctualPointShadowFrame(input({worldMatrices:[undefined,undefined,undefined,new Float32Array(singular)]}));
  assert.deepEqual(frame.position,[7,8,9]);
  assert.throws(()=>prepareTerraPunctualPointShadowFrame(input({worldMatrices:[undefined,undefined,undefined,[1,0,0,2,0,1,0,0,0,0,1,0,0,0,0,1]]})),/affine/);
});

test('wrong binding, stale scene/frame, moved position and invalid ranges fail closed',()=>{
  assert.throws(()=>prepareTerraPunctualPointShadowFrame(input({lightIndex:2,nodeIndex:4})),/not the requested point/);
  const frame=prepareTerraPunctualPointShadowFrame(input());
  assert.equal(resolveTerraPunctualPointShadowFrame(frame,input({sceneGeneration:10})).enabled,false);
  assert.equal(resolveTerraPunctualPointShadowFrame(frame,input({frameVersion:24})).enabled,false);
  const moved=matrices.slice();moved[3]=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,3,2,2,1]);
  assert.equal(resolveTerraPunctualPointShadowFrame(frame,input({worldMatrices:moved})).enabled,false);
  assert.throws(()=>prepareTerraPunctualPointShadowFrame(input({nearPlane:7})),/near < far/);
  const noPointRange=structuredClone(doc) as {extensions:{KHR_lights_punctual:{lights:Array<{range?:number}>}}};
  delete noPointRange.extensions.KHR_lights_punctual.lights[1]!.range;
  assert.throws(()=>prepareTerraPunctualPointShadowFrame(input({document:noPointRange,farPlane:1e7})),/bounded/);
  const shortRange=prepareTerraPunctualPointShadowFrame(input({document:noPointRange,farPlane:0.005}));
  assert.ok(shortRange.nearPlane>0&&shortRange.nearPlane<shortRange.farPlane);
});

test('uniform packing and shader bindings agree on all six matrix/key/near/far offsets',()=>{
  const frame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(input()),input());
  assert.throws(()=>prepareTerraPunctualPointShadowUniform({...frame,validatedForCurrentFrame:false},128,128),/validated/);
  const uniform=prepareTerraPunctualPointShadowUniform(frame,128,128,{radius:2,receiverBias:0.003});
  assert.equal(uniform.byteLength,TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES);
  const floats=new Float32Array(uniform.buffer),words=new Uint32Array(uniform.buffer);
  for(let face=0;face<6;face++)assert.deepEqual(Array.from(floats.slice(face*16,(face+1)*16)),Array.from(frame.faceViewProjections[face]!));
  assert.deepEqual(Array.from(words.slice(96,100)),[1,2,9,23]);
  assert.deepEqual(Array.from(floats.slice(100,108)),[...frame.position,frame.nearPlane,Math.fround(0.003),1/128,1/128,frame.farPlane]);
  assert.throws(()=>prepareTerraPunctualPointShadowUniform(frame,64,32),/square/);
  assert.throws(()=>prepareTerraPunctualPointShadowUniform(frame,2048,2048),/1024/);
  const entries=terraPunctualPointShadowAdditionalBindingEntries();
  assert.equal(entries.sceneGroup[0]!.binding,6);
  assert.equal(entries.sceneGroup[0]!.buffer?.minBindingSize,432);
  assert.equal(entries.receiverGroup[0]!.texture?.viewDimension,'2d-array');
  assert.match(TERRA_PUNCTUAL_POINT_SHADOW_WGSL,/texture_depth_2d_array/);
  assert.match(TERRA_PUNCTUAL_POINT_SHADOW_WGSL,/terraPointSelectFace/);
  assert.match(TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL,/light\.mode\.x==1u/);
  assert.match(composeTerraGltfPunctualPbrPointShadowShader(),/terraGltfPunctualPbrDirectSumPointShadow/);
});

test('CPU PCF remaps edge taps to adjacent cube faces and fails open outside range',()=>{
  const frame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(input()),input());
  const point=[frame.position[0]+2,frame.position[1],frame.position[2]+2];
  const faces=new Set<number>();
  const visibility=evaluateTerraPunctualPointShadowPcf(frame,point,8,8,1,0.001,(face)=>{faces.add(face);return 1;});
  assert.equal(visibility,1);
  assert.ok(faces.has(0)&&faces.has(4),'the +X/+Z seam uses samples from both faces');
  assert.equal(evaluateTerraPunctualPointShadowPcf(frame,[frame.position[0],frame.position[1],frame.position[2]],8,8,2,0,()=>0),1);
  assert.equal(evaluateTerraPunctualPointShadowPcf(frame,[frame.position[0]+frame.farPlane*2,frame.position[1],frame.position[2]],8,8,0,0,()=>0),1);
  assert.throws(()=>evaluateTerraPunctualPointShadowPcf(frame,point,8,8,3,0,()=>0),/radius/);
});

test('only the selected point contribution receives visibility',()=>{
  const frame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(input()),input());
  const lights=adaptGltfPunctualLights(doc,matrices),point=[0.25,0.1,0.2] as const;
  const normal=[0,1,0] as const,view=[0,1,0] as const;
  const material={baseColor:[0.68,0.72,0.78] as const,metallic:0,roughness:0.82};
  const calls:number[]=[];
  const shadowed=evaluateTerraGltfPunctualPbrPointShadowDirectSum(lights,point,normal,view,material,frame,index=>{calls.push(index);return 0;});
  const unshadowed=evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material);
  const withoutPoint=evaluateGltfPunctualPbrDirectSum(lights.filter((_,i)=>i!==1),point,normal,view,material);
  assert.deepEqual(calls,[1]);
  for(let c=0;c<3;c++)assert.ok(Math.abs(shadowed[c]!-withoutPoint[c]!)<2e-5);
  assert.ok(unshadowed.some((v,i)=>Math.abs(v-shadowed[i]!)>1e-6));
});

function deferred<T=void>(){
  let resolve!:(value:T|PromiseLike<T>)=>void;
  const promise=new Promise<T>(r=>{resolve=r;});return {promise,resolve};
}
function mockDevice(){
  let lostResolve!:(value:GPUDeviceLostInfo)=>void;const lost=new Promise<GPUDeviceLostInfo>(r=>{lostResolve=r;});
  let fence=Promise.resolve();const made:Array<{destroyed:boolean;viewDescriptors:unknown[]}>=[];const scope:string[]=[];
  const device={
    limits:{maxTextureDimension2D:2048,maxTextureArrayLayers:256},lost,
    queue:{onSubmittedWorkDone:()=>fence},
    pushErrorScope:(kind:string)=>scope.push(kind),popErrorScope:async()=>{scope.pop();return null;},
    createTexture:(descriptor:unknown)=>{
      const record={destroyed:false,viewDescriptors:[] as unknown[]};made.push(record);
      return {createView:(viewDescriptor:unknown)=>{record.viewDescriptors.push(viewDescriptor);return {};},destroy(){record.destroyed=true;}};
    },
  } as unknown as GPUDevice;
  return {device,made,scope,setFence(p:Promise<void>){fence=p;},lose(){lostResolve({reason:'unknown',message:'fixture loss'} as GPUDeviceLostInfo);}};
}
test('depth cube creates six borrowed face views and transactional resize retires old texture after fence',async()=>{
  const {device,made,scope,setFence}=mockDevice();
  const map=await createTerraPunctualPointShadowMap(device,64);
  const old=map.target!;
  assert.equal(old.faceViews.length,6);assert.equal(old.byteLength,64*64*6*4);assert.equal(scope.length,0);
  const gate=deferred<void>();setFence(gate.promise);
  const resizing=map.resize(128);
  await Promise.resolve();await Promise.resolve();
  assert.equal(map.target,old);assert.equal(made[0]!.destroyed,false,'committed cube survives while candidate resize is pending');
  await assert.rejects(map.resize(32),/in flight/);
  let disposed=false;const dispose=map.dispose().then(()=>{disposed=true;});
  await Promise.resolve();assert.equal(disposed,false);
  gate.resolve();await resizing.catch(()=>{});await dispose;
  assert.equal(map.status,'disposed');assert.equal(map.target,undefined);
  assert.equal(made[0]!.destroyed,true);assert.equal(made[1]!.destroyed,true);
  assert.equal(scope.length,0);
});
test('point shadow map rejects over-cap sizes and hides target on device loss',async()=>{
  assert.equal(validateTerraPunctualPointShadowFaceSize(1024,{maxTextureDimension2D:2048,maxTextureArrayLayers:6}),24*1024*1024);
  assert.throws(()=>validateTerraPunctualPointShadowFaceSize(1025,{maxTextureDimension2D:4096,maxTextureArrayLayers:256}),/1024/);
  assert.throws(()=>validateTerraPunctualPointShadowFaceSize(64,{maxTextureDimension2D:2048,maxTextureArrayLayers:5}),/six/);
  assert.throws(()=>validateTerraPunctualPointShadowFaceSize(64,{maxTextureDimension2D:0,maxTextureArrayLayers:6}),/limits/);
  assert.throws(()=>validateTerraPunctualPointShadowFaceSize(64,{maxTextureDimension2D:2048,maxTextureArrayLayers:Number.NaN}),/limits/);
  const {device,lose}=mockDevice();const map=await createTerraPunctualPointShadowMap(device,32);lose();
  await Promise.resolve();await Promise.resolve();assert.equal(map.status,'device-lost');assert.equal(map.target,undefined);await map.dispose();
});
