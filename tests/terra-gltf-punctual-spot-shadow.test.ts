import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL, parseGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import {
  composeTerraGltfPunctualPbrSpotShadowShader,
  createTerraPunctualSpotShadowMap,
  evaluateTerraGltfPunctualPbrSpotShadowDirectSum,
  evaluateTerraSpotShadowDepthTap,
  prepareTerraPunctualSpotShadowFrame,
  prepareTerraPunctualSpotShadowUniform,
  projectTerraSpotShadowPoint,
  terraPunctualSpotShadowAdditionalBindingEntries,
  resolveTerraPunctualSpotShadowFrame,
  TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES,
  validateTerraPunctualSpotShadowMapSize,
  type TerraSpotShadowVec3,
} from '../src/terra/gltf/lighting/gltf-punctual-spot-shadow.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';

const bytes=buildTerraPunctualLightDemoGlb();
const parsed=parseGLB(bytes);
const doc=parsed.json;
const scene=importGltfScene(doc,undefined,{externalExtensions:[KHR_LIGHTS_PUNCTUAL]});
const matrices:Array<ArrayLike<number>|undefined>=Array.from({length:(doc.nodes as unknown[]).length},(_,i)=>scene.getNode(i)?.worldMatrix);
const input=(overrides:Partial<{
  sceneGeneration:number;frameVersion:number;lightIndex:number;nodeIndex:number;
  worldMatrices:ReadonlyMap<number,ArrayLike<number>>|readonly (ArrayLike<number>|undefined)[];
}>={})=>({
  document:doc,worldMatrices:matrices,sceneGeneration:7,frameVersion:42,lightIndex:2,nodeIndex:4,...overrides,
});

test('generated GLB scene binds the selected spot to its transformed perspective camera',()=>{
  const staticData=parseStaticGLB(bytes,{sceneHandling:'external',punctualLightsHandling:'external'});
  assert.ok(staticData.primitives.length>0);
  assert.ok(staticData.primitives[0]!.indices.length>0);
  const bindings=parseGltfPunctualLights(doc).nodeBindings;
  assert.equal(bindings[2]!.nodeIndex,4);
  const frame=prepareTerraPunctualSpotShadowFrame(input());
  assert.equal(frame.enabled,true);
  assert.ok(Math.abs(frame.position[0]-(-1.75))<1e-6);
  assert.ok(Math.abs(frame.position[1]-3.1)<1e-6);
  assert.ok(Math.abs(frame.position[2]-2)<1e-6);
  assert.ok(frame.emissionDirection[1]<-0.8 && frame.emissionDirection[2]<-0.4);
  assert.ok(Math.abs(frame.outerConeAngle-0.55)<1e-6);
  assert.ok(Math.abs(frame.farPlane-7)<1e-6);
  const center: [number,number,number]=[
    frame.position[0]+frame.emissionDirection[0]*2,
    frame.position[1]+frame.emissionDirection[1]*2,
    frame.position[2]+frame.emissionDirection[2]*2,
  ];
  const projected=projectTerraSpotShadowPoint(frame,center);
  assert.ok(projected);
  assert.ok(Math.abs(projected[0]-0.5)<1e-5 && Math.abs(projected[1]-0.5)<1e-5);
  const nearPoint=[frame.position[0]+frame.emissionDirection[0]*frame.nearPlane,
    frame.position[1]+frame.emissionDirection[1]*frame.nearPlane,
    frame.position[2]+frame.emissionDirection[2]*frame.nearPlane] as const;
  const farInside=frame.farPlane*(1-1e-5);
  const farPoint=[frame.position[0]+frame.emissionDirection[0]*farInside,
    frame.position[1]+frame.emissionDirection[1]*farInside,
    frame.position[2]+frame.emissionDirection[2]*farInside] as const;
  const nearProjected=projectTerraSpotShadowPoint(frame,nearPoint);
  const farProjected=projectTerraSpotShadowPoint(frame,farPoint);
  assert.ok(nearProjected && Math.abs(nearProjected[2])<1e-4);
  assert.ok(farProjected && Math.abs(farProjected[2]-1)<1e-4);
  const justBeforeNear=frame.position.map((value,axis)=>value+frame.emissionDirection[axis]!*frame.nearPlane*0.999997) as unknown as TerraSpotShadowVec3;
  const justBeyondFar=frame.position.map((value,axis)=>value+frame.emissionDirection[axis]!*frame.farPlane*(1+3e-6)) as unknown as TerraSpotShadowVec3;
  assert.equal(projectTerraSpotShadowPoint(frame,justBeforeNear),null);
  assert.equal(projectTerraSpotShadowPoint(frame,justBeyondFar),null);
  assert.equal(projectTerraSpotShadowPoint(frame,[frame.position[0],frame.position[1]+1,frame.position[2]]),null);
});

test('spot selection fails closed for wrong binding, scene/frame, moved transform and unsupported shear',()=>{
  assert.throws(()=>prepareTerraPunctualSpotShadowFrame(input({lightIndex:1,nodeIndex:3})),/not the requested spot/);
  const frame=prepareTerraPunctualSpotShadowFrame(input());
  assert.equal(resolveTerraPunctualSpotShadowFrame(frame,input({frameVersion:43})).enabled,false);
  assert.equal(resolveTerraPunctualSpotShadowFrame(frame,input({sceneGeneration:8})).enabled,false);
  const moved=matrices.slice();
  moved[4]=new Float32Array([1,0,0,0,0,0.5,-0.8660254,0,0,0.8660254,0.5,0,-1.75,3.2,2,1]);
  assert.equal(resolveTerraPunctualSpotShadowFrame(frame,input({worldMatrices:moved})).enabled,false);
  const sheared=matrices.slice();
  sheared[4]=new Float32Array([1,0,0,0,0.2,1,0,0,0,0,1,0,-1.75,3.1,2,1]);
  assert.throws(()=>prepareTerraPunctualSpotShadowFrame(input({worldMatrices:sheared})),/shear/);
});

test('only the exact selected spot contribution receives visibility and uniform is bounded',()=>{
  const frame=prepareTerraPunctualSpotShadowFrame(input());
  assert.equal(frame.validatedForCurrentFrame,false);
  assert.throws(()=>prepareTerraPunctualSpotShadowUniform(frame,512,512),/valid for the current scene\/frame/);
  const resolved=resolveTerraPunctualSpotShadowFrame(frame,input());
  assert.equal(resolved.enabled,true);
  assert.equal(resolved.validatedForCurrentFrame,true);
  const lights=adaptGltfPunctualLights(doc,matrices);
  const normal=[0,1,0] as const, view=[0,1,0] as const, point=[0.25,0.1,0.2] as const;
  const material={baseColor:[0.68,0.72,0.78] as const,metallic:0,roughness:0.82};
  const calls:number[]=[];
  const shadowed=evaluateTerraGltfPunctualPbrSpotShadowDirectSum(lights,point,normal,view,material,resolved,(i)=>{calls.push(i);return 0;});
  const unshadowed=evaluateGltfPunctualPbrDirectSum(lights,point,normal,view,material);
  const nonSpot=evaluateGltfPunctualPbrDirectSum(lights.filter((_,i)=>i!==2),point,normal,view,material);
  assert.deepEqual(calls,[2]);
  for(let c=0;c<3;c++) assert.ok(Math.abs(shadowed[c]!-nonSpot[c]!)<2e-5);
  assert.ok(unshadowed.some((v,i)=>Math.abs(v-shadowed[i]!)>1e-6));
  const uniform=prepareTerraPunctualSpotShadowUniform(resolved,512,512,{radius:2,receiverBias:0.002});
  assert.equal(uniform.byteLength,TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES);
  const f=new Float32Array(uniform.buffer);
  const u=new Uint32Array(uniform.buffer);
  assert.equal(u[16],2);assert.equal(u[17],2);assert.equal(u[18],7);assert.equal(u[19],42);
  assert.equal(f[20],Math.fround(0.002));assert.equal(f[22],1/512);assert.equal(f[23],1/512);
  assert.throws(()=>prepareTerraPunctualSpotShadowUniform(resolved,512,512,{radius:3}),/radius/);
  assert.throws(()=>prepareTerraPunctualSpotShadowUniform(resolved,512,512,{receiverBias:0.2}),/receiverBias/);
});

test('depth tap and byte cap use forward-Z bounded semantics',()=>{
  assert.equal(evaluateTerraSpotShadowDepthTap(0.5,0.5,0),1);
  assert.equal(evaluateTerraSpotShadowDepthTap(0.5001,0.5,0),0);
  assert.equal(evaluateTerraSpotShadowDepthTap(0.501,0.5,0.002),1);
  assert.equal(validateTerraPunctualSpotShadowMapSize(2048,2048,{maxTextureDimension2D:4096,maxTextureArrayLayers:256}),16*1024*1024);
  assert.throws(()=>validateTerraPunctualSpotShadowMapSize(2049,1,{maxTextureDimension2D:4096,maxTextureArrayLayers:256}),/2048/);
  assert.throws(()=>validateTerraPunctualSpotShadowMapSize(2048,2048,{maxTextureDimension2D:1024,maxTextureArrayLayers:256}),/2048/);
});

test('WGSL composition calls shared PBR for all lights and gates map to selected spot index',()=>{
  const shader=composeTerraGltfPunctualPbrSpotShadowShader();
  const entries=terraPunctualSpotShadowAdditionalBindingEntries();
  assert.equal(entries.sceneGroup[0]!.binding,5);
  assert.equal(entries.sceneGroup[0]!.buffer?.minBindingSize,TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES);
  assert.equal(entries.receiverGroup[0]!.texture?.sampleType,'depth');
  assert.match(shader,/terraGltfPunctualPbrDirectSumSpotShadow/);
  assert.match(shader,/sourceKey\.x==lightIndex && light\.mode\.x==2u/);
  assert.match(shader,/sourceKey\.x!=0xffffffffu/);
  assert.match(shader,/textureLoad\(terraSpotShadowDepth/);
  assert.match(shader,/radius > 2u/);
});

function deferred<T=void>(){
  let resolve!:(value:T|PromiseLike<T>)=>void;
  const promise=new Promise<T>(r=>{resolve=r;});
  return {promise,resolve};
}
function mockDevice(){
  let lostResolve!:(value:GPUDeviceLostInfo)=>void;
  const lost=new Promise<GPUDeviceLostInfo>(r=>{lostResolve=r;});
  const destroyed:object[]=[];
  let fence=Promise.resolve();
  const device={
    limits:{maxTextureDimension2D:4096,maxTextureArrayLayers:256},
    lost,queue:{onSubmittedWorkDone:()=>fence},
    pushErrorScope:()=>{},popErrorScope:async()=>null,
    createTexture:()=>({
      createView:()=>({}),
      destroy(){destroyed.push(this);},
    }),
  } as unknown as GPUDevice;
  return {device,destroyed,setFence(p:Promise<void>){fence=p;},lose(){lostResolve({reason:'unknown',message:'test loss'} as GPUDeviceLostInfo);}};
}
test('spot shadow depth owner transactionally resizes, serializes and disposes borrowed target',async()=>{
  const {device,destroyed,setFence}=mockDevice();
  const map=await createTerraPunctualSpotShadowMap(device,64,64);
  const original=map.target!;
  const gate=deferred<void>();setFence(gate.promise);
  const resize=map.resize(128,128);
  await Promise.resolve();await Promise.resolve();
  assert.equal(map.target,original);
  await assert.rejects(map.resize(256,256),/in flight/);
  let done=false;const dispose=map.dispose().then(()=>{done=true;});
  await Promise.resolve();assert.equal(done,false);
  gate.resolve();await resize.catch(()=>{});await dispose;
  assert.equal(map.status,'disposed');assert.equal(map.target,undefined);
  assert.ok(destroyed.includes(original.texture));
});
test('spot shadow map hides the target on device loss',async()=>{
  const {device,lose}=mockDevice();
  const map=await createTerraPunctualSpotShadowMap(device,32,32);
  lose();await Promise.resolve();await Promise.resolve();
  assert.equal(map.status,'device-lost');assert.equal(map.target,undefined);
  await map.dispose();
});
