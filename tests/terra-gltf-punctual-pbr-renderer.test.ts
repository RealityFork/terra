import assert from 'node:assert/strict';
import test from 'node:test';
import {
  composeTerraGltfPunctualPbrViewerShader,
  createTerraGltfPunctualPbrRendererPipeline,
  TerraGltfPunctualPbrRendererError,
} from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import type { TerraGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';

test('viewer shader variant injects storage lights and replaces only the direct-light path',()=>{
  const shader=composeTerraGltfPunctualPbrViewerShader();
  assert.match(shader,/@group\(0\) @binding\(2\) var<storage, read> punctualLights/);
  assert.match(shader,/terraGltfPunctualPbrDirectSum\(/);
  assert.doesNotMatch(shader,/let direct = terraPbrDirectLighting\(/);
  assert.match(shader,/terraGltfEmissiveRadiance/);
  assert.match(shader,/textureSample\(normalTexture/);
  assert.match(shader,/terraEvaluateDiffuseIrradianceSH/);
  assert.throws(()=>composeTerraGltfPunctualPbrViewerShader('struct SceneUniforms {}'),/shader seam/);
});

function makeDevice() {
  const stack:string[]=[];
  let pipelineDescriptor:unknown;
  const sceneUniform={size:112} as GPUBuffer;
  const shUniform={size:160} as GPUBuffer;
  const makeBuffer=(capacity:number,count:number,status:'ready'|'device-lost'|'disposed'='ready')=>({
    buffer:{size:16+capacity*80} as GPUBuffer,capacity,lightCount:count,byteLength:16+capacity*80,
    status,error:undefined,update(){return count;},dispose:async()=>{},
  } as TerraGltfPunctualLightGpuBuffer);
  const device={
    limits:{maxBufferSize:65536,maxStorageBufferBindingSize:65536,maxStorageBuffersPerShaderStage:4},
    queue:{writeBuffer(){},submit(){},onSubmittedWorkDone:async()=>{}},
    lost:new Promise<GPUDeviceLostInfo>(()=>{}),
    pushErrorScope(kind:string){stack.push(kind);},
    popErrorScope(){assert.ok(stack.length);stack.pop();return Promise.resolve(null);},
    createShaderModule(){return {getCompilationInfo:async()=>({messages:[]})};},
    createBindGroupLayout(descriptor:unknown){return {descriptor};},
    createPipelineLayout(descriptor:unknown){return {descriptor};},
    createRenderPipeline(descriptor:unknown){pipelineDescriptor=descriptor;return {descriptor};},
    createBindGroup(descriptor:unknown){return {descriptor};},
    __stack:stack,__getPipeline:()=>pipelineDescriptor,
    __sceneUniform:sceneUniform,__shUniform:shUniform,__light:makeBuffer,
  } as unknown as GPUDevice & {
    __stack:string[];__getPipeline():any;__sceneUniform:GPUBuffer;__shUniform:GPUBuffer;
    __light:(capacity:number,count:number,status?:'ready'|'device-lost'|'disposed')=>TerraGltfPunctualLightGpuBuffer;
  };
  return device;
}
const options={
  format:'rgba16float' as GPUTextureFormat,
  materialLayout:{} as GPUBindGroupLayout,
  modelLayout:{} as GPUBindGroupLayout,
  vertexBuffers:[{arrayStride:64,attributes:[{shaderLocation:0,offset:0,format:'float32x3' as GPUVertexFormat}]}],
  alphaMode:'BLEND' as const,
  mirrored:true,
};

test('builds an explicit renderer pipeline layout with scene, material, and model groups',async()=>{
  const device=makeDevice();
  const renderer=await createTerraGltfPunctualPbrRendererPipeline(device,options);
  assert.deepEqual(device.__stack,[]);
  const descriptor=device.__getPipeline();
  assert.equal(descriptor.layout.descriptor.bindGroupLayouts.length,3);
  assert.equal(descriptor.primitive.frontFace,'cw');
  assert.equal(descriptor.fragment.targets[0].blend.color.srcFactor,'src-alpha');
  assert.equal(descriptor.depthStencil,undefined);
  const sceneLayout=renderer.sceneBindGroupLayout as unknown as {descriptor:{entries:Array<{binding:number;buffer:{minBindingSize:number}}>}};
  assert.equal(sceneLayout.descriptor.entries[2].buffer.minBindingSize,96);
  assert.match(renderer.shaderCode,/terraGltfPunctualPbrDirectSum/);
});

test('binds ready light data; falls back for zero, disabled, or lost sets',async()=>{
  const device=makeDevice();
  const renderer=await createTerraGltfPunctualPbrRendererPipeline(device,options);
  const sceneBuffers=(lights:TerraGltfPunctualLightGpuBuffer)=>({
    sceneUniformBuffer:device.__sceneUniform,diffuseShUniformBuffer:device.__shUniform,lights,
  });
  const fallback={pipeline:{fallback:true} as unknown as GPURenderPipeline,sceneBindGroup:{fallback:true} as unknown as GPUBindGroup};
  const active=renderer.selectSceneBinding(sceneBuffers(device.__light(4,2)));
  assert.equal(active.lightingMode,'punctual-direct');
  assert.equal(active.pipeline,renderer.pipeline);
  const group=active.sceneBindGroup as unknown as {descriptor:{entries:Array<{binding:number;resource:{buffer:GPUBuffer;size?:number}}>}};
  assert.deepEqual(group.descriptor.entries.map(entry=>entry.binding),[0,1,2]);
  assert.equal(group.descriptor.entries[2].resource.size,16+4*80);

  assert.equal(renderer.selectSceneBinding(sceneBuffers(device.__light(0,0)),{fallback}).lightingMode,'fallback');
  assert.equal(renderer.selectSceneBinding(sceneBuffers(device.__light(4,2)),{enabled:false,fallback}).pipeline,fallback.pipeline);
  assert.equal(renderer.selectSceneBinding(sceneBuffers(device.__light(4,2,'device-lost')),{fallback}).lightingMode,'fallback');
  assert.equal(renderer.selectSceneBinding(sceneBuffers(device.__light(1,0))).lightingMode,'punctual-empty');
  assert.throws(()=>renderer.selectSceneBinding(sceneBuffers(device.__light(0,0))),/provide the existing viewer fallback/);
  assert.throws(()=>renderer.selectSceneBinding(undefined),TerraGltfPunctualPbrRendererError);
});

test('rejects malformed light-buffer metadata and undersized renderer uniforms',async()=>{
  const device=makeDevice();
  const renderer=await createTerraGltfPunctualPbrRendererPipeline(device,options);
  const malformed={...device.__light(2,1),byteLength:16} as TerraGltfPunctualLightGpuBuffer;
  assert.throws(()=>renderer.createSceneBindGroup({
    sceneUniformBuffer:device.__sceneUniform,diffuseShUniformBuffer:device.__shUniform,lights:malformed,
  }),/byteLength/);
  assert.throws(()=>renderer.createSceneBindGroup({
    sceneUniformBuffer:{size:16} as GPUBuffer,diffuseShUniformBuffer:device.__shUniform,lights:device.__light(2,1),
  }),/112 bytes/);
});
