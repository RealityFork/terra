import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { shadowSidednessFixture } from './terra-public-shadow-sidedness-fixture.ts';
import { createTerraStaticMaskShadowScene } from '../src/terra/renderer/static/static-renderer-mask-shadow-scene.ts';
import { fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';

test('all sidedness variants use identical real mixed-owner fit and light matrix', async () => {
  Object.assign(globalThis, { GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 }, GPUBufferUsage: { VERTEX: 1, COPY_DST: 2, UNIFORM: 4 } });
  const device = { limits: { minUniformBufferOffsetAlignment:256, maxUniformBufferBindingSize:65536, maxBufferSize:1<<24, maxBindGroups:4,
    maxVertexBuffers:8,maxVertexAttributes:16,maxVertexBufferArrayStride:2048,maxDynamicUniformBuffersPerPipelineLayout:8,
    maxUniformBuffersPerShaderStage:12,maxSampledTexturesPerShaderStage:16,maxSamplersPerShaderStage:16,maxBindingsPerBindGroup:1000 },
    pushErrorScope(){}, async popErrorScope(){return null;}, createShaderModule(){return {async getCompilationInfo(){return {messages:[]};}};},
    createBindGroupLayout(){return {};},createPipelineLayout(){return {};},createRenderPipeline(){return {};},createBindGroup(){return {};},
    createBuffer({size}: {size:number}){return {size,destroy(){}};},queue:{writeBuffer(){},async onSubmittedWorkDone(){}} } as unknown as GPUDevice;
  let expected: number[] | undefined;
  for (const mask of [false,true]) for (const mirrored of [false,true]) for (const back of [false,true]) for (const doubleSided of [false,true]) for (const noCaster of [false,true]) {
    const bytes=shadowSidednessFixture({mask,mirrored,back,doubleSided,noCaster});
    const document=parseGLB(bytes).json;
    const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external'});
    const draws=scene.scene.meshInstances.flatMap(instance=>scene.primitives.filter(p=>p.meshIndex===instance.meshIndex &&
      (p.materialIndex===undefined || scene.materials[p.materialIndex]?.alphaMode==='OPAQUE')).map(primitive=>({primitive,worldMatrix:instance.node.worldMatrix})));
    const result=await createTerraStaticMaskShadowScene(device,{scene,document,opaqueDraws:draws,lightMatrixLayout:{} as GPUBindGroupLayout,
      resolveTexture:()=>({view:{} as GPUTextureView,sampler:{} as GPUSampler}),maxCasterBytes:1<<24,isCurrent:()=>true});
    assert.equal(result.state,'ready',result.state==='fallback'?result.reason:'');
    if(result.state!=='ready') throw new Error('unexpected fallback');
    const value=[...result.center,result.radius,...fitTerraStaticDirectionalShadow(result.center,result.radius,[1.6,0,1])];
    if(expected) assert.deepEqual(value,expected,JSON.stringify({mask,mirrored,back,doubleSided,noCaster})); else expected=value;
    await result.dispose();
  }
});

test('shadow sidedness variants carry actual reversed winding, mirror and MASK cutoff', () => {
  const front = parseStaticSceneGLB(shadowSidednessFixture({mask:false,back:false,mirrored:false,doubleSided:false}));
  const bytes = shadowSidednessFixture({mask:true,back:true,mirrored:true,doubleSided:true});
  const parsed = parseStaticSceneGLB(bytes, undefined, { textureHandling: 'external' });
  const doc = parseGLB(bytes).json as Record<string, any>;
  assert.equal(parsed.primitives.length, 3);
  assert.deepEqual([...front.primitives[1]!.indices], [4,5,6,4,6,7]);
  assert.deepEqual([...parsed.primitives[1]!.indices], [4,6,5,4,7,6]);
  assert.deepEqual(doc.nodes[1].scale, [-1,1,1]);
  assert.equal(doc.materials[1].alphaMode, 'MASK');
  assert.equal(doc.materials[1].alphaCutoff, 0.5);
  assert.equal(doc.materials[1].doubleSided, true);
  assert.equal(doc.materials[1].pbrMetallicRoughness.baseColorTexture.index, 0);
  const baseline = parseGLB(shadowSidednessFixture({mask:true,back:true,mirrored:true,doubleSided:true,noCaster:true}));
  const control = baseline.json as Record<string, any>;
  assert.deepEqual(control.nodes, doc.nodes);
  assert.deepEqual(control.meshes, doc.meshes);
  assert.deepEqual(baseline.bin, parseGLB(bytes).bin);
  assert.equal(control.materials[1].alphaMode, 'MASK');
  assert.equal(control.materials[1].pbrMetallicRoughness.baseColorFactor[3], 0);
  assert.equal(control.materials[1].pbrMetallicRoughness.baseColorTexture, undefined);
});
