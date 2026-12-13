import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { prepareWorldGiMaterialBatches } from '../src/terra/renderer/static/static-renderer-world-gi-materials.ts';
import { worldGiTexturedFixture } from './terra-world-gi-textured-fixture.ts';
import { publicSparseMultiMrFixture } from './terra-public-sparse-multi-mr-fixture.ts';

test('scene material batches preserve real texture identity and reject missing or duplicate coverage',()=>{
 const document=parseGLB(worldGiTexturedFixture(undefined,{donorMaterial:true})).json;
 const textureCount=Array.isArray(document.textures)?document.textures.length:0;
 const materials=resolveGltfMaterialDescriptors(document,textureCount,{textureTransformHandling:'external'}).materials;
 const bindings=new Map<number,{view:GPUTextureView;sampler:GPUSampler}>();
 for(let i=0;i<textureCount;i++)bindings.set(i,{view:{id:i} as unknown as GPUTextureView,sampler:{} as GPUSampler});
 const batches=prepareWorldGiMaterialBatches([0,1],materials,document,bindings);
 assert.deepEqual(batches.map(b=>b.id),[0,1]);
 for(const b of batches)assert.equal(b.texture.view,bindings.get(b.material.textures.baseColor!.index)!.view);
 assert.throws(()=>prepareWorldGiMaterialBatches([0,0],materials,document,bindings),/duplicate/);
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,document,new Map()),/binding unavailable/);
 const bad=structuredClone(document) as any;bad.materials[1].extensions={UNKNOWN:{}};
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,bad,bindings),/extension/);
});

test('double-sided opaque donor requires explicit diagnostic admission and never admits BLEND',()=>{
 const document=structuredClone(parseGLB(publicSparseMultiMrFixture(new Uint8Array([1,2,3,4]),new Uint8Array([5,6,7,8]),{receiverMetallic:0,donorMetallic:0})).json) as any;
 document.materials[0].doubleSided=true;
 const view={} as GPUTextureView,sampler={} as GPUSampler,base=new Map([[0,{view,sampler}]]);
 const binding={textureIndex:1,texCoord:0,colorSpace:'linear',texture:{view,sampler}};
 const pbr=[{sourceMaterialIndex:0,metallicRoughness:{metallicChannel:'b',binding}}] as any;
 const materials=resolveGltfMaterialDescriptors(document,2).materials;
 assert.throws(()=>prepareWorldGiMaterialBatches([0],materials,document,base),/unsupported/);
 assert.throws(()=>prepareWorldGiMaterialBatches([0],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:pbr}),/unsupported/);
 const accepted=prepareWorldGiMaterialBatches([0],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:pbr,allowDoubleSidedDonors:true});
 assert.equal(accepted[0]!.material,materials[0]);assert.equal(accepted[0]!.material.parameters.doubleSided,true);
 document.materials[0].alphaMode='BLEND';const blended=resolveGltfMaterialDescriptors(document,2).materials;
 assert.throws(()=>prepareWorldGiMaterialBatches([0],blended,document,base,{diagnosticMetallic:true,pbrTextureSets:pbr,allowDoubleSidedDonors:true}),/unsupported/);
});

test('color emission donor admission preserves white fallback and real emissive view',()=>{
 const document=structuredClone(parseGLB(publicSparseMultiMrFixture(new Uint8Array([1,2,3,4]),new Uint8Array([5,6,7,8]),{receiverMetallic:0,donorMetallic:0})).json) as any;
 delete document.materials[1].pbrMetallicRoughness.baseColorTexture;document.materials[1].emissiveFactor=[.8,.4,.2];document.materials[1].emissiveTexture={index:0};
 const materials=resolveGltfMaterialDescriptors(document,2).materials,view={} as GPUTextureView,sampler={} as GPUSampler;
 const textures=new Map([[0,{view,sampler}]]),mr={sourceMaterialIndex:1,metallicRoughness:{metallicChannel:'b',binding:{textureIndex:1,texCoord:0,colorSpace:'linear',texture:{view,sampler}}}} as any;
 const options={diagnosticMetallic:true,pbrTextureSets:[mr],allowColorEmission:true} as const;
 assert.throws(()=>prepareWorldGiMaterialBatches([1],materials,document,textures),/unsupported/);
 assert.throws(()=>prepareWorldGiMaterialBatches([1],materials,document,textures,{diagnosticMetallic:true,pbrTextureSets:[mr]}),/unsupported/);
 const result=prepareWorldGiMaterialBatches([1],materials,document,textures,options)[0]!;
 assert.equal(result.material,materials[1]);assert.equal(result.texture,null);assert.equal(result.emissiveTexture!.view,view);
 assert.throws(()=>prepareWorldGiMaterialBatches([1],materials,document,new Map(),options),/emissive texture binding unavailable/);
 const absent=structuredClone(document);delete absent.materials[1].emissiveTexture;
 const noTexture=resolveGltfMaterialDescriptors(absent,2).materials;
 assert.equal(prepareWorldGiMaterialBatches([1],noTexture,absent,textures,options)[0]!.emissiveTexture,null);
 const invalid=structuredClone(document);invalid.materials[1].emissiveTexture.extensions={UNKNOWN:{}};
 assert.throws(()=>prepareWorldGiMaterialBatches([1],materials,invalid,textures,options),/emission or texture unavailable/);
 const uv1=[materials[0]!,{...materials[1]!,textures:{...materials[1]!.textures,emissive:{...materials[1]!.textures.emissive!,texCoord:1}}}];
 assert.throws(()=>prepareWorldGiMaterialBatches([1],uv1,document,textures,options),/emission or texture unavailable/);
});

test('diagnostic normal approximation requires matching direct texture provenance',()=>{
 const document=structuredClone(parseGLB(publicSparseMultiMrFixture(new Uint8Array([1,2,3,4]),new Uint8Array([5,6,7,8]),{receiverMetallic:0,donorMetallic:1})).json) as any;
 document.materials[0].normalTexture={index:1};
 const materials=resolveGltfMaterialDescriptors(document,2).materials,view={} as GPUTextureView,sampler={} as GPUSampler;
 const base=new Map([[0,{view,sampler}]]);
 const binding={textureIndex:1,texCoord:0,colorSpace:'linear',texture:{view,sampler}};
 const pbr=[{sourceMaterialIndex:0,metallicRoughness:{metallicChannel:'b',binding},normal:{channels:'rgb',coordinateSpace:'tangent',binding}}] as any;
 assert.throws(()=>prepareWorldGiMaterialBatches([0],materials,document,base),/unsupported/);
 const accepted=prepareWorldGiMaterialBatches([0],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:pbr});
 assert.equal(accepted[0]!.normalMapIgnored,true);
 const missing=[{...pbr[0],normal:null}];
 assert.throws(()=>prepareWorldGiMaterialBatches([0],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:missing}),/normal texture binding unavailable/);
 const wrong=[{...pbr[0],normal:{...pbr[0].normal,binding:{...binding,colorSpace:'srgb'}}}];
 assert.throws(()=>prepareWorldGiMaterialBatches([0],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:wrong}),/normal texture binding unavailable/);
 const unknown=structuredClone(document);unknown.materials[0].normalTexture.extensions={OTHER:{}};
 assert.throws(()=>prepareWorldGiMaterialBatches([0],materials,unknown,base,{diagnosticMetallic:true,pbrTextureSets:pbr}),/extension/);
 document.extensionsUsed=['KHR_texture_transform'];document.materials[0].normalTexture.extensions={KHR_texture_transform:{offset:[.2,0]}};
 const transformed=resolveGltfMaterialDescriptors(document,2,{textureTransformHandling:'external'}).materials;
 assert.throws(()=>prepareWorldGiMaterialBatches([0],transformed,document,base,{diagnosticMetallic:true,pbrTextureSets:pbr}),/normal texture requires/);
 assert.equal(prepareWorldGiMaterialBatches([0],transformed,document,base,{diagnosticMetallic:true,pbrTextureSets:pbr,normalTransformSupported:true})[0]!.normalMapIgnored,true);
});

test('diagnostic metallic opt-in uses scene-owned linear MR and white fallback without widening default gate',()=>{
 const document=parseGLB(publicSparseMultiMrFixture(new Uint8Array([1,2,3,4]),new Uint8Array([5,6,7,8]),{receiverMetallic:0,donorMetallic:1})).json;
 const materials=resolveGltfMaterialDescriptors(document,2).materials;
 const baseView={} as GPUTextureView,mrView={} as GPUTextureView,sampler={} as GPUSampler;
 const base=new Map([[0,{view:baseView,sampler}]]);
 const set=(id:number)=>({sourceMaterialIndex:id,metallicRoughness:{metallicChannel:'b',binding:{textureIndex:1,texCoord:0,colorSpace:'linear',texture:{view:mrView,sampler}}}} as any);
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,document,base),/unsupported/);
 const selected=prepareWorldGiMaterialBatches([0,1],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:[set(0),set(1)]});
 assert.equal(selected[1]!.metallicTexture?.view,mrView);assert.equal(selected[1]!.metallicTexture?.colorSpace,'linear');
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:[set(0)]}),/binding unavailable/);
 const wrong=set(1);wrong.metallicRoughness.binding.textureIndex=7;
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:[set(0),wrong]}),/binding unavailable/);
 const srgb=set(1);srgb.metallicRoughness.binding.colorSpace='srgb';
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,document,base,{diagnosticMetallic:true,pbrTextureSets:[set(0),srgb]}),/binding unavailable/);
 const fallback={...materials[1]!,textures:{...materials[1]!.textures,metallicRoughness:null}};
 const withFallback=prepareWorldGiMaterialBatches([1],[materials[0]!,fallback],document,base,{diagnosticMetallic:true,pbrTextureSets:[]});
 assert.equal(withFallback[0]!.metallicTexture,null);
 const unknown=structuredClone(document) as any;unknown.materials[1].pbrMetallicRoughness.metallicRoughnessTexture.extensions={OTHER:{}};
 assert.throws(()=>prepareWorldGiMaterialBatches([0,1],materials,unknown,base,{diagnosticMetallic:true,pbrTextureSets:[set(0),set(1)]}),/extension/);
 const uv1={...materials[1]!,textures:{...materials[1]!.textures,metallicRoughness:{...materials[1]!.textures.metallicRoughness!,texCoord:1}}};
 assert.throws(()=>prepareWorldGiMaterialBatches([1],[materials[0]!,uv1],document,base,{diagnosticMetallic:true,pbrTextureSets:[set(1)]}),/UV0/);
});

