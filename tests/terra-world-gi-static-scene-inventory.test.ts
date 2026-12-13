import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {inspectWorldGiStaticSceneInventory} from '../src/terra/gi/world/world-gi-static-scene-inventory.ts';
import {createWorldGiResourceLedger} from '../src/terra/gi/world/world-gi-resource-ledger.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';

test('known scene resources deduplicate wrapper identities and account overlap under leases',()=>{
 const parsed=parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),undefined,{textureHandling:'external'});
 const texture={width:4,height:4,depthOrArrayLayers:1,mipLevelCount:1,sampleCount:1,dimension:'2d',format:'rgba8unorm',usage:4};
 const wrapper={texture,format:'rgba8unorm',mipLevelCount:1,view:{},sampler:{},destroy(){}};
 const buffer={size:100,usage:4};
 const input={parsed,buffers:[buffer,buffer],textures:[wrapper],pbrTextureSets:[{byteSize:64,metallicRoughness:{binding:{texture:wrapper}},normal:{binding:{texture:wrapper}},occlusion:null}],
  gpuEstimateBytes:200,maxEntries:100,typedLimits:{maxPrimitives:10,maxNodes:10,maxMaterials:10,maxAttributes:100,maxBytes:1000000},isCurrent:()=>true} as any;
 const result=inspectWorldGiStaticSceneInventory(input);
 assert.equal(result.charge.gpuBufferBytes,100);assert.equal(result.charge.gpuTextureBytes,64);
 assert.equal(result.knownGpuBytes,164);assert.equal(result.missing.length,5);
 const ledger=createWorldGiResourceLedger(10_000_000),a=ledger.reserve({},result.charge,'active','active'),b=ledger.reserve({},result.charge,'candidate');
 a.setPhase('retired');b.setPhase('active');assert.equal(ledger.snapshot().ownerCount,2);assert.equal(ledger.snapshot().totalBytes,2*(result.charge.cpuBytes+164));
 a.release();assert.equal(ledger.snapshot().ownerCount,1);b.release();assert.equal(ledger.snapshot().totalBytes,0);
 assert.throws(()=>inspectWorldGiStaticSceneInventory({...input,textures:[{...wrapper,mipLevelCount:2}]}),/wrapper/);
 assert.throws(()=>inspectWorldGiStaticSceneInventory({...input,maxEntries:2}),/inventory/);
 assert.throws(()=>inspectWorldGiStaticSceneInventory({...input,isCurrent:()=>false}),{name:'AbortError'});
});
