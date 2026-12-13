import test from 'node:test';
import assert from 'node:assert/strict';
import {measureWorldGiSceneResourceInventory} from '../src/terra/gi/world/world-gi-scene-resource-inventory.ts';
import {createWorldGiResourceLedger} from '../src/terra/gi/world/world-gi-resource-ledger.ts';
function fixture(){
 const cpu=new ArrayBuffer(100),gpu={size:200,usage:32} as GPUBuffer;
 const texture={width:8,height:4,depthOrArrayLayers:2,mipLevelCount:4,sampleCount:1,dimension:'2d',format:'rgba8unorm',usage:4} as GPUTexture;
 return {inventoryComplete:true as const,cpuBuffers:[cpu,cpu],gpuBuffers:[gpu,gpu],gpuTextures:[texture,texture],
  cpuOtherUpperBytes:10,decodedImageUpperBytes:300,transientUpperBytes:40,maxEntries:10};
}
test('inventory deduplicates backing identities and counts all mips, layers and explicit overhead',()=>{
 const c=measureWorldGiSceneResourceInventory(fixture());
 assert.deepEqual(c,{cpuBytes:110,gpuBufferBytes:200,gpuTextureBytes:(32+8+2+1)*2*4,decodedImageBytes:300,transientBytes:40});
 const ledger=createWorldGiResourceLedger(1000),lease=ledger.reserve({},c,'explicit scene resource inventory','active');
 assert.equal(ledger.snapshot().totalBytes,994);lease.setPhase('retired');assert.equal(ledger.snapshot().totalBytes,994);
 lease.release();assert.equal(ledger.snapshot().totalBytes,0);
});
test('unknown, incomplete, detached, oversized and unsafe metadata fail closed',()=>{
 const i=fixture();
 assert.throws(()=>measureWorldGiSceneResourceInventory({...i,inventoryComplete:false as true}),/incomplete/);
 assert.throws(()=>measureWorldGiSceneResourceInventory({...i,maxEntries:1}),/incomplete/);
 assert.throws(()=>measureWorldGiSceneResourceInventory({...i,gpuTextures:[{...i.gpuTextures[0],format:'depth24plus'} as GPUTexture]}),/unknown/);
 assert.throws(()=>measureWorldGiSceneResourceInventory({...i,gpuTextures:[{...i.gpuTextures[0],sampleCount:4} as GPUTexture]}),/unknown/);
 assert.throws(()=>measureWorldGiSceneResourceInventory({...i,decodedImageUpperBytes:NaN}),/invalid/);
 const a=new ArrayBuffer(4);structuredClone(a,{transfer:[a]});
 assert.throws(()=>measureWorldGiSceneResourceInventory({...i,cpuBuffers:[a]}),/detached/);
});
