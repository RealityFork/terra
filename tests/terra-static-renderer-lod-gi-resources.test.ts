import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraStaticLodGiResources, createTerraStaticCompactLodGiResources } from '../src/terra/renderer/static/static-renderer-lod-gi-resources.ts';
import type { TerraPatchGiLodReducedGeometry } from '../src/terra/gi/patch/patch-gi-lod-geometry.ts';

function mock() {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable:true, value:{ COPY_DST:8, VERTEX:32, INDEX:16, STORAGE:128 } });
  const buffers: Array<GPUBuffer & {destroyCount:number}> = [];
  const device = {
    limits:{maxBufferSize:4096,maxStorageBufferBindingSize:4096}, pushErrorScope(){}, async popErrorScope(){return null;},
    createBuffer(desc:GPUBufferDescriptor) {
      const buffer={size:desc.size, usage:desc.usage, label:desc.label ?? '', destroyCount:0,
        destroy(){this.destroyCount++;}} as unknown as GPUBuffer & {destroyCount:number};
      buffers.push(buffer); return buffer;
    }, queue:{writeBuffer(){}},
  } as unknown as GPUDevice;
  return {device,buffers};
}
function geometry(): TerraPatchGiLodReducedGeometry {
  return { draws:[{sourceDrawIndex:0,levelIndex:1,firstSampleIndex:2,triangleCount:1,
    vertices:new Float32Array(48),indices:new Uint32Array([0,1,2]),patchIndices:new Uint32Array([2,2,2])}],
    surfaceSamples:[{position:[0,0,0],normal:[0,0,1]}], totalSampleCount:3,gpuBytes:216,logicalBytes:600 };
}
test('compact GI owner checks storage/budget and retires all level buffers after fence',async()=>{
 const m=mock();
 const level=(levelIndex:number,bases:number[])=>({groupIndex:0,levelIndex,vertices:new Float32Array(48),indices:new Uint32Array([0,1,2]),
  localFaceIds:new Uint32Array([0,0,0]),bases:new Uint32Array(bases),indexCount:3});
 const mapping={levels:[level(0,[1,0]),level(1,[3,2])],totalSampleCount:4,gpuBytes:448,logicalBytes:1};
 await assert.rejects(createTerraStaticCompactLodGiResources(m.device,mapping,{maxBytes:447,isCurrent:()=>true,waitForRetirement:async()=>{}}),/budget/);
 assert.equal(m.buffers.length,0);
 const bad={...mapping,levels:[level(0,[1,0]),level(1,[1,2])]};
 await assert.rejects(createTerraStaticCompactLodGiResources(m.device,bad,{maxBytes:448,isCurrent:()=>true,waitForRetirement:async()=>{}}),/overlap/);
 let release!:()=>void;
 const result=await createTerraStaticCompactLodGiResources(m.device,mapping,{maxBytes:448,isCurrent:()=>true,
  waitForRetirement:()=>new Promise<void>(resolve=>{release=resolve;})});
 assert.equal(result.levels.length,2);assert.equal(m.buffers.length,8);assert.equal(result.gpuBytes,448);
 assert.equal(result.levels[0]!.bases.usage,136);
 const pending=result.dispose();assert.ok(m.buffers.every(b=>b.destroyCount===0));
 release();await pending;await result.dispose();assert.ok(m.buffers.every(b=>b.destroyCount===1));
});
test('compact GI deferred GPU error waits for retirement and destroys each candidate once',async()=>{
 const m=mock(),device=m.device as GPUDevice & {popErrorScope:()=>Promise<GPUError|null>};
 const mapping={levels:[{groupIndex:0,levelIndex:0,vertices:new Float32Array(48),indices:new Uint32Array([0,1,2]),
  localFaceIds:new Uint32Array([0,0,0]),bases:new Uint32Array([0]),indexCount:3}],totalSampleCount:1,gpuBytes:220,logicalBytes:1};
 let calls=0,release!:()=>void;
 device.popErrorScope=async()=>++calls===1?({message:'injected validation'} as GPUError):null;
 const pending=createTerraStaticCompactLodGiResources(device,mapping,{maxBytes:220,isCurrent:()=>true,
  waitForRetirement:()=>new Promise<void>(resolve=>{release=resolve;})});
 await new Promise<void>(resolve=>setImmediate(resolve));assert.equal(m.buffers.length,4);assert.ok(m.buffers.every(b=>b.destroyCount===0));
 release();await assert.rejects(pending,/injected validation/);assert.ok(m.buffers.every(b=>b.destroyCount===1));
});

test('compact GI upload stale after allocation waits retirement before destroying',async()=>{
 const m=mock(),mapping={levels:[{groupIndex:0,levelIndex:0,vertices:new Float32Array(48),indices:new Uint32Array([0,1,2]),
  localFaceIds:new Uint32Array([0,0,0]),bases:new Uint32Array([0]),indexCount:3}],totalSampleCount:1,gpuBytes:220,logicalBytes:1};
 let currentCalls=0,release!:()=>void;
 const pending=createTerraStaticCompactLodGiResources(m.device,mapping,{maxBytes:220,isCurrent:()=>++currentCalls===1,
  waitForRetirement:()=>new Promise<void>(resolve=>{release=resolve;})});
 await new Promise<void>(resolve=>setImmediate(resolve));assert.equal(m.buffers.length,4);assert.ok(m.buffers.every(b=>b.destroyCount===0));
 release();await assert.rejects(pending,/stale/);assert.ok(m.buffers.every(b=>b.destroyCount===1));
});

test('reduced GI resources honor cap and fence retirement', async () => {
  const m=mock(), input=geometry();
  await assert.rejects(createTerraStaticLodGiResources(m.device,input,{maxBytes:215,isCurrent:()=>true,waitForRetirement:async()=>{}}),/budget/i);
  assert.equal(m.buffers.length,0);
  let release!:()=>void;
  const resources=await createTerraStaticLodGiResources(m.device,input,{maxBytes:216,isCurrent:()=>true,
    waitForRetirement:()=>new Promise<void>(resolve=>{release=resolve;})});
  assert.equal(resources.draws.length,1); assert.equal(resources.gpuBytes,216); assert.equal(m.buffers.length,3);
  const retirement=resources.dispose();
  assert.ok(m.buffers.every(buffer=>buffer.destroyCount===0));
  release(); await retirement; await resources.dispose();
  assert.ok(m.buffers.every(buffer=>buffer.destroyCount===1));
});
test('stale reduced GI upload retires allocated buffers before rejecting', async () => {
  const m=mock(); let calls=0, release!:()=>void;
  const pending=createTerraStaticLodGiResources(m.device,geometry(),{maxBytes:216,isCurrent:()=>++calls===1,
    waitForRetirement:()=>new Promise<void>(resolve=>{release=resolve;})});
  await new Promise<void>(resolve=>setImmediate(resolve));
  assert.equal(m.buffers.length,3); assert.ok(m.buffers.every(buffer=>buffer.destroyCount===0));
  release(); await assert.rejects(pending,/stale/i);
  assert.ok(m.buffers.every(buffer=>buffer.destroyCount===1));
});
