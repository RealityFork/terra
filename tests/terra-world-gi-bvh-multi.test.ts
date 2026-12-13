import test from 'node:test';
import assert from 'node:assert/strict';
import {planWorldGiTriangleRanges} from '../src/terra/gi/world/geometry/world-gi-bvh-ranges.ts';
import {validateWorldGiMultiRangeManifest,type WorldGiGpuRange} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const source=()=>({geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:false,
 positions:new Float32Array([0,0,0,1,0,0,0,1,0,0,0,-1,1,0,-1,0,1,-1]),indices:new Uint32Array([0,1,2,3,4,5])}],
 instances:[{instanceId:11,geometryId:5,model:id(),inverseModel:id()}],excludedBlendDraws:0,maskDraws:0});
const limits={maxBytes:100000,maxTriangles:1,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1};
const plan=()=>planWorldGiTriangleRanges(source(),{limits,maxPackedBytes:100000,maxBufferBytes:100000,maxRanges:4});
function gpuEntries(p:ReturnType<typeof plan>):WorldGiGpuRange[]{
 const buffer={size:256,usage:0x80} as GPUBuffer;
 return p.ranges.map(r=>({rangeId:r.rangeId,firstTriangle:r.firstTriangle,triangleCount:r.triangleCount,geometryId:r.geometry.geometryId,
 primitiveId:r.geometry.primitiveId,tlasRoot:0,buffers:Array(7).fill(buffer)}));
}
test('manifest accepts reordered complete ranges, rejects missing and duplicate identities',()=>{
 const p=plan(),entries=gpuEntries(p);assert.equal(entries.length,2);
 assert.doesNotThrow(()=>validateWorldGiMultiRangeManifest(p,[entries[1]!,entries[0]!]));
 assert.throws(()=>validateWorldGiMultiRangeManifest(p,[entries[0]!]),/coverage/);
 assert.throws(()=>validateWorldGiMultiRangeManifest(p,[entries[0]!,entries[0]!]),/duplicate/);
 assert.throws(()=>validateWorldGiMultiRangeManifest({...p,plannedComplete:false},entries),/coverage/);
 assert.throws(()=>validateWorldGiMultiRangeManifest(p,[entries[0]!,{...entries[1]!,firstTriangle:0}]),/range/);
});
