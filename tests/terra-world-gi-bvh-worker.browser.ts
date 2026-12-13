import { buildWorldGiBvh, type WorldGiBvhInput, type WorldGiBvhSnapshot } from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import { buildWorldGiBvhAsync } from '../src/terra/gi/world/geometry/world-gi-bvh-worker.ts';
import { snapshotWorldGiScene, type WorldGiSnapshotReservation } from '../src/terra/gi/world/geometry/world-gi-bvh-scene-snapshot.ts';

const output=document.getElementById('result');if(!output)throw Error('missing result');
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const makeFixture=():WorldGiBvhInput=>{
 const mirror=identity(),inverse=identity();mirror[0]=-2;mirror[12]=5;inverse[0]=-.5;inverse[12]=2.5;
 return {geometries:[
  {geometryId:7,primitiveId:21,materialId:4,doubleSided:true,positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices:new Uint32Array([0,1,2,1,3,2])},
  {geometryId:8,primitiveId:22,materialId:9,doubleSided:false,positions:new Float32Array([0,0,-2,2,0,-2,0,2,-2]),indices:new Uint32Array([0,1,2])}
 ],instances:[
  {instanceId:11,geometryId:7,model:identity(),inverseModel:identity()},
  {instanceId:12,geometryId:7,model:mirror,inverseModel:inverse},
  {instanceId:13,geometryId:8,model:identity(),inverseModel:identity()}
 ],excludedBlendDraws:1,maskDraws:0};
};
const limits={maxBytes:1024*1024,maxTriangles:20,maxInstances:10,maxNodeBufferBytes:1024*1024,maxWorkUnits:100000,leafSize:1};
function assert(ok:unknown,message:string):asserts ok {if(!ok)throw Error(message);}
function sameBytes(a:ArrayBufferView|ArrayBuffer,b:ArrayBufferView|ArrayBuffer):boolean{
 const x=a instanceof ArrayBuffer?new Uint8Array(a):new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
 const y=b instanceof ArrayBuffer?new Uint8Array(b):new Uint8Array(b.buffer,b.byteOffset,b.byteLength);
 return x.length===y.length&&x.every((v,i)=>v===y[i]);
}
function verify(oracle:WorldGiBvhSnapshot,worker:WorldGiBvhSnapshot){
 assert(sameBytes(oracle.nodes,worker.nodes),'node bytes differ');
 assert(sameBytes(oracle.triangleOrder,worker.triangleOrder),'triangle order differs');
 assert(sameBytes(oracle.instanceOrder,worker.instanceOrder),'instance order differs');
 assert(worker.nodeCount===oracle.nodeCount&&worker.tlasRoot===oracle.tlasRoot,'tree metadata differs');
 assert(worker.excludedBlendDraws===1&&worker.geometries.length===2&&worker.instances.length===3,'coverage/instance count differs');
 assert(worker.logicalBytesUpperBound>=worker.nodes.byteLength+worker.triangleOrder.byteLength+worker.instanceOrder.byteLength,'budget smaller than output');
 for(let i=0;i<2;i++){
  const a=oracle.geometries[i]!,b=worker.geometries[i]!;
  assert(a.geometryId===b.geometryId&&a.primitiveId===b.primitiveId&&a.materialId===b.materialId&&a.doubleSided===b.doubleSided,'geometry identity differs');
  assert(a.root===b.root&&a.orderStart===b.orderStart&&a.triangleCount===b.triangleCount,'geometry range differs');
  assert(sameBytes(a.positions,b.positions)&&sameBytes(a.indices,b.indices),'geometry data differs');
 }
 for(let i=0;i<3;i++){
  const a=oracle.instances[i]!,b=worker.instances[i]!;
  assert(a.instanceId===b.instanceId&&a.geometryId===b.geometryId,'instance identity differs');
  assert(sameBytes(a.model,b.model)&&sameBytes(a.inverseModel,b.inverseModel),'instance transforms differ');
 }
 // Independent known source values and original-triangle identity.
 assert(worker.geometries[0]!.positions[4]===1&&worker.geometries[1]!.positions[2]===-2,'known positions changed');
 assert(worker.geometries[0]!.indices.join(',')==='0,1,2,1,3,2','original indices changed');
 assert([...worker.triangleOrder.subarray(0,2)].sort().join(',')==='0,1'&&worker.triangleOrder[2]===0,'original triangle IDs changed');
 assert(worker.instances[1]!.instanceId===12&&worker.instances[1]!.model[0]===-2,'mirrored instance changed');
}
async function run(){
 const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),20000);
 let reservation:WorldGiSnapshotReservation|undefined,reserved=0,released=0;
 try{
  const active=makeFixture(),original=active.geometries[0]!.positions.slice(),oracle=buildWorldGiBvh(active,limits);
  const staged=await snapshotWorldGiScene(active,limits,{isCurrent:()=>true,signal:controller.signal,chunkElements:2,
   reserve:()=>{reserved++;return {release(){released++;}};}});
  reservation=staged.reservation;assert(reserved===1&&released===0,'reservation lifecycle failed');
  const privateSnapshot=staged.input,owned=privateSnapshot.geometries[0]!.positions;
  const result=await buildWorldGiBvhAsync(privateSnapshot,limits,{isCurrent:()=>true,signal:controller.signal});
  assert(staged.plan.workerLogicalBytesUpperBound===result.logicalBytesUpperBound,'worker estimate mismatch');
  assert(owned.byteLength===0,'private worker snapshot was not transferred');
  assert(sameBytes(active.geometries[0]!.positions,original),'active geometry was detached or changed');
  verify(oracle,result);
  const abort=new AbortController(),cancelled=buildWorldGiBvhAsync(makeFixture(),limits,{isCurrent:()=>true,signal:abort.signal});
  abort.abort();let abortName='';try{await cancelled;}catch(error){abortName=(error as Error).name;}assert(abortName==='AbortError','abort did not reject');
  let current=true;const stale=buildWorldGiBvhAsync(makeFixture(),limits,{isCurrent:()=>current,signal:controller.signal});current=false;
  let staleName='';try{await stale;}catch(error){staleName=(error as Error).name;}assert(staleName==='AbortError','stale result was published');
  output!.textContent=JSON.stringify({status:'PASS',realBrowserWorker:true,geometries:2,instances:3,triangles:3,
   excludedBlendDraws:result.excludedBlendDraws,nodeCount:result.nodeCount,nodeBytes:result.nodes.byteLength,
   logicalBudgetBytes:result.logicalBytesUpperBound,privateSnapshotBytes:staged.plan.snapshotInputBytes,reservationCount:reserved,transferDetached:true,activeSourceRetained:true,abort:abortName,stale:staleName,
   scope:'synthetic bounded scene; not Sponza memory, GPU traversal, or world GI validation'},null,2);
 }finally{clearTimeout(timeout);controller.abort();reservation?.release();}
}
void run().catch(error=>{output!.textContent=JSON.stringify({status:'FAIL',message:String(error)});});
