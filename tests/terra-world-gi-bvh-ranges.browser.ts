import {planWorldGiTriangleRanges,prepareWorldGiTriangleRanges,worldGiOriginalTriangleId} from '../src/terra/gi/world/geometry/world-gi-bvh-ranges.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
const output=document.querySelector<HTMLPreElement>('#result')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function assert(value:unknown,message:string):asserts value{if(!value)throw Error(message);}
async function run(){
 const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),20000);
 const positions=new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]);
 const indices=new Uint32Array([0,1,2,1,3,2,0,1,2,1,3,2,0,1,2,1,3,2,0,1,2]),before=indices.slice();
 const source={geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:true,positions,indices}],
  instances:[{instanceId:11,geometryId:5,model:identity(),inverseModel:identity()},{instanceId:12,geometryId:5,model:identity(),inverseModel:identity()}],
  excludedBlendDraws:1,maskDraws:0};
 const limits={maxBytes:1_000_000,maxTriangles:2,maxInstances:8,maxNodeBufferBytes:1_000_000,maxWorkUnits:100_000,leafSize:1};
 const plan=planWorldGiTriangleRanges(source,{limits,maxPackedBytes:1_000_000,maxBufferBytes:1_000_000,maxRanges:10});
 let reserved=0,released=0,staged=0,rolled=0;const ranges:Array<{first:number;count:number;packedBytes:number}>=[];
 try{
  assert(plan.plannedComplete&&plan.ranges.length===4,'range plan incomplete');
  await prepareWorldGiTriangleRanges(plan,limits,{isCurrent:()=>true,signal:controller.signal,
   reserve:()=>{reserved++;return {release(){released++;}};},rollback:()=>{rolled++;},
   stage:async(range,snapshot,vertexSourceIndices)=>{
    const g=snapshot.geometries[0]!;
    for(let t=0;t<range.triangleCount;t++){
     const original=worldGiOriginalTriangleId(range,t);
     for(let c=0;c<3;c++){
      const compact=g.indices[t*3+c]!,sourceVertex=vertexSourceIndices[compact]!;
      assert(sourceVertex===indices[original*3+c],'triangle identity differs');
      for(let axis=0;axis<3;axis++)assert(g.positions[compact*4+axis]===positions[sourceVertex*3+axis],'position differs');
     }
    }
    assert(snapshot.instances.map(i=>i.instanceId).join(',')==='11,12','instance identity differs');
    const packed=packWorldGiBvh(snapshot,{maxBytes:1_000_000,maxBufferBytes:1_000_000});
    ranges.push({first:range.firstTriangle,count:range.triangleCount,packedBytes:packed.bytes});staged++;
   }});
  assert(staged===4&&reserved===4&&released===4&&rolled===0,'staging lifecycle differs');
  assert(indices.every((v,i)=>v===before[i])&&positions.byteLength>0,'source changed or detached');
  output.textContent=JSON.stringify({status:'PASS',realBrowserWorkers:staged,ranges,reserved,released,rolled,
   sourceRetained:true,excludedBlendDraws:plan.excludedBlendDraws,
   scope:'CPU snapshots and Worker/packer only; no GPU chunk traversal, global visibility or full Sponza claim'});
 }finally{clearTimeout(timer);controller.abort();}
}
void run().catch(error=>{output.textContent=JSON.stringify({status:'FAIL',message:String(error)});});
