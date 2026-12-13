import { createWorldGiBvhGpuOwner } from '../src/terra/gi/world/geometry/world-gi-bvh-gpu-owner.ts';
import { buildWorldGiBvh } from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import { packWorldGiBvh } from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import { traceWorldGiBruteForce } from './support/terra/world-gi-bvh-oracle.ts';
import { WORLD_GI_BVH_TRAVERSAL_WGSL } from '../src/terra/gi/world/geometry/world-gi-bvh-traversal.ts';

const button=document.querySelector<HTMLButtonElement>('#run')!,output=document.querySelector<HTMLPreElement>('#result')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:ReturnType<typeof createWorldGiBvhGpuOwner>|undefined,status='fail',message='',leases=0,releases=0;const buffers:GPUBuffer[]=[],errors:string[]=[];
 try{
  const model=identity(),inverse=identity();model[0]=-2;model[12]=5;inverse[0]=-.5;inverse[12]=2.5;
  const farther=identity(),fartherInverse=identity();farther[14]=-1;fartherInverse[14]=1;
  const source={geometries:[{geometryId:7,primitiveId:9,materialId:3,doubleSided:false,
   positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices:new Uint32Array([0,1,2,1,3,2])}],
   instances:[{instanceId:4,geometryId:7,model:identity(),inverseModel:identity()},{instanceId:5,geometryId:7,model,inverseModel:inverse},{instanceId:6,geometryId:7,model:farther,inverseModel:fartherInverse}],
   excludedBlendDraws:1,maskDraws:0};
  const limits={maxBytes:100000,maxTriangles:100,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1};
  const snapshot=buildWorldGiBvh(source,limits);
  const cpu=[traceWorldGiBruteForce(snapshot,[.2,.2,1],[0,0,-1],.001,10),traceWorldGiBruteForce(snapshot,[4.6,.2,1],[0,0,-1],.001,10),traceWorldGiBruteForce(snapshot,[.2,.2,1],[0,0,-1],1.5,10)];
  if(!cpu[0]||!cpu[1]||!cpu[2])throw Error('CPU oracle expected two hits');
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter){status='skip';message='WebGPU unavailable';return;}
  device=await adapter.requestDevice();const d=device;d.addEventListener('uncapturederror',event=>errors.push(event.error.message));
  void d.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);},e=>errors.push(String(e)));
  const packed=packWorldGiBvh(snapshot,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
  const privateInput={...source,geometries:source.geometries.map(g=>({...g,positions:g.positions.slice(),indices:g.indices.slice()})),
   instances:source.instances.map(i=>({...i,model:i.model.slice(),inverseModel:i.inverseModel.slice()}))};
  owner=createWorldGiBvhGpuOwner(d,{maxBytes:1000000,sceneReservedBytes:4096,maxPackedBytes:100000,retainSource(){leases++;return{release(){releases++;}};}});
  const gpu=await owner.prepare(privateInput,limits,{sceneGeneration:42,isCurrent:()=>true});
  if(privateInput.geometries[0]!.positions.byteLength!==0||source.geometries[0]!.positions.byteLength===0)throw Error('Worker transfer ownership failure');
  if(gpu.tlasRoot!==packed.tlasRoot||gpu.sceneGeneration!==42)throw Error('Worker GPU snapshot identity mismatch');
  const gpuInputs=[gpu.nodes,gpu.triangleOrder,gpu.instanceOrder,gpu.geometries,gpu.positions,gpu.indices,gpu.instances];
  const shaderCode=[WORLD_GI_BVH_TRAVERSAL_WGSL,/* wgsl */ `
   @group(0) @binding(7) var<storage,read_write> outputValues:array<vec4<f32>>;
   @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3<u32>){
    if(id.x>=6u){return;}
    var origin=vec3<f32>(.2,.2,1.);var minDistance=.001;var direction=vec3<f32>(0.,0.,-1.);var root=${packed.tlasRoot}u;
    if(id.x==1u){origin.x=4.6;}
    if(id.x==2u){origin.x=8.;origin.y=8.;}
    if(id.x==3u){root=0xffffffffu;}
    if(id.x==4u){minDistance=1.5;}
    if(id.x==5u){origin.x=8.;direction.x=1e-9;}
    let hit=terraTraceWorldBvh(origin,direction,minDistance,10.,root);
    outputValues[id.x*3u]=vec4<f32>(f32(hit.status),hit.distance,f32(hit.instanceId),f32(hit.triangleId));
    outputValues[id.x*3u+1u]=vec4<f32>(hit.barycentric,f32(hit.materialId));
    outputValues[id.x*3u+2u]=vec4<f32>(hit.normal,f32(hit.primitiveId));
   }
   @compute @workgroup_size(1) fn cycle(){
    let hit=terraTraceWorldBvh(vec3<f32>(.2,.2,1.),vec3<f32>(0.,0.,-1.),.001,10.,${packed.tlasRoot}u);
    outputValues[18]=vec4<f32>(f32(hit.status),0.,0.,0.);
   }`].join('\n');
  d.pushErrorScope('validation');const shader=d.createShaderModule({label:'Terra indexed BVH numerical oracle',code:shaderCode});
  const info=await shader.getCompilationInfo(),issues=info.messages.filter(message=>message.type==='error');
  if(issues.length)throw Error('WGSL compilation: '+issues.map(value=>value.message).join(' | '));
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
  const target=d.createBuffer({size:336,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});buffers.push(target);
  const read=d.createBuffer({size:336,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(read);
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[...gpuInputs.map((buffer,binding)=>({binding,resource:{buffer}})),{binding:7,resource:{buffer:target}}]});
  const corruptNodes=packed.nodes.slice(0),corruptView=new DataView(corruptNodes);
  corruptView.setUint32(packed.tlasRoot*32+12,packed.tlasRoot,true);corruptView.setUint32(packed.tlasRoot*32+28,packed.tlasRoot,true);
  const corrupt=d.createBuffer({size:corruptNodes.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});
  new Uint8Array(corrupt.getMappedRange()).set(new Uint8Array(corruptNodes));corrupt.unmap();buffers.push(corrupt);
  const cyclePipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'cycle'}});
  const cycleInputs=[corrupt,...gpuInputs.slice(1)];
  const cycleGroup=d.createBindGroup({layout:cyclePipeline.getBindGroupLayout(0),entries:[...cycleInputs.map((buffer,binding)=>({binding,resource:{buffer}})),{binding:7,resource:{buffer:target}}]});
  const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(6);pass.end();
  const cyclePass=encoder.beginComputePass();cyclePass.setPipeline(cyclePipeline);cyclePass.setBindGroup(0,cycleGroup);cyclePass.dispatchWorkgroups(1);cyclePass.end();
  encoder.copyBufferToBuffer(target,0,read,0,336);d.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ);
  const result=new Float32Array(read.getMappedRange().slice(0));read.unmap();const gpuError=await d.popErrorScope();if(gpuError)throw Error(gpuError.message);
  for(let n=0;n<2;n++){
   const expected=cpu[n]!,offset=n*12;
   if(result[offset]!==1||result[offset+2]!==expected.instanceId||result[offset+3]!==expected.triangleId||
      result[offset+7]!==expected.materialId||result[offset+11]!==expected.primitiveId||
      Math.abs(result[offset+1]!-expected.distance)>1e-4||
      expected.barycentric.some((v,i)=>Math.abs(result[offset+4+i]!-v)>1e-4)||
      expected.normal.some((v,i)=>Math.abs(result[offset+8+i]!-v)>1e-4))throw Error('GPU/CPU mismatch '+JSON.stringify({n,expected,actual:Array.from(result.slice(offset,offset+12))}));
  }
  const near=cpu[2]!;
  if(result[48]!==1||result[50]!==near.instanceId||Math.abs(result[49]!-near.distance)>1e-4)throw Error('nearDistance did not select farther surface');
  if(result[24]!==0||result[36]!==2||result[60]!==2||result[72]!==2)throw Error('Expected miss, invalid root, ambiguous direction, and cycle status: '+JSON.stringify(Array.from(result)));
  await d.queue.onSubmittedWorkDone();await new Promise<void>(resolve=>setTimeout(resolve,0));if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({normal:Array.from(result.slice(0,12)),mirrored:Array.from(result.slice(12,24)),miss:result[24],invalid:result[36],nearDistanceInstance:result[50],tinyDirection:result[60],cycle:result[72],
   nodeCount:snapshot.nodeCount,workerTransfer:'private buffers detached; source retained',materialEvaluation:'unavailable',scope:'real worker to GPU on one synthetic two-triangle BLAS, three TLAS instances; no texture radiance or public GI claim'},null,2);
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e)+(errors.length?' GPU: '+errors.join(' | '):'');}
 finally{if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();if(owner)await owner.dispose();if(owner && releases!==leases)throw Error('Source lease not retired');device.destroy();}
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;button.disabled=false;}
})();};

