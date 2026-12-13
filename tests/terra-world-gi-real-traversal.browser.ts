import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {WORLD_GI_BVH_TRAVERSAL_WGSL} from '../src/terra/gi/world/geometry/world-gi-bvh-traversal.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
/** Real Sponza range461 triangle4. A distant synthetic triangle enlarges its
 * leaf AABB so the ray reaches the real triangle in this isolated BVH. */
const real=[-9.034539222717285,2.1645092964172363,2.9315097332000732,-9.034543991088867,2.1645092964172363,5.644186973571777,-9.034543991088867,-2.172184944152832,5.644185543060303];
const translation=[1.44625366,13.4524632,.0494467169],observed=[-2.7217769623,3.385308981,-3.3376858234];
const edge=Math.fround(Math.max(real[0]!,real[3]!,real[6]!)+Math.fround(translation[0]!));
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],pending=new Set<Promise<unknown>>(),errors:string[]=[],deadline=performance.now()+30000;
 async function wait<T>(p:Promise<T>,label:string):Promise<T>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;try{
  return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const make=(scale:number)=>{const model=identity(),inverse=identity();model[0]=scale;model.set(translation,12);inverse[0]=1/scale;inverse[12]=-translation[0]!/scale;inverse[13]=-translation[1]!;inverse[14]=-translation[2]!;
   return buildWorldGiBvh({geometries:[{geometryId:348,primitiveId:4,materialId:0,doubleSided:true,
    positions:new Float32Array([...real,-10,100,-10,10,100,-10,0,100,10]),indices:new Uint32Array([0,1,2,3,4,5])}],
    instances:[{instanceId:350,geometryId:348,model,inverseModel:inverse}],excludedBlendDraws:0,maskDraws:0},
    {maxBytes:100000,maxTriangles:2,maxInstances:1,maxNodeBufferBytes:100000,leafSize:2});};
  const snapshots=[make(1),make(2)];
  if(snapshots.some(s=>s.triangleOrder[0]!==0||s.triangleOrder[1]!==1)||snapshots[0]!.tlasRoot!==snapshots[1]!.tlasRoot)throw Error('fixture leaf order/root changed');
  const buffer=(data:ArrayBuffer)=>{const b=d.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();buffers.push(b);return b;};
  const inputs=snapshots.map(snapshot=>{const p=packWorldGiBvh(snapshot,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
   return [p.nodes,p.triangleOrder,p.instanceOrder,p.geometries,p.positions,p.indices,p.instances].map(buffer);});
  const root=snapshots[0]!.tlasRoot,origin=observed.map(Math.fround),boundary=[Math.fround(edge+.000001),origin[1]!,4];
  const hitOrigin=[0,1,2].map(axis=>Math.fround((real[axis]!+real[axis+3]!+real[axis+6]!)/3+translation[axis]!+(axis===0?1:0)));
  const shader=WORLD_GI_BVH_TRAVERSAL_WGSL+'\n'+`
@group(0) @binding(7) var<storage,read_write> results:array<vec4f>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 var origin=vec3f(${origin[0]},${origin[1]},${origin[2]});var ray=vec3f(0,1,0);
 if(id.x==1u){origin=vec3f(${boundary[0]},${boundary[1]},${boundary[2]});}
 if(id.x==2u){origin.z=4;ray.x=bitcast<f32>(1u);}
 if(id.x==3u){origin=vec3f(${hitOrigin[0]},${hitOrigin[1]},${hitOrigin[2]});ray=vec3f(-1,0,0);}
 let hit=terraTraceWorldBvh(origin,ray,.001,20.0,${root}u);results[id.x]=vec4f(f32(hit.status),hit.distance,f32(hit.triangleId),f32(hit.instanceId));
}`;
  d.pushErrorScope('validation');const module=d.createShaderModule({code:shader}),info=await wait(module.getCompilationInfo(),'shader'),issues=info.messages.filter(x=>x.type==='error');
  if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));
  const pipeline=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}}),'pipeline');
  const target=d.createBuffer({size:80,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:80,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(target,read);
  const groups=inputs.map(items=>d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[...items.map((b,binding)=>({binding,resource:{buffer:b}})),{binding:7,resource:{buffer:target}}]}));
  const encoder=d.createCommandEncoder();let pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,groups[0]!);pass.dispatchWorkgroups(4);pass.end();
  // Same real ray with non-translation model, written to a separate output slot.
  const shader2=shader.replace('results[id.x]=','results[id.x+4u]='),module2=d.createShaderModule({code:shader2});
  const info2=await wait(module2.getCompilationInfo(),'scaled shader');if(info2.messages.some(x=>x.type==='error'))throw Error('scaled shader compilation failed');
  const pipeline2=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module:module2,entryPoint:'main'}}),'scaled pipeline');
  const scaled=d.createBindGroup({layout:pipeline2.getBindGroupLayout(0),entries:[...inputs[1]!.map((b,binding)=>({binding,resource:{buffer:b}})),{binding:7,resource:{buffer:target}}]});
  pass=encoder.beginComputePass();pass.setPipeline(pipeline2);pass.setBindGroup(0,scaled);pass.dispatchWorkgroups(1);pass.end();encoder.copyBufferToBuffer(target,0,read,0,80);d.queue.submit([encoder.finish()]);
  await wait(read.mapAsync(GPUMapMode.READ),'readback');const values=Array.from(new Float32Array(read.getMappedRange().slice(0)));read.unmap();
  const gpuError=await wait(d.popErrorScope(),'validation');if(gpuError)throw Error(gpuError.message);
  const actual=[values[0],values[4],values[8],values[12],values[16]];
  if(actual.join(',')!=='0,2,2,1,2'||values[14]!==0||values[15]!==350||Math.abs(values[13]!-1)>.001)throw Error('expected proven miss, real hit and unavailable controls '+JSON.stringify({actual,values,boundary,hitOrigin}));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({actual,scope:'real Sponza triangle plus synthetic AABB filler; production BVH traversal, reconstructed transform; not full Sponza scene'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
