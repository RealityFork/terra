import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {WORLD_GI_BVH_TRAVERSAL_WGSL} from '../src/terra/gi/world/geometry/world-gi-bvh-traversal.ts';
import {exactWorldGiDeterminantSign} from './support/terra/world-gi-determinant-oracle.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
/** Real Sponza range162 triangle178 with p1==p2; a distant synthetic
 * triangle expands the leaf bounds so the captured ray reaches this leaf. */
const real=[-.7716119289398193,-2.1670825481414795,-6.133567810058594,-.7594119310379028,-2.1792826652526855,-6.133567810058594,-.7594119310379028,-2.1792826652526855,-6.133567810058594];
const translation=[2.00932121,2.16936851,-.03623718],observed=[6.05571699,1.134709,6.0760231],direction=[-.17376816,-.558555007,-.81106162];
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],pending=new Set<Promise<unknown>>(),errors:string[]=[],deadline=performance.now()+30000;
 async function wait<T>(p:Promise<T>,label:string):Promise<T>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;try{
  return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const make=(perturb:boolean)=>{const model=identity(),inverse=identity();model.set(translation,12);inverse[12]=-translation[0]!;inverse[13]=-translation[1]!;inverse[14]=-translation[2]!;const points=[...real];if(perturb)points[8]=-6.133568286895752;
   return buildWorldGiBvh({geometries:[{geometryId:133,primitiveId:0,materialId:0,doubleSided:true,
    positions:new Float32Array([...points,-50,-1000,-50,50,-1000,-50,0,-1000,50]),indices:new Uint32Array([0,1,2,3,4,5])}],
    instances:[{instanceId:134,geometryId:133,model,inverseModel:inverse}],excludedBlendDraws:0,maskDraws:0},
    {maxBytes:100000,maxTriangles:2,maxInstances:1,maxNodeBufferBytes:100000,leafSize:2});};
  const localRay=direction.map(Math.fround),p0=real.slice(0,3),p1=real.slice(3,6),p2=real.slice(6,9),near=[p2[0]!,p2[1]!,-6.133568286895752];
  const duplicateSign=exactWorldGiDeterminantSign(p0,p1,p2,localRay),nearSign=exactWorldGiDeterminantSign(p0,p1,near,localRay);
  if(duplicateSign!==0||nearSign===0)throw Error('exact determinant control invalid');
  const snapshots=[make(false),make(true)];
  if(snapshots.some(s=>s.triangleOrder[0]!==0||s.triangleOrder[1]!==1)||snapshots[0]!.tlasRoot!==snapshots[1]!.tlasRoot)throw Error('fixture leaf order/root changed');
  const buffer=(data:ArrayBuffer)=>{const b=d.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();buffers.push(b);return b;};
  const inputs=snapshots.map(snapshot=>{const p=packWorldGiBvh(snapshot,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
   return [p.nodes,p.triangleOrder,p.instanceOrder,p.geometries,p.positions,p.indices,p.instances].map(buffer);});
  const root=snapshots[0]!.tlasRoot,origin=observed.map(Math.fround),ray=direction.map(Math.fround);
  const shader=WORLD_GI_BVH_TRAVERSAL_WGSL+'\n'+`
@group(0) @binding(7) var<storage,read_write> results:array<vec4f>;
@compute @workgroup_size(1) fn main(){
 let hit=terraTraceWorldBvh(vec3f(${origin[0]},${origin[1]},${origin[2]}),vec3f(${ray[0]},${ray[1]},${ray[2]}),.001,20.0,${root}u);
 results[0]=vec4f(f32(hit.status),hit.distance,0,0);
}`;
  d.pushErrorScope('validation');const module=d.createShaderModule({code:shader}),info=await wait(module.getCompilationInfo(),'shader'),issues=info.messages.filter(x=>x.type==='error');
  if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));
  const pipeline=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}}),'pipeline');
  const target=d.createBuffer({size:48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:48,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(target,read);
  const groups=inputs.map(items=>d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[...items.map((b,binding)=>({binding,resource:{buffer:b}})),{binding:7,resource:{buffer:target}}]}));
  const encoder=d.createCommandEncoder();let pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,groups[0]!);pass.dispatchWorkgroups(1);pass.end();
  // Same real ray with a one-ULP vertex change, written to a separate output slot.
  const shader2=shader.replace('results[0]=','results[1]='),module2=d.createShaderModule({code:shader2});
  const info2=await wait(module2.getCompilationInfo(),'perturbed shader');if(info2.messages.some(x=>x.type==='error'))throw Error('perturbed shader compilation failed');
  const pipeline2=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module:module2,entryPoint:'main'}}),'perturbed pipeline');
  const perturbedGroup=d.createBindGroup({layout:pipeline2.getBindGroupLayout(0),entries:[...inputs[1]!.map((b,binding)=>({binding,resource:{buffer:b}})),{binding:7,resource:{buffer:target}}]});
  pass=encoder.beginComputePass();pass.setPipeline(pipeline2);pass.setBindGroup(0,perturbedGroup);pass.dispatchWorkgroups(1);pass.end();
  const duplicateGate=`if(determinant!=0.0 && abs(determinant)<1e-8 &&
        (all(bitcast<vec3<u32>>(p0.xyz)==bitcast<vec3<u32>>(p1.xyz)) ||
         all(bitcast<vec3<u32>>(p0.xyz)==bitcast<vec3<u32>>(p2.xyz)) ||
         all(bitcast<vec3<u32>>(p1.xyz)==bitcast<vec3<u32>>(p2.xyz)))){continue;}`;
  if(shader.split(duplicateGate).length!==2)throw Error('duplicate gate seam changed');
  const oldModule=d.createShaderModule({code:shader.replace(duplicateGate,'').replace('results[0]=','results[2]=')});
  const oldInfo=await wait(oldModule.getCompilationInfo(),'gate-disabled shader');if(oldInfo.messages.some(x=>x.type==='error'))throw Error('gate-disabled shader failed');
  const oldPipeline=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module:oldModule,entryPoint:'main'}}),'gate-disabled pipeline');
  const oldGroup=d.createBindGroup({layout:oldPipeline.getBindGroupLayout(0),entries:[...inputs[0]!.map((b,binding)=>({binding,resource:{buffer:b}})),{binding:7,resource:{buffer:target}}]});
  pass=encoder.beginComputePass();pass.setPipeline(oldPipeline);pass.setBindGroup(0,oldGroup);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(target,0,read,0,48);d.queue.submit([encoder.finish()]);
  await wait(read.mapAsync(GPUMapMode.READ),'readback');const values=Array.from(new Float32Array(read.getMappedRange().slice(0)));read.unmap();
  const gpuError=await wait(d.popErrorScope(),'validation');if(gpuError)throw Error(gpuError.message);
  const actual=[values[0],values[4],values[8]];
  if(actual.join(',')!=='0,2,2')throw Error('identical vertices should miss only with gate; one-ULP and gate-disabled stay unavailable '+JSON.stringify({actual,values}));

  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({actual,duplicateSign,nearSign,scope:'real Sponza duplicate-vertex triangle plus synthetic AABB filler; one-ULP nonidentical control; production BVH traversal, reconstructed transform'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
