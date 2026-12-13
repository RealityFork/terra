import { WORLD_GI_TRIANGLE_WGSL } from '../src/terra/gi/world/world-gi-triangle.ts';

const button=document.querySelector<HTMLButtonElement>('#run')!,output=document.querySelector<HTMLPreElement>('#result')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],errors:string[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter){status='skip';message='WebGPU unavailable';return;}
  device=await adapter.requestDevice();const d=device;d.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  void d.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);},e=>errors.push(String(e)));
  const code=[WORLD_GI_TRIANGLE_WGSL,/* wgsl */ `
  @group(0) @binding(0) var<storage,read_write> outputValues:array<vec4<f32>>;
  @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
   if(id.x>=5u){return;}
   var tri=TerraWorldTriangle(vec4<f32>(0.,0.,0.,1.),vec4<f32>(1.,0.,0.,1.),vec4<f32>(0.,1.,0.,1.),vec4<u32>(12u,0u,7u,0u));
   var origin=vec3<f32>(.25,.25,1.);var direction=vec3<f32>(0.,0.,-1.);
   if(id.x==1u||id.x==2u||id.x==3u){origin.z=-1.;direction.z=1.;}
   if(id.x==2u){tri.flagsAndIds.y=1u;}
   if(id.x==3u){tri.flagsAndIds.y=2u;}
   if(id.x==4u){origin.x=2.;}
   let hit=terraWorldTriangleHit(origin,direction,tri,.001,10.);
   outputValues[id.x*3u]=vec4<f32>(hit.distance,hit.barycentric);
   outputValues[id.x*3u+1u]=vec4<f32>(hit.normal,f32(hit.valid));
   outputValues[id.x*3u+2u]=vec4<f32>(f32(hit.materialId),f32(hit.primitiveId),0.,0.);
  }`].join('\n');
  d.pushErrorScope('validation');
  const shader=d.createShaderModule({label:'Terra world GI ray triangle oracle',code});
  const info=await shader.getCompilationInfo();const issues=info.messages.filter(m=>m.type==='error');
  if(issues.length)throw Error('WGSL compilation: '+issues.map(v=>v.message).join(' | '));
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
  const out=d.createBuffer({size:240,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});buffers.push(out);
  const read=d.createBuffer({size:240,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(read);
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:out}}]});
  const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(5);pass.end();
  encoder.copyBufferToBuffer(out,0,read,0,240);d.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ);
  const values=new Float32Array(read.getMappedRange().slice(0));read.unmap();const gpuError=await d.popErrorScope();if(gpuError)throw Error(gpuError.message);
  const approx=(actual:number,expected:number)=>Math.abs(actual-expected)<1e-5;
  const hit=Array.from(values.slice(0,12)),expected=[1,.5,.25,.25,0,0,1,1,12,7,0,0];
  if(hit.some((v,i)=>!approx(v,expected[i]!)))throw Error('Front hit mismatch '+JSON.stringify({hit,expected}));
  for(const i of [1,4])if(values[i*12+7]!==0)throw Error('Expected miss '+i);
  for(const i of [2,3])if(values[i*12+7]!==1||!approx(values[i*12+6]!, -1))throw Error('Expected back-facing hit '+i);
  await d.queue.onSubmittedWorkDone();await new Promise<void>(resolve=>setTimeout(resolve,0));if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({hit,doubleSided:Array.from(values.slice(24,36)),mirrored:Array.from(values.slice(36,48)),misses:['backface','outside'],scope:'synthetic world triangle arithmetic only, no BVH/cache/public renderer'},null,2);
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e)+(errors.length?' GPU: '+errors.join(' | '):'');}
 finally{if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();device.destroy();}
 output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;button.disabled=false;}
})();};
