import {SCREEN_DIFFUSE_SOURCE_WGSL} from '../src/terra/gi/screen/screen-diffuse-source.ts';
import {SCREEN_DIFFUSE_TRACE_WGSL} from '../src/terra/gi/screen/screen-diffuse-trace.ts';

const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLPreElement>('#result')!;
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const check=(ok:boolean,message:string)=>{if(!ok)throw Error(message);};
const close=(a:number,b:number,tolerance=.005)=>Math.abs(a-b)<=tolerance;
button.onclick=async()=>{
 button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';
 let device:GPUDevice|undefined;const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];const pending=new Set<Promise<unknown>>();
 let submitted=false,retired=false;
 const tracked=<T>(p:Promise<T>)=>{pending.add(p);void p.finally(()=>pending.delete(p)).catch(()=>{});return p;};
 const wait=async<T>(p:Promise<T>,label:string):Promise<T>=>{
  let timer:ReturnType<typeof setTimeout>|undefined;
  try{return await Promise.race([tracked(p),new Promise<never>((_,reject)=>{timer=setTimeout(()=>reject(Error(label+' timeout')),30000);})]);}
  finally{if(timer!==undefined)clearTimeout(timer);}
 };
 try{
  const adapter=await wait(navigator.gpu.requestAdapter(),'adapter');check(!!adapter,'WebGPU adapter unavailable');
  const opening=adapter!.requestDevice();void opening.then(d=>{if(retired)d.destroy();},()=>{});
  device=await wait(opening,'device');const d=device;d.pushErrorScope('validation');
  const makeBuffer=(values:Float32Array,usage:GPUBufferUsageFlags)=>{const b=d.createBuffer({size:values.byteLength,usage,mappedAtCreation:true});new Float32Array(b.getMappedRange()).set(values);b.unmap();buffers.push(b);return b;};
  const vp=identity.slice();vp[14]=1.5;
  const camera=makeBuffer(new Float32Array([...vp,...identity,0,0,0,1]),GPUBufferUsage.UNIFORM);
  const material=makeBuffer(new Float32Array([.8,.4,.2,1]),GPUBufferUsage.UNIFORM);
  const model=makeBuffer(new Float32Array([...identity,...identity,1,0,0,0]),GPUBufferUsage.UNIFORM);
  const verts=makeBuffer(new Float32Array([-1,-1,-1,0,0,1, 1,-1,-1,0,0,1, 0,1,-1,0,0,1]),GPUBufferUsage.VERTEX);
  const lights=[[0,0,1,0,8,8,8,0],[0,0,1,0,0,0,0,0],[0,0,-1,0,8,8,8,0]].map(x=>makeBuffer(new Float32Array(x),GPUBufferUsage.UNIFORM));
  const shader=d.createShaderModule({code:SCREEN_DIFFUSE_SOURCE_WGSL});
  const info=await wait(shader.getCompilationInfo(),'compile');check(!info.messages.some(m=>m.type==='error'),info.messages.map(m=>m.message).join('; '));
  const pipeline=d.createRenderPipeline({layout:'auto',vertex:{module:shader,entryPoint:'terraScreenSourceVertex',buffers:[{arrayStride:24,attributes:[{shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'}]}]},fragment:{module:shader,entryPoint:'terraScreenSourceFragment',targets:[{format:'rgba16float'},{format:'rgba16float'}]},primitive:{topology:'triangle-list',cullMode:'back'},depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'}});
  const bind=(i:number,b:GPUBuffer)=>d.createBindGroup({layout:pipeline.getBindGroupLayout(i),entries:[{binding:0,resource:{buffer:b}}]});
  const fixed=[bind(0,camera),bind(1,material),bind(2,model)],lightGroups=lights.map(b=>bind(3,b));
  const makeTexture=(format:GPUTextureFormat)=>{const t=d.createTexture({size:[16,16],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});textures.push(t);return t;};
  const normal=makeTexture('rgba16float'),radiance=makeTexture('rgba16float'),depth=makeTexture('depth32float');
  const probe=d.createShaderModule({code:SCREEN_DIFFUSE_TRACE_WGSL+`
@group(0) @binding(0) var depthTex:texture_depth_2d;
@group(0) @binding(1) var normals:texture_2d<f32>;
@group(0) @binding(2) var radiance:texture_2d<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn main(){
 let c=vec2<i32>(8,8);let b=vec2<i32>(0,0);
 output[0]=textureLoad(normals,c,0);output[1]=textureLoad(radiance,c,0);
 output[2]=vec4<f32>(textureLoad(depthTex,c,0),textureLoad(depthTex,b,0),textureLoad(normals,b,0).w,textureLoad(radiance,b,0).w);
 var projection=mat4x4<f32>();projection[0]=vec4<f32>(1,0,0,0);projection[1]=vec4<f32>(0,1,0,0);projection[2]=vec4<f32>(0,0,1,0);projection[3]=vec4<f32>(0,0,1.5,1);
 var inverse=projection;inverse[3]=vec4<f32>(0,0,-1.5,1);
 let params=TerraScreenTraceParams(projection,inverse,.25,.1,8u,0u);
 output[3]=terraTraceScreenDiffuse(depthTex,normals,radiance,params,vec3<f32>(0,0,-.5),vec3<f32>(0,0,-1));
 output[4]=terraTraceScreenDiffuse(depthTex,normals,radiance,params,vec3<f32>(0,0,-.5),vec3<f32>(1,0,0));
}`});
  const compute=d.createComputePipeline({layout:'auto',compute:{module:probe,entryPoint:'main'}});
  const readbacks:GPUBuffer[]=[];const encoder=d.createCommandEncoder();
  for(let i=0;i<3;i++){
   const storage=d.createBuffer({size:80,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:80,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(storage,read);readbacks.push(read);
   const pass=encoder.beginRenderPass({colorAttachments:[normal,radiance].map(t=>({view:t.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear' as const,storeOp:'store' as const})),depthStencilAttachment:{view:depth.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
   pass.setPipeline(pipeline);fixed.forEach((g,j)=>pass.setBindGroup(j,g));pass.setBindGroup(3,lightGroups[i]!);pass.setVertexBuffer(0,verts);pass.draw(3);pass.end();
   const group=d.createBindGroup({layout:compute.getBindGroupLayout(0),entries:[{binding:0,resource:depth.createView()},{binding:1,resource:normal.createView()},{binding:2,resource:radiance.createView()},{binding:3,resource:{buffer:storage}}]});
   const cp=encoder.beginComputePass();cp.setPipeline(compute);cp.setBindGroup(0,group);cp.dispatchWorkgroups(1);cp.end();encoder.copyBufferToBuffer(storage,0,read,0,80);
  }
  d.queue.submit([encoder.finish()]);submitted=true;
  await wait(d.queue.onSubmittedWorkDone(),'fence');
  const errors=await wait(d.popErrorScope(),'validation scope');check(!errors,errors?.message??'GPU validation error');
  const values:number[][]=[];
  for(const b of readbacks){await wait(b.mapAsync(GPUMapMode.READ),'readback');values.push([...new Float32Array(b.getMappedRange().slice(0))]);b.unmap();}
  for(const v of values){check(close(v[2]!,1)&&close(v[3]!,1),'normal incorrect');check(close(v[8]!,.5)&&close(v[9]!,1)&&v[10]===0&&v[11]===0,'depth/background incorrect');}
  const expected=[.8,.4,.2].map(x=>.96*x*8/Math.PI);
  check(expected.every((x,i)=>close(values[0]![4+i]!,x)), 'linear diffuse mismatch '+values[0]!.slice(4,7));
  check(values[0]![4]!>1,'HDR unexpectedly clamped');check(values.slice(1).every(v=>v.slice(4,7).every(x=>x===0)),'off/back light nonzero');
  for(const v of values){check(v[15]===1&&v.slice(12,15).every((x,i)=>close(x,v[4+i]!)),'trace failed to sample actual source');check(v.slice(16,20).every(x=>x===0),'screen miss did not remain unavailable');}
  result.dataset.state='pass';result.textContent=JSON.stringify({state:'PASS',on:values[0]!.slice(4,7),off:values[1]!.slice(4,7),back:values[2]!.slice(4,7),depth:values[0]!.slice(8,10),trace:values.map(v=>v.slice(12,16)),miss:values[0]!.slice(16,20),scope:'unshadowed factor-only diagnostic source and screen trace; no world fallback or visibility'},null,2);
 }catch(e){result.dataset.state='fail';result.textContent='FAIL '+String(e);}
 finally{
  retired=true;
  if(device){
   await Promise.allSettled([...pending]);
   if(submitted){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>{});}}
   buffers.forEach(b=>b.destroy());textures.forEach(t=>t.destroy());device.destroy();
  }else await Promise.allSettled([...pending]);
  button.disabled=false;
 }
};
