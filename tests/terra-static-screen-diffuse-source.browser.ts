import {createStaticScreenDiffuseSource} from '../src/terra/renderer/static/static-renderer-screen-diffuse-source.ts';
import {createScreenDiffuseAttachmentOwner} from '../src/terra/gi/screen/screen-diffuse-attachments.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';
import {SCREEN_DIFFUSE_VISIBILITY_WGSL} from '../src/terra/gi/screen/screen-diffuse-visibility.ts';
import {SCREEN_DIFFUSE_TRACE_WGSL} from '../src/terra/gi/screen/screen-diffuse-trace.ts';

const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLPreElement>('#result')!;
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const check=(ok:boolean,message:string)=>{if(!ok)throw Error(message);};
const close=(a:number,b:number,tolerance=.005)=>Math.abs(a-b)<=tolerance;
button.onclick=async()=>{
 button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';
 let device:GPUDevice|undefined,sourceOwner:Awaited<ReturnType<typeof createStaticScreenDiffuseSource>>|undefined,attachmentOwner:ReturnType<typeof createScreenDiffuseAttachmentOwner>|undefined;const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];const pending=new Set<Promise<unknown>>(),late:Promise<unknown>[]=[];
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
  const q=Math.SQRT1_2;
  const materialLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},...[1,3,5,7,9].flatMap(i=>[{binding:i,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const}},{binding:i+1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}}])]});
  const modelLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}}]});
  const fallback=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(fallback);d.queue.writeTexture({texture:fallback},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);submitted=true;
  const sampler=d.createSampler(),materialData=new Float32Array(40);materialData.set([.8,.4,.2,1]);
  const material=d.createBindGroup({layout:materialLayout,entries:[{binding:0,resource:{buffer:makeBuffer(materialData,GPUBufferUsage.UNIFORM)}},...[1,3,5,7,9].flatMap(i=>[{binding:i,resource:fallback.createView()},{binding:i+1,resource:sampler}])]});
  const model=d.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:makeBuffer(new Float32Array([...identity,...identity,1,0,0,0]),GPUBufferUsage.UNIFORM)}}]});
  const vertices=new Float32Array(48);[[-1,-1,-1],[1,-1,-1],[0,1,-1]].forEach((p,i)=>vertices.set([...p,0,0,1,0,0,1,0,0,1,1,1,1,1],i*16));
  const verts=makeBuffer(vertices,GPUBufferUsage.VERTEX);
  const index=d.createBuffer({size:12,usage:GPUBufferUsage.INDEX,mappedAtCreation:true});new Uint32Array(index.getMappedRange()).set([0,1,2]);index.unmap();buffers.push(index);
  const revision=Object.freeze({}),isCurrent=()=>!retired;
  attachmentOwner=createScreenDiffuseAttachmentOwner(d,{maxBytes:16*16*28});
  const attachments=await wait(attachmentOwner.prepare(16,16,revision,isCurrent),'attachments');
  check(attachmentOwner.get(revision)===attachments&&attachmentOwner.get({})===null,'attachment revision identity');
  const openingSource=createStaticScreenDiffuseSource(d,{materialLayout,modelLayout,isCurrent,raceDeviceLoss:p=>p,waitForRetirement:async()=>{try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>undefined);}}});
  const lateSource=openingSource.then(async owner=>{if(retired)await owner.dispose();},()=>undefined);late.push(lateSource);
  sourceOwner=await wait(openingSource,'source owner');
  const inv=identity.slice();inv[14]=-1.5;
  const frame={width:16,height:16,view:identity,inverseView:identity,projection:vp,inverseProjection:inv,viewProjection:vp};
  const {normal,source:radiance,depth,visible}=attachments;
  const build=(shift:number)=>buildWorldGiBvh({geometries:[{geometryId:0,primitiveId:0,materialId:0,doubleSided:false,
   positions:new Float32Array([1+shift,-4,2,1+shift,4,2,6+shift,-4,2]),indices:new Uint32Array([0,1,2])}],
   instances:[{instanceId:0,geometryId:0,model:new Float32Array(identity),inverseModel:new Float32Array(identity)}],excludedBlendDraws:0,maskDraws:0},
   {maxBytes:100000,maxTriangles:16,maxInstances:4,maxNodeBufferBytes:100000,leafSize:1});
  const clearScene=build(2.5),blockedScene=build(0);
  check(!traceWorldGiBruteForce(clearScene,[0,0,-1],[q,0,q],.001,10),'clear oracle hit');
  check(!!traceWorldGiBruteForce(blockedScene,[0,0,-1],[q,0,q],.001,10),'blocked oracle missed');
  const pack=(scene:ReturnType<typeof buildWorldGiBvh>)=>{const data=packWorldGiBvh(scene,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
   const input=[data.nodes,data.triangleOrder,data.instanceOrder,data.geometries,data.positions,data.indices,data.instances].map(a=>{const b=d.createBuffer({size:a.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(a));b.unmap();buffers.push(b);return b;});return {input,root:data.tlasRoot};};
  const clear=pack(clearScene),blocked=pack(blockedScene);
  const visibilityShader=d.createShaderModule({code:SCREEN_DIFFUSE_VISIBILITY_WGSL});
  const visibilityInfo=await wait(visibilityShader.getCompilationInfo(),'visibility compile');check(!visibilityInfo.messages.some(m=>m.type==='error'),visibilityInfo.messages.map(m=>m.message).join('; '));
  const visibility=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module:visibilityShader,entryPoint:'terraScreenVisibility'}}),'visibility pipeline');
  const inputs=(packed:typeof clear)=>d.createBindGroup({layout:visibility.getBindGroupLayout(0),entries:packed.input.map((b,binding)=>({binding,resource:{buffer:b}}))});
  const groups=[inputs(clear),inputs(blocked)];
  const parameters=(root:number)=>{const data=new ArrayBuffer(176),floats=new Float32Array(data),uints=new Uint32Array(data);const inv=identity.slice();inv[14]=-1.5;floats.set(inv);floats.set(identity,16);floats.set([q,0,q,0],32);floats.set([.001,10,0,0],36);uints[40]=root;return makeBuffer(new Float32Array(data),GPUBufferUsage.UNIFORM);};
  const params=[parameters(clear.root),parameters(blocked.root),parameters(0xffffffff),parameters(clear.root)];
  const visibilityGroups=params.map(b=>d.createBindGroup({layout:visibility.getBindGroupLayout(1),entries:[{binding:0,resource:depth},{binding:1,resource:normal},{binding:2,resource:radiance},{binding:3,resource:visible},{binding:4,resource:{buffer:b}}]}));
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
  const readbacks:GPUBuffer[]=[];
  for(let i=0;i<4;i++){
   const storage=d.createBuffer({size:80,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:80,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(storage,read);readbacks.push(read);
   const encoder=d.createCommandEncoder();
   const token=sourceOwner!.encode(encoder,attachments,revision,frame,[q,0,q],i===3?[0,0,0]:[8,8,8],[{vertex:verts,index,indexCount:3,material,model,mirrored:false}]);
   const visibilityPass=encoder.beginComputePass();visibilityPass.setPipeline(visibility);visibilityPass.setBindGroup(0,groups[i===1?1:0]!);visibilityPass.setBindGroup(1,visibilityGroups[i]!);visibilityPass.dispatchWorkgroups(2,2);visibilityPass.end();
   const group=d.createBindGroup({layout:compute.getBindGroupLayout(0),entries:[{binding:0,resource:depth},{binding:1,resource:normal},{binding:2,resource:visible},{binding:3,resource:{buffer:storage}}]});
   const cp=encoder.beginComputePass();cp.setPipeline(compute);cp.setBindGroup(0,group);cp.dispatchWorkgroups(1);cp.end();encoder.copyBufferToBuffer(storage,0,read,0,80);
   try{d.queue.submit([encoder.finish()]);token.submitted();submitted=true;}catch(error){token.cancel();throw error;}
  }
  await wait(d.queue.onSubmittedWorkDone(),'fence');
  const errors=await wait(d.popErrorScope(),'validation scope');check(!errors,errors?.message??'GPU validation error');
  const values:number[][]=[];
  for(const b of readbacks){await wait(b.mapAsync(GPUMapMode.READ),'readback');values.push([...new Float32Array(b.getMappedRange().slice(0))]);b.unmap();}
  for(const v of values){check(close(v[2]!,1)&&close(v[3]!,1),'normal incorrect');check(close(v[8]!,.5)&&close(v[9]!,1)&&v[10]===0&&v[11]===0,'depth/background incorrect');}
  const expected=[.8,.4,.2].map(x=>x*8*q/Math.PI);
  check(expected.every((x,i)=>close(values[0]![4+i]!,x)),'clear linear diffuse mismatch '+values[0]!.slice(4,7));
  check(values[0]![7]===1&&values[0]![15]===1,'clear visibility/trace missing');
  check(values[1]!.slice(4,7).every(x=>x===0)&&values[1]![7]===1&&values[1]![15]===1,'blocker was not observed');
  check(values[2]!.slice(4,8).every(x=>x===0)&&values[2]!.slice(12,16).every(x=>x===0),'invalid BVH did not yield unknown/miss');
  check(values[3]!.slice(4,7).every(x=>x===0)&&values[3]![7]===1&&values[3]![15]===1,'off-light control incorrect');
  check(values.every(v=>v.slice(16,20).every(x=>x===0)),'offscreen trace must miss');
  result.dataset.state='pass';result.textContent=JSON.stringify({state:'PASS',clear:values[0]!.slice(4,8),blocked:values[1]!.slice(4,8),invalid:values[2]!.slice(4,8),off:values[3]!.slice(4,8),traces:values.map(v=>v.slice(12,16)),scope:'production source owner and attachment owner, synthetic single-BVH visibility; no public hybrid'},null,2);
 }catch(e){result.dataset.state='fail';result.textContent='FAIL '+String(e);}
 finally{
  retired=true;
  if(device){
   await Promise.allSettled([...pending]);await Promise.allSettled(late);
   if(submitted){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>{});}}
   if(sourceOwner)await sourceOwner.dispose();if(attachmentOwner)await attachmentOwner.dispose();
   buffers.forEach(b=>b.destroy());textures.forEach(t=>t.destroy());device.destroy();
  }else await Promise.allSettled([...pending]);
  button.disabled=false;
 }
};
