import {createStaticScreenDiffuseSource} from '../src/terra/renderer/static/static-renderer-screen-diffuse-source.ts';
import {createScreenDiffuseAttachmentOwner} from '../src/terra/gi/screen/screen-diffuse-attachments.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';
import {createStaticScreenDiffuseVisibility} from '../src/terra/renderer/static/static-renderer-screen-diffuse-visibility.ts';
import {createStaticWorldGiGpu} from '../src/terra/renderer/static/static-renderer-world-gi-gpu.ts';
import {submitStaticScreenFirstFrame} from '../src/terra/renderer/static/static-renderer-screen-first-frame.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';

const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLPreElement>('#result')!;
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const check=(ok:boolean,message:string)=>{if(!ok)throw Error(message);};
const close=(a:number,b:number,tolerance=.005)=>Math.abs(a-b)<=tolerance;
button.onclick=async()=>{
 button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';
 let device:GPUDevice|undefined,sourceOwner:Awaited<ReturnType<typeof createStaticScreenDiffuseSource>>|undefined,attachmentOwner:ReturnType<typeof createScreenDiffuseAttachmentOwner>|undefined;const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];const pending=new Set<Promise<unknown>>(),late:Promise<unknown>[]=[],visibilityOwners:Array<Awaited<ReturnType<typeof createStaticScreenDiffuseVisibility>>>=[],bounceOwners:Array<Awaited<ReturnType<typeof createStaticWorldGiGpu>>>=[];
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
  let revision=Object.freeze({});const isCurrent=()=>!retired;
  attachmentOwner=createScreenDiffuseAttachmentOwner(d,{maxBytes:16*16*28});
  let attachments=await wait(attachmentOwner.prepare(16,16,revision,isCurrent),'attachments');
  check(attachmentOwner.get(revision)===attachments&&attachmentOwner.get({})===null,'attachment revision identity');
  const openingSource=createStaticScreenDiffuseSource(d,{materialLayout,modelLayout,isCurrent,raceDeviceLoss:p=>p,waitForRetirement:async()=>{try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>undefined);}}});
  const lateSource=openingSource.then(async owner=>{if(retired)await owner.dispose();},()=>undefined);late.push(lateSource);
  sourceOwner=await wait(openingSource,'source owner');
  const inv=identity.slice();inv[14]=-1.5;
  const frame={width:16,height:16,view:identity,inverseView:identity,projection:vp,inverseProjection:inv,viewProjection:vp};
  const {normal,source:radiance,depth,visible}=attachments;
  const build=(shift:number)=>buildWorldGiBvh({geometries:[{geometryId:0,primitiveId:0,materialId:0,doubleSided:false,
   positions:new Float32Array([1+shift,-4,2,1+shift,4,2,6+shift,-4,2]),indices:new Uint32Array([0,1,2])},
   {geometryId:1,primitiveId:1,materialId:0,doubleSided:false,positions:new Float32Array([-1,-1,-1,1,-1,-1,0,1,-1]),indices:new Uint32Array([0,1,2])}],
   instances:[{instanceId:0,geometryId:0,model:new Float32Array(identity),inverseModel:new Float32Array(identity)},{instanceId:1,geometryId:1,model:new Float32Array(identity),inverseModel:new Float32Array(identity)}],excludedBlendDraws:0,maskDraws:0},
   {maxBytes:100000,maxTriangles:16,maxInstances:4,maxNodeBufferBytes:100000,leafSize:1});
  const clearScene=build(2.5),blockedScene=build(0);
  check(!traceWorldGiBruteForce(clearScene,[0,0,-1],[q,0,q],.001,20),'clear oracle hit');
  check(!!traceWorldGiBruteForce(blockedScene,[0,0,-1],[q,0,q],.001,20),'blocked oracle missed');
  const pack=(scene:ReturnType<typeof buildWorldGiBvh>)=>{const data=packWorldGiBvh(scene,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
   const input=[data.nodes,data.triangleOrder,data.instanceOrder,data.geometries,data.positions,data.indices,data.instances].map(a=>{const b=d.createBuffer({size:a.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(a));b.unmap();buffers.push(b);return b;});return {input,root:data.tlasRoot};};
  const clear=pack(clearScene),blocked=pack(blockedScene);
  const toBvh=(packed:typeof clear,root:number)=>({nodes:packed.input[0]!,triangleOrder:packed.input[1]!,instanceOrder:packed.input[2]!,geometries:packed.input[3]!,positions:packed.input[4]!,indices:packed.input[5]!,instances:packed.input[6]!,tlasRoot:root,bytes:packed.input.reduce((sum,x)=>sum+x.size,0),sceneGeneration:1});
  const retire=async()=>{try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>undefined);}};
  for(const [packed,root] of [[clear,clear.root],[blocked,blocked.root],[clear,0xffffffff]] as const){
   const opening=createStaticScreenDiffuseVisibility(d,{bvh:toBvh(packed,root),isCurrent,raceDeviceLoss:p=>p,waitForRetirement:retire});
   const lateOpening=opening.then(async owner=>{if(retired)await owner.dispose();},()=>undefined);late.push(lateOpening);
   visibilityOwners.push(await wait(opening,'visibility owner'));
  }
  const admission=()=>({width:16,height:16,sceneRevision:revision,sourceRevision:revision,bvhRevision:revision,completeOpaqueCoverage:true,
   sceneMin:[-1,-4,-1] as const,sceneMax:[8.5,4,2] as const,epsilon:.001,maxDistance:20});
  const rasterLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage'}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage'}}]});
  const rasterShader=d.createShaderModule({code:`
@group(0) @binding(0) var<storage,read> gi:array<vec4<f32>>;
@vertex fn vertex(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
 let p=array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));return vec4<f32>(p[i],0,1);
}
@fragment fn fragment()->@location(0) vec4<f32>{return vec4<f32>(gi[0].rgb,select(0.0,1.0,abs(gi[0].a-2.0)<0.25));}
`});
  const raster=await wait(d.createRenderPipelineAsync({layout:d.createPipelineLayout({bindGroupLayouts:[rasterLayout]}),vertex:{module:rasterShader,entryPoint:'vertex'},fragment:{module:rasterShader,entryPoint:'fragment',targets:[{format:'rgba8unorm'}]},primitive:{topology:'triangle-list'}}),'raster');
  const output=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});textures.push(output);
  const worldMaterial=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.4,.2,1],metallicFactor:0}}]},0).materials[0]!;
  const readbacks:GPUBuffer[]=[];
  for(let i=0;i<7;i++){
   const ray=i===4?[-4/Math.sqrt(17),0,-1/Math.sqrt(17)]:[0,0,-1];
   const records=new Float32Array([i===4?2:0,0,-.5,0,...ray,0,.5,.5,.5,0,...ray,0,0,0,0,0]);
   const bvh=toBvh(i===1?blocked:clear,(i===5||i===6)?0xffffffff:(i===1?blocked.root:clear.root));
   const opening=createStaticWorldGiGpu(d,{bvh,material:worldMaterial,whiteView:fallback.createView(),whiteSampler:sampler,records,rasterLayout,directBytes:400,screenFirst:true,
    isCurrent,waitForRetirement:retire,raceDeviceLoss:p=>p});
   const lateOpening=opening.then(async owner=>{if(retired)await owner.dispose();},()=>undefined);late.push(lateOpening);
   const bounce=await wait(opening,'bounce owner');bounceOwners.push(bounce);
   const read=d.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);readbacks.push(read);
   const previous=attachments;
   if(i){revision=Object.freeze({});attachments=attachmentOwner!.retag(revision,isCurrent);check(attachments.visible===previous.visible&&attachmentOwner!.get(previous.revision)===null,'retag did not reuse views/invalidate old token');}
   const light=i===3?[0,0,0] as const:[8,8,8] as const;
   submitStaticScreenFirstFrame(d,{attachments,revision,frame,admission:admission(),direction:[q,0,q],irradiance:light,
    draws:[{vertex:verts,index,indexCount:3,material,model,mirrored:false}],packet:new Float32Array(100),trace:{stepLength:.25,thickness:.1,maxSteps:8},
    source:sourceOwner!,visibility:visibilityOwners[i===1?1:i===2||i===5?2:0]!,bounce},
    {attachmentOwner:attachmentOwner!,isCurrent,recordRaster(encoder){
     const pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear',storeOp:'store'}]});
     pass.setPipeline(raster);pass.setBindGroup(0,bounce.rasterGroup);pass.draw(3);pass.end();
     encoder.copyTextureToBuffer({texture:output},{buffer:read,bytesPerRow:256},[1,1]);
    }});submitted=true;
  }
  await wait(d.queue.onSubmittedWorkDone(),'fence');
  const errors=await wait(d.popErrorScope(),'validation scope');check(!errors,errors?.message??'GPU validation error');
  const values:number[][]=[];for(const b of readbacks){await wait(b.mapAsync(GPUMapMode.READ),'readback');values.push([...new Uint8Array(b.getMappedRange().slice(0,4))]);b.unmap();}
  const diagnostics=await wait((async()=>{const end=performance.now()+5000;while(performance.now()<end){
   const snapshots=bounceOwners.map(owner=>owner.diagnostics);
   if(snapshots.every(x=>x.coverage!=='unknown'))return snapshots;
   await new Promise<void>(resolve=>setTimeout(resolve,10));
  }throw Error('sampled branch diagnostics timeout');})(),'branch diagnostics');
  for(const i of [0,1,3,6])check(diagnostics[i]!.coverage==='complete'&&diagnostics[i]!.branchCounts?.screen===1&&diagnostics[i]!.branchCounts?.world===0,'screen branch diagnostics '+JSON.stringify({i,d:diagnostics[i]}));
  for(const i of [2,4])check(diagnostics[i]!.coverage==='complete'&&diagnostics[i]!.branchCounts?.screen===0&&diagnostics[i]!.branchCounts?.world===1,'world branch diagnostics '+JSON.stringify({i,d:diagnostics[i]}));
  check(diagnostics[5]!.coverage==='incomplete'&&diagnostics[5]!.invalidSamples===1&&diagnostics[5]!.branchCounts?.screen===0&&diagnostics[5]!.branchCounts?.world===0,'invalid diagnostics '+JSON.stringify(diagnostics[5]));
  const expected=[.8,.4,.2].map(x=>x*8*q/Math.PI*.5*255);
  for(const i of [0,2,4,6])check(values[i]![3]===0&&expected.every((v,j)=>Math.abs(v-values[i]![j]!)<3),'screen/fallback mismatch '+JSON.stringify({i,pixel:values[i],expected}));
  for(const i of [1,3])check(values[i]!.every(x=>x===0),'blocker/off must be zero '+JSON.stringify({i,pixel:values[i]}));
  check(values[5]![3]===255&&values[5]!.slice(0,3).every(x=>x===0),'invalid world must remain invalid');
  result.dataset.state='pass';result.textContent=JSON.stringify({state:'PASS',values,diagnostics,scope:'internal private-submit orchestration with retagged attachment reuse, synthetic single-BVH; not public hybrid'},null,2);
 }catch(e){result.dataset.state='fail';result.textContent='FAIL '+String(e);}
 finally{
  retired=true;
  if(device){
   await Promise.allSettled([...pending]);await Promise.allSettled(late);
   if(submitted){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>{});}}
   for(const owner of bounceOwners)await owner.dispose();for(const owner of visibilityOwners)await owner.dispose();if(sourceOwner)await sourceOwner.dispose();if(attachmentOwner)await attachmentOwner.dispose();
   buffers.forEach(b=>b.destroy());textures.forEach(t=>t.destroy());device.destroy();
  }else await Promise.allSettled([...pending]);
  button.disabled=false;
 }
};
