import {createStaticTexturedScreenDiffuseSource} from '../src/terra/renderer/static/static-renderer-screen-diffuse-textured-source.ts';
import {createStaticScreenDiffuseFullscreenBounce} from '../src/terra/renderer/static/static-renderer-screen-diffuse-fullscreen-bounce.ts';
import {createScreenDiffuseCompositeOwner} from '../src/terra/gi/screen/screen-diffuse-composite-owner.ts';
const button=document.querySelector<HTMLButtonElement>('#run')!, result=document.querySelector<HTMLPreElement>('#result')!;
const I=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
function check(v:unknown,m:string):asserts v {if(!v)throw Error(m);}
button.onclick=async()=>{
 button.disabled=true;result.textContent='RUNNING';result.dataset.state='running';
 let device:GPUDevice|undefined,src:Awaited<ReturnType<typeof createStaticTexturedScreenDiffuseSource>>|undefined,bounce:Awaited<ReturnType<typeof createStaticScreenDiffuseFullscreenBounce>>|undefined,composite:Awaited<ReturnType<typeof createScreenDiffuseCompositeOwner>>|undefined;
 let submitted=false,retired=false; const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],pending=new Set<Promise<unknown>>(),late:Promise<unknown>[]=[];
 const wait=async<T>(p:Promise<T>,label:string):Promise<T>=>{pending.add(p);void p.finally(()=>pending.delete(p)).catch(()=>{});let timer:ReturnType<typeof setTimeout>|undefined;try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=setTimeout(()=>reject(Error(label+' timeout')),30000);})]);}finally{if(timer!==undefined)clearTimeout(timer);}};
 try {
  const adapter=await wait(navigator.gpu.requestAdapter(),'adapter');check(adapter,'no WebGPU adapter');
  const opening=adapter.requestDevice();void opening.then(d=>{if(retired)d.destroy();},()=>{});device=await wait(opening,'device');const d=device;
  d.pushErrorScope('validation');
  const buf=(values:Float32Array|Uint32Array,usage:GPUBufferUsageFlags)=>{const b=d.createBuffer({size:values.byteLength,usage,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(values.buffer,values.byteOffset,values.byteLength));b.unmap();buffers.push(b);return b;};
  const tex=(format:GPUTextureFormat,usage:GPUTextureUsageFlags,w=16,h=16)=>{const t=d.createTexture({size:[w,h],format,usage});textures.push(t);return t;};
  const rgba=(data:number[],format:GPUTextureFormat)=>{const t=tex(format,GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST,1,1);d.queue.writeTexture({texture:t},new Uint8Array(data),{bytesPerRow:4},[1,1]);submitted=true;return t.createView();};
  const base=rgba([128,64,32,128],'rgba8unorm-srgb'),mr=rgba([255,255,128,255],'rgba8unorm'),emission=rgba([64,128,32,255],'rgba8unorm-srgb'),normalMap=rgba([128,128,255,255],'rgba8unorm'),white=rgba([255,255,255,255],'rgba8unorm');
  const sampler=d.createSampler(),comparison=d.createSampler({compare:'less-equal'});
  const matLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},...[1,3,5,7,9].flatMap(i=>[{binding:i,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const}},{binding:i+1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}}])]});
  const modelLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}}]});
  const material=(mask:boolean)=>{const m=new Float32Array(40);m.set([1,1,1,1],0);m.set([.25,.5,.75,1],4);m.set([1,0,0,1],8);m.set([mask?1:0,.75,0,0],12);for(const i of [16,24,32]){m.set([1,0,0,0],i);m.set([0,1,0,0],i+4);}return d.createBindGroup({layout:matLayout,entries:[{binding:0,resource:{buffer:buf(m,GPUBufferUsage.UNIFORM)}},...[base,mr,emission,normalMap,white].flatMap((v,i)=>[{binding:1+2*i,resource:v},{binding:2+2*i,resource:sampler}])]});};
  const mats=[material(false),material(true)];
  const model=d.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:buf(new Float32Array([...I,...I,1,0,0,0]),GPUBufferUsage.UNIFORM)}}]});
  const v=new Float32Array(48);[[-1,-1,-1],[1,-1,-1],[0,1,-1]].forEach((p,i)=>v.set([...p,0,0,1,0,0,1,0,0,1,1,1,1,1],i*16));
  const vertex=buf(v,GPUBufferUsage.VERTEX),index=buf(new Uint32Array([0,1,2]),GPUBufferUsage.INDEX);
  const colorUsage=GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING;
  const n=tex('rgba16float',colorUsage).createView(),s=tex('rgba16float',colorUsage).createView(),a=tex('rgba16float',colorUsage).createView();
  const depth=tex('depth32float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING).createView();
  const output=tex('rgba16float',GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING).createView();
  const shadow=tex('depth32float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING).createView();
  const rev={},attachments={width:16,height:16,revision:rev,normal:n,source:s,albedo:a,depth};
  const config={materialLayout:matLayout,modelLayout,isCurrent:()=>!retired,raceDeviceLoss:<T>(p:Promise<T>)=>p,waitForRetirement:async()=>{try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>{});}}};
  const creating=createStaticTexturedScreenDiffuseSource(d,config);late.push(creating.then(async x=>{if(retired)await x.dispose();},()=>{}));src=await wait(creating,'source pipeline');
  const creatingBounce=createStaticScreenDiffuseFullscreenBounce(d,config);late.push(creatingBounce.then(async x=>{if(retired)await x.dispose();},()=>{}));bounce=await wait(creatingBounce,'bounce pipeline');
  const vp=I.slice();vp[14]=1.5;const inv=I.slice();inv[14]=-1.5;const frame={width:16,height:16,view:I,inverseView:I,projection:vp,inverseProjection:inv,viewProjection:vp};
  const probe=d.createShaderModule({code:`@group(0) @binding(0) var a:texture_2d<f32>;@group(0) @binding(1) var s:texture_2d<f32>;@group(0) @binding(2) var o:texture_2d<f32>;@group(0) @binding(3) var<storage,read_write> data:array<vec4<f32>>;@compute @workgroup_size(1) fn main(){data[0]=textureLoad(a,vec2<i32>(8,8),0);data[1]=textureLoad(s,vec2<i32>(8,8),0);data[2]=textureLoad(o,vec2<i32>(8,8),0);}`});
  const pipe=d.createComputePipeline({layout:'auto',compute:{module:probe,entryPoint:'main'}});
  const reads:GPUBuffer[]=[];
  for(let c=0;c<5;c++){
   const storage=d.createBuffer({size:48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:48,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(storage,read);reads.push(read);
   const enc=d.createCommandEncoder();const sp=enc.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:shadow,depthClearValue:c===1?0:1,depthLoadOp:'clear',depthStoreOp:'store'}});sp.end();
   const lm=I.slice();lm[14]=1.5;if(c===3)lm[12]=3;
   const t=src.encode(enc,attachments,rev,frame,{depth:shadow,sampler:comparison,lightViewProjection:lm,bias:.001,direction:[0,0,1],irradiance:c===4?[0,0,0]:[8,8,8]},[{vertex,index,indexCount:3,material:mats[c===2?1:0]!,model,mirrored:false,doubleSided:false}]);
   const b=bounce.encode(enc,frame,{depth,normal:n,source:s,albedo:a,output},{stepLength:.1,thickness:.1,maxSteps:8,sampleIndex:c});
   const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:a},{binding:1,resource:s},{binding:2,resource:output},{binding:3,resource:{buffer:storage}}]});
   const cp=enc.beginComputePass();cp.setPipeline(pipe);cp.setBindGroup(0,group);cp.dispatchWorkgroups(1);cp.end();enc.copyBufferToBuffer(storage,0,read,0,48);
   try{d.queue.submit([enc.finish()]);t.submitted();b.submitted();submitted=true;}catch(e){t.cancel();b.cancel();throw e;}
  }
  // Insert a single receiver in front of the real textured source plane. Its
  // normal points towards that plane; the centre pixel's deterministic sample
  // crosses the plane inside the triangle. A blocked/off source retains only
  // emission, so the difference proves the actual direct bounce component.
  const receiverModule=d.createShaderModule({code:`
struct Out {@builtin(position) position:vec4<f32>}
@vertex fn vs(@builtin(vertex_index) i:u32)->Out {
 var p=array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));
 var o:Out;o.position=vec4<f32>(p[i],.9,1);return o;
}
struct Colors {@location(0) n:vec4<f32>,@location(1) s:vec4<f32>,@location(2) a:vec4<f32>}
@fragment fn fs()->Colors {return Colors(vec4<f32>(0,0,-1,1),vec4<f32>(0),vec4<f32>(.5,.5,.5,1));}
`});
  const receiverPipe=d.createRenderPipeline({layout:'auto',vertex:{module:receiverModule,entryPoint:'vs'},fragment:{module:receiverModule,entryPoint:'fs',targets:[{format:'rgba16float'},{format:'rgba16float'},{format:'rgba16float'}]},primitive:{topology:'triangle-list'},depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'always'}});
  const sampleCases=[{light:0,index:0,count:1},{light:1,index:0,count:1},{light:2,index:0,count:1},
   {light:0,index:1,count:1},{light:0,index:2,count:1},{light:0,index:3,count:1},
   {light:0,index:0,count:2},{light:0,index:0,count:4}] as const;
  for(const test of sampleCases){
   const c=test.light;
   const storage=d.createBuffer({size:48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:48,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(storage,read);reads.push(read);
   const enc=d.createCommandEncoder();const sp=enc.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:shadow,depthClearValue:c===1?0:1,depthLoadOp:'clear',depthStoreOp:'store'}});sp.end();
   const lm=I.slice();lm[14]=1.5;
   const t=src.encode(enc,attachments,rev,frame,{depth:shadow,sampler:comparison,lightViewProjection:lm,bias:.001,direction:[0,0,1],irradiance:c===2?[0,0,0]:[8,8,8]},[{vertex,index,indexCount:3,material:mats[0]!,model,mirrored:false,doubleSided:false}]);
   const rp=enc.beginRenderPass({colorAttachments:[n,s,a].map(view=>({view,loadOp:'load' as const,storeOp:'store' as const})),depthStencilAttachment:{view:depth,depthLoadOp:'load',depthStoreOp:'store'}});
   rp.setPipeline(receiverPipe);rp.setScissorRect(8,8,1,1);rp.draw(3);rp.end();
   const b=bounce.encode(enc,frame,{depth,normal:n,source:s,albedo:a,output},{stepLength:.1,thickness:.15,maxSteps:16,sampleIndex:test.index,sampleCount:test.count});
   const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:a},{binding:1,resource:s},{binding:2,resource:output},{binding:3,resource:{buffer:storage}}]});
   const cp=enc.beginComputePass();cp.setPipeline(pipe);cp.setBindGroup(0,group);cp.dispatchWorkgroups(1);cp.end();enc.copyBufferToBuffer(storage,0,read,0,48);
   try{d.queue.submit([enc.finish()]);t.submitted();b.submitted();submitted=true;}catch(e){t.cancel();b.cancel();throw e;}
  }
  // Exercise the real additive composite with partial coverage. The RGB is
  // already normalized by all launched rays and must not be multiplied by W.
  const openingComposite=createScreenDiffuseCompositeOwner(d,{width:16,height:16,format:'rgba16float',maxBytes:16*16*36,...config});
  late.push(openingComposite.then(async x=>{if(retired)await x.dispose();},()=>undefined));composite=await wait(openingComposite,'composite pipeline');
  const target=tex('rgba16float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING).createView();
  const targetDepth=tex('depth24plus',GPUTextureUsage.RENDER_ATTACHMENT).createView();
  const fillModule=d.createShaderModule({code:`@group(0) @binding(0) var image:texture_storage_2d<rgba16float,write>;@compute @workgroup_size(1) fn main(){textureStore(image,vec2<i32>(8,8),vec4<f32>(.2,.1,.05,.25));}`});
  const fill=d.createComputePipeline({layout:'auto',compute:{module:fillModule,entryPoint:'main'}});
  const storage=d.createBuffer({size:48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:48,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(storage,read);reads.push(read);
  const enc=d.createCommandEncoder();const fillGroup=d.createBindGroup({layout:fill.getBindGroupLayout(0),entries:[{binding:0,resource:output}]});
  const fillPass=enc.beginComputePass();fillPass.setPipeline(fill);fillPass.setBindGroup(0,fillGroup);fillPass.dispatchWorkgroups(1);fillPass.end();
  const token=composite.begin({});const cp=enc.beginRenderPass({colorAttachments:[{view:target,loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:1}}],depthStencilAttachment:{view:targetDepth,depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'store'}});
  token.draw(cp,output);cp.end();
  const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:target},{binding:1,resource:s},{binding:2,resource:output},{binding:3,resource:{buffer:storage}}]});
  const probePass=enc.beginComputePass();probePass.setPipeline(pipe);probePass.setBindGroup(0,group);probePass.dispatchWorkgroups(1);probePass.end();enc.copyBufferToBuffer(storage,0,read,0,48);
  try{d.queue.submit([enc.finish()]);token.submitted();submitted=true;}catch(e){token.cancel();throw e;}
  await wait(d.queue.onSubmittedWorkDone(),'fence');const err=await wait(d.popErrorScope(),'validation');check(!err,err?.message??'GPU validation');
  const vals:number[][]=[];for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'read');vals.push([...new Float32Array(read.getMappedRange().slice(0))]);read.unmap();}
  check(vals[0]![3]===1&&vals[0]![7]===1,'clear source missing');
  check(vals[0]![4]!>vals[1]![4]!&&vals[1]![4]!>0&&vals[1]![7]===1,'shadow/emission control');
  check(vals[2]![3]===0&&vals[2]![7]===0,'MASK cutoff did not discard');
  check(vals[3]![3]===1&&vals[3]![7]===0,'outside shadow map must be unknown');
  check(vals[4]![7]===1&&Math.abs(vals[4]![4]!-vals[1]![4]!)<.01,'emission must survive no light');
  check(vals.slice(5,8).every(v=>v[11]===1),'screen-space receiver did not hit source '+JSON.stringify(vals.slice(5,8)));
  check(vals[5]![8]!>vals[6]![8]!+.01&&Math.abs(vals[6]![8]!-vals[7]![8]!)<.01,'screen bounce did not respond to light/shadow');
  for(let k=8;k<12;k++){
   const one=[vals[5]![k]!,vals[8]![k]!,vals[9]![k]!,vals[10]![k]!];
   check(Math.abs(vals[11]![k]!-(one[0]!+one[1]!)/2)<.002,'two-ray average mismatch '+k);
   check(Math.abs(vals[12]![k]!-(one[0]!+one[1]!+one[2]!+one[3]!)/4)<.002,'four-ray average mismatch '+k);
  }
  check([.2,.1,.05].every((v,i)=>Math.abs(vals[13]![i]!-v)<.002),'partial coverage composite lost or multiplied RGB');
  result.dataset.state='pass';result.textContent=JSON.stringify({state:'PASS',clear:vals[0],blocked:vals[1],mask:vals[2],outside:vals[3],off:vals[4],bounceClear:vals[5]!.slice(8,12),bounceBlocked:vals[6]!.slice(8,12),bounceOff:vals[7]!.slice(8,12),samples1:[vals[5],vals[8],vals[9],vals[10]].map(v=>v!.slice(8,12)),samples2:vals[11]!.slice(8,12),samples4:vals[12]!.slice(8,12),scope:'synthetic textured source and one deterministic receiver; not full-scene coverage'},null,2);
 }catch(e){result.dataset.state='fail';result.textContent='FAIL '+String(e);}
 finally{retired=true;await Promise.allSettled([...pending]);await Promise.allSettled(late);if(device){if(submitted){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>{});}}if(src)await src.dispose();if(bounce)await bounce.dispose();if(composite)await composite.dispose();buffers.forEach(x=>x.destroy());textures.forEach(x=>x.destroy());device.destroy();}button.disabled=false;}
};
