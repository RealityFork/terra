import {createTerraPatchGiPbrRasterSdrShader} from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import {createWorldGiPullingLayout,createWorldGiPullingPipeline,createWorldGiPullingDrawBinding,validateWorldGiPullingGeometry} from '../src/terra/gi/world/world-gi-pulling-pipeline.ts';
const button=document.querySelector<HTMLButtonElement>('#run')!,out=document.querySelector<HTMLPreElement>('#result')!;
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const check=(v:boolean,s:string)=>{if(!v)throw Error(s);};
button.onclick=()=>{button.disabled=true;out.dataset.state='running';out.textContent='RUNNING';void(async()=>{
 let d:GPUDevice|undefined,retired=false,submitted=false;const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],groups:Array<{disposeAfterFence():void}>=[];
 const pending=new Set<Promise<unknown>>();
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let id=0;try{return await Promise.race([p,new Promise<never>((_,reject)=>{id=window.setTimeout(()=>reject(Error(label+' timed out')),30000);})]);}finally{clearTimeout(id);}};
 try{
  const adapter=await wait(navigator.gpu.requestAdapter(),'adapter');check(!!adapter,'adapter unavailable');
  const opening=adapter!.requestDevice();void opening.then(x=>{if(retired)x.destroy();},()=>{});
  d=await wait(opening,'device');const device=d;device.pushErrorScope('validation');
  const make=(a:Float32Array|Uint32Array,usage:GPUBufferUsageFlags)=>{const b=device.createBuffer({size:a.byteLength,usage,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(a.buffer,a.byteOffset,a.byteLength));b.unmap();buffers.push(b);return b;};
  const uniform=(a:Float32Array)=>make(a,GPUBufferUsage.UNIFORM);
  const sceneLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}}]});
  const materialLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}},...[1,3,5,7,9].flatMap(i=>[{binding:i,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const}},{binding:i+1,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}}])]});
  const modelLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform'}}]});
  const indexedGiLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage'}}]});
  const pullingLayout=createWorldGiPullingLayout(device);
  const shader=device.createShaderModule({code:createTerraPatchGiPbrRasterSdrShader()});
  const info=await wait(shader.getCompilationInfo(),'indexed compilation');check(!info.messages.some(x=>x.type==='error'),info.messages.map(x=>x.message).join('; '));
  const attrs=[{shaderLocation:0,offset:0,format:'float32x3' as const},{shaderLocation:1,offset:12,format:'float32x3' as const},{shaderLocation:2,offset:24,format:'float32x2' as const},{shaderLocation:3,offset:32,format:'float32x4' as const},{shaderLocation:4,offset:48,format:'float32x4' as const}];
  const indexed=device.createRenderPipeline({layout:device.createPipelineLayout({bindGroupLayouts:[sceneLayout,materialLayout,modelLayout,indexedGiLayout]}),vertex:{module:shader,entryPoint:'vertexMain',buffers:[{arrayStride:64,attributes:attrs},{arrayStride:4,attributes:[{shaderLocation:5,offset:0,format:'uint32'}]}]},fragment:{module:shader,entryPoint:'fragmentMain',targets:[{format:'rgba8unorm'}]},primitive:{topology:'triangle-list',cullMode:'none'},depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'}});
  const pulling=await wait(createWorldGiPullingPipeline(device,{sceneLayout,materialLayout,modelLayout,pullingLayout,format:'rgba8unorm',depthFormat:'depth24plus',frontFace:'ccw',cullMode:'none'}),'pulling pipeline');
  const sceneData=new Float32Array(28);sceneData.set(identity);sceneData.set([0,0,4,1],16);sceneData.set([0,0,4,100],20);sceneData.set([.4,.4,.4,1],24);
  const scene=device.createBindGroup({layout:sceneLayout,entries:[{binding:0,resource:{buffer:uniform(sceneData)}},{binding:1,resource:{buffer:uniform(new Float32Array(40))}}]});
  const materialData=new Float32Array(40);materialData.set([.6,.6,.6,1]);materialData[7]=1;materialData[9]=1;materialData[11]=1;materialData[13]=.5;materialData[14]=1;for(const i of [16,21,24,29,32,37])materialData[i]=1;
  const sampler=device.createSampler();const fallback=device.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(fallback);device.queue.writeTexture({texture:fallback},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);submitted=true;
  const material=device.createBindGroup({layout:materialLayout,entries:[{binding:0,resource:{buffer:uniform(materialData)}},...[1,3,5,7,9].flatMap(i=>[{binding:i,resource:fallback.createView()},{binding:i+1,resource:sampler}])]});
  const models=[{x:1,y:.48,z:.7},{x:1,y:.48,z:.4},{x:-1,y:-.48,z:.4}].map(({x,y,z})=>{const m=identity.slice();m[0]=x;m[5]=.45;m[13]=y;m[14]=z;const n=identity.slice();n[0]=x;const a=new Float32Array([...m,...n,x,0,0,1]);return device.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:uniform(a)}}]});});
  const positions=[[-.9,-.8],[-.1,-.8],[-.5,.8],[.1,-.8],[.9,-.8],[.5,.8]];
  const v=new Float32Array(6*16);positions.forEach(([x,y],i)=>v.set([x!,y!,0,0,0,1,0,0,1,0,0,1,1,1,1,1],i*16));
  const indices=new Uint32Array([0,1,2,3,4,5]),patch=new Uint32Array([0,0,0,0xffffffff,0xffffffff,0xffffffff]),lookup=new Uint32Array([0,0]);
  validateWorldGiPullingGeometry(v,indices,{maxBytes:4096,maxWork:1000});
  const vertex=make(v,GPUBufferUsage.VERTEX|GPUBufferUsage.STORAGE),index=make(indices,GPUBufferUsage.INDEX|GPUBufferUsage.STORAGE),patchBuffer=make(patch,GPUBufferUsage.VERTEX),lookupBuffer=make(lookup,GPUBufferUsage.STORAGE);
  const giOn=make(new Float32Array([.35,.12,.04,1]),GPUBufferUsage.STORAGE),giOff=make(new Float32Array([0,0,0,0]),GPUBufferUsage.STORAGE),giFar=make(new Float32Array([0,.5,0,1]),GPUBufferUsage.STORAGE);
  let budgetRejected=false;try{createWorldGiPullingDrawBinding(device,pullingLayout,{radiance:giOn,lookup:lookupBuffer,vertices:vertex,indices:index,vertexCount:6,indexCount:6,firstEntry:0,entryCount:1,sampleCount:1,maxExtraBytes:31});}catch(error){budgetRejected=String(error).includes('invalid vertex pulling draw');}check(budgetRejected,'pulling uniform budget must reject');
  const color=device.createTexture({size:[64,64],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC}),depth=device.createTexture({size:[64,64],format:'depth24plus',usage:GPUTextureUsage.RENDER_ATTACHMENT});textures.push(color,depth);
  async function image(usePulling:boolean,on:boolean){
   const read=device.createBuffer({size:64*64*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
   const enc=device.createCommandEncoder(),pass=enc.beginRenderPass({colorAttachments:[{view:color.createView(),clearValue:{r:0,g:0,b:0,a:1},loadOp:'clear',storeOp:'store'}],depthStencilAttachment:{view:depth.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
   pass.setPipeline(usePulling?pulling:indexed);pass.setBindGroup(0,scene);pass.setBindGroup(1,material);
   for(let i=0;i<3;i++){const gi=i===0?giFar:on?giOn:giOff;pass.setBindGroup(2,models[i]!);
    if(usePulling){const b=createWorldGiPullingDrawBinding(device,pullingLayout,{radiance:gi,lookup:lookupBuffer,vertices:vertex,indices:index,vertexCount:6,indexCount:6,firstEntry:0,entryCount:1,sampleCount:1,maxExtraBytes:32});groups.push(b);pass.setBindGroup(3,b.group);pass.draw(6);}
    else{pass.setBindGroup(3,device.createBindGroup({layout:indexedGiLayout,entries:[{binding:0,resource:{buffer:gi}}]}));pass.setVertexBuffer(0,vertex);pass.setVertexBuffer(1,patchBuffer);pass.setIndexBuffer(index,'uint32');pass.drawIndexed(6);}
   }
   pass.end();enc.copyTextureToBuffer({texture:color},{buffer:read,bytesPerRow:256},[64,64]);device.queue.submit([enc.finish()]);submitted=true;
   await wait(read.mapAsync(GPUMapMode.READ),'image readback');const bytes=new Uint8Array(read.getMappedRange().slice(0));read.unmap();return bytes;
  }
  const indexedOn=await image(false,true),pulledOn=await image(true,true),indexedOff=await image(false,false),pulledOff=await image(true,false);
  await wait(device.queue.onSubmittedWorkDone(),'fence');const error=await wait(device.popErrorScope(),'validation');check(!error,error?.message??'validation error');
  let max=0,selectedTop=0,selectedBottom=0,unselectedTop=0,unselectedBottom=0;
  for(let y=0;y<64;y++)for(let x=0;x<64;x++){const p=(y*64+x)*4;for(let c=0;c<4;c++)max=Math.max(max,Math.abs(indexedOn[p+c]!-pulledOn[p+c]!),Math.abs(indexedOff[p+c]!-pulledOff[p+c]!));
   const delta=Math.max(...[0,1,2].map(c=>Math.abs(indexedOn[p+c]!-indexedOff[p+c]!)));
   if(delta){if(y<32){if(x<32)selectedTop++;else unselectedTop++;}else{if(x>=32)selectedBottom++;else unselectedBottom++;}}}
  check(max<=1,'indexed/pulling image parity '+max);check(selectedTop>30&&selectedBottom>30,'selected GI signal missing '+selectedTop+'/'+selectedBottom);check(unselectedTop===0&&unselectedBottom===0,'sentinel indirect leaked');
  out.dataset.state='pass';out.textContent=JSON.stringify({state:'PASS',maxByteDelta:max,selectedTop,selectedBottom,unselectedTop,unselectedBottom,scope:'synthetic indexed vs vertex pulling, two triangles, overlap and mirrored; no performance claim'},null,2);
 }catch(error){out.dataset.state='fail';out.textContent='FAIL '+String(error);}
 finally{retired=true;await Promise.allSettled([...pending]);if(d){if(submitted){try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>{});}}groups.forEach(g=>g.disposeAfterFence());buffers.forEach(b=>b.destroy());textures.forEach(t=>t.destroy());d.destroy();}button.disabled=false;}
})();};
