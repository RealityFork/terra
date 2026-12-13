import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createInterleavedGeometry} from '../src/terra/viewer/viewer-geometry.ts';
import {createWorldGiPullingLayout} from '../src/terra/gi/world/world-gi-pulling-pipeline.ts';
import {prepareWorldGiPullingScene,type WorldGiPullingSceneOwner} from '../src/terra/gi/world/world-gi-pulling-scene-owner.ts';
import {WORLD_GI_COMPACT_LOOKUP_WGSL} from '../src/terra/gi/world/world-gi-compact-lookup-wgsl.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:WorldGiPullingSceneOwner|undefined,status='fail',message='',leases=0,reservations=0,closed=false;
 const pending=new Set<Promise<unknown>>(),late:Promise<unknown>[]=[],buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],errors:string[]=[],abort=new AbortController(),deadline=performance.now()+45000;
 async function wait<T>(promise:Promise<T>,label:string):Promise<T>{pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));let timer=0;const ms=deadline-performance.now();if(ms<=0)throw Error(label+' deadline');
  try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timeout')),ms);})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){late.push(opening.then(d=>d.destroy(),()=>undefined));throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(info=>{if(info.reason!=='destroyed')errors.push(info.message);},e=>errors.push(String(e)));
  const parsed=parseStaticSceneGLB(publicWorldGiBounceFixture());
  const source=createWorldGiSceneSource(parsed.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:id(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const})));
  const streams=parsed.primitives.map((primitive,geometryId)=>({...createInterleavedGeometry(primitive),geometryId,primitive,rendererStreamIdentity:{geometryId},generatedTangents:false}));
  const layout=createWorldGiPullingLayout(d),radiance=d.createBuffer({size:16,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});new Float32Array(radiance.getMappedRange()).set([0,1,0,1]);radiance.unmap();buffers.push(radiance);
  const opts={sceneGeneration:7,maxSamples:1,albedoByMaterial:new Map([[0,[.8,.7,.6]]]),maxCpuBytes:100000,maxGpuBytes:100000,maxAggregateBytes:1000000,sceneReservedBytes:1000,maxWork:10000,
   radiance,pullingLayout:layout,retainSource:()=>{leases++;return {release(){leases--;}};},reserve:()=>{reservations++;return {release(){reservations--;}};},
   signal:abort.signal,isCurrent:()=>!closed,waitForRetirement:async()=>{try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>undefined);}},
   raceDeviceLoss:<T>(p:Promise<T>)=>Promise.race([p,d.lost.then(()=>{throw Error('device lost');})])};
  const ownerOpening=prepareWorldGiPullingScene(d,source,streams,opts);
  try{owner=await wait(ownerOpening,'owner');}catch(e){late.push(ownerOpening.then(x=>x.dispose(),()=>undefined));throw e;}
  if(owner.sourceIdentity!==source||owner.sceneGeneration!==7||owner.draws.length!==2||leases!==1||reservations!==1||
     owner.lookup.selection.selectedCount!==1||owner.lookup.draws[0]!.entryCount!==0||owner.lookup.draws[1]!.entryCount!==1)
   throw Error('owner source/coverage mismatch');
  d.pushErrorScope('validation');
  const shader=d.createShaderModule({code:WORLD_GI_COMPACT_LOOKUP_WGSL+`
struct Params { counts:vec4<u32>,sample:vec4<u32> }
@group(3) @binding(0) var<storage,read> radiance:array<vec4<f32>>;
@group(3) @binding(3) var<storage,read> vertices:array<vec4<f32>>;
@group(3) @binding(4) var<storage,read> indices:array<u32>;
@group(3) @binding(5) var<uniform> params:Params;
struct Out { @builtin(position) position:vec4<f32>, @location(0) @interpolate(flat) sample:u32 }
@vertex fn vertex(@builtin(vertex_index) corner:u32)->Out {
 var out:Out;let vertex=indices[corner];let p=vertices[vertex*4u];
 out.position=vec4<f32>(p.xy*0.8,0.5,1.0);
 out.sample=terraCompactSampleId(corner/3u,params.counts.z,params.counts.w,params.counts.y/3u,params.sample.x);return out;
}
@fragment fn fragment(in:Out)->@location(0) vec4<f32>{
 if(in.sample==0xffffffffu){return vec4<f32>(1,0,0,1);}
 return radiance[in.sample];
}`});
  const info=await wait(shader.getCompilationInfo(),'compile');const compileErrors=info.messages.filter(x=>x.type==='error');if(compileErrors.length)throw Error(compileErrors.map(x=>x.message).join('; '));
  const emptyLayout=d.createBindGroupLayout({entries:[]}),empty=d.createBindGroup({layout:emptyLayout,entries:[]});
  const pipeline=await wait(d.createRenderPipelineAsync({layout:d.createPipelineLayout({bindGroupLayouts:[emptyLayout,emptyLayout,emptyLayout,layout]}),
   vertex:{module:shader,entryPoint:'vertex'},fragment:{module:shader,entryPoint:'fragment',targets:[{format:'rgba8unorm'}]},primitive:{topology:'triangle-list',cullMode:'none'}}),'pipeline');
  const color=d.createTexture({size:[64,64],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});textures.push(color);
  const read=d.createBuffer({size:64*64*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  const encoder=d.createCommandEncoder(),pass=encoder.beginRenderPass({colorAttachments:[{view:color.createView(),loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:1}}]});
  pass.setPipeline(pipeline);for(let i=0;i<3;i++)pass.setBindGroup(i,empty);
  for(const draw of owner.draws){pass.setBindGroup(3,draw.group);pass.draw(draw.indexCount);}pass.end();
  encoder.copyTextureToBuffer({texture:color},{buffer:read,bytesPerRow:256},[64,64]);d.queue.submit([encoder.finish()]);owner.markSubmitted();
  await wait(read.mapAsync(GPUMapMode.READ),'readback');const data=new Uint8Array(read.getMappedRange().slice(0));read.unmap();
  const validation=await wait(d.popErrorScope(),'validation');if(validation)throw Error(validation.message);
  let red=0,green=0;for(let i=0;i<data.length;i+=4){if(data[i]===255&&data[i+1]===0)red++;if(data[i]===0&&data[i+1]===255)green++;}
  if(red<10||green<10)throw Error('selected/direct-only raster mismatch '+JSON.stringify({red,green}));
  const retired=owner.dispose();if(leases!==1||reservations!==1)throw Error('source lease released before retirement');await wait(retired,'owner retirement');owner=undefined;
  if(Number(leases)!==0||Number(reservations)!==0||source.geometries.some(g=>g.positions.byteLength===0||g.indices.byteLength===0))throw Error('source ownership failure');
  const cancelled=new AbortController();cancelled.abort();let rejected=false;try{await prepareWorldGiPullingScene(d,source,streams,{...opts,signal:cancelled.signal});}catch(e){rejected=e instanceof DOMException&&e.name==='AbortError';}
  if(!rejected||Number(leases)!==0||Number(reservations)!==0)throw Error('stale cancellation failed');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({red,green,sourceRetained:true,leases,reservations,cancelled:rejected,scope:'real GPU owner+parsed glTF, synthetic sentinel shader; production PBR parity tested separately'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{closed=true;abort.abort();const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(late);if(owner)await owner.dispose();if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device.destroy();}})();let timer=0;
  const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  result.dataset.state=status;result.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
