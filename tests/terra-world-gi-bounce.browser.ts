import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';
import {WORLD_GI_BOUNCE_WGSL} from '../src/terra/gi/world/world-gi-bounce.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],owners:Array<{destroy():void}>=[],errors:string[]=[],pending=new Set<Promise<unknown>>();
 const deadline=performance.now()+30000;
 async function wait<T>(promise:Promise<T>,label:string):Promise<T>{pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));
  const remaining=deadline-performance.now();if(remaining<=0)throw Error(label+' deadline expired');let timer=0;
  try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),remaining);})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(error){void opening.then(late=>late.destroy(),()=>undefined);throw error;}const d=device;d.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  void d.lost.then(x=>{if(x.reason!=='destroyed')errors.push(x.message);},e=>errors.push(String(e)));
  const snapshot=buildWorldGiBvh({geometries:[
   {geometryId:0,primitiveId:0,materialId:0,doubleSided:false,positions:new Float32Array([-1,-1,0,1,-1,0,0,1,0]),indices:new Uint32Array([0,1,2])},
   {geometryId:1,primitiveId:1,materialId:0,doubleSided:true,positions:new Float32Array([.5,-.5,.25,.5,.5,.25,.5,0,.75]),indices:new Uint32Array([0,1,2])}],
   instances:[{instanceId:0,geometryId:0,model:identity(),inverseModel:identity()},{instanceId:1,geometryId:1,model:identity(),inverseModel:identity()}],
   excludedBlendDraws:0,maskDraws:0},{maxBytes:100000,maxTriangles:10,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1});
  // Every fixture vertex lies within sqrt(3) of the donor origin; 10 covers
  // this scene. Visibility closer than the .001 offset/tMin is not tested.
  if(snapshot.geometries.some(g=>Array.from(g.positions).some(v=>Math.abs(v)>1)))throw Error('fixture exceeds declared ray bound');
  const packed=packWorldGiBvh(snapshot,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
  const buffer=(size:number,usage:GPUBufferUsageFlags,data?:ArrayBuffer)=>{const b=d.createBuffer({size,usage,mappedAtCreation:!!data});buffers.push(b);
   if(data){new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();}return b;};
  const inputs=[packed.nodes,packed.triangleOrder,packed.instanceOrder,packed.geometries,packed.positions,packed.indices,packed.instances]
   .map(x=>buffer(x.byteLength,GPUBufferUsage.STORAGE,x));
  const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const sampler=d.createSampler({minFilter:'nearest',magFilter:'nearest'});
  const material=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.4,.2,1],metallicFactor:0}}]},0).materials[0]!;
  const bridge=createWorldGiSurfaceBindings(d,material,{uv0:false,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
   textures:new Map(),whiteFallback:{view:white.createView(),sampler}});
  if(bridge.state!=='ready')throw Error('factor-only material unavailable: '+bridge.reason);owners.push(bridge);
  d.pushErrorScope('validation');const shader=d.createShaderModule({code:WORLD_GI_BOUNCE_WGSL});
  const info=await wait(shader.getCompilationInfo(),'shader compilation');const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));
  const bvhLayout=d.createBindGroupLayout({entries:inputs.map((_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const workLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const pipeline=await wait(d.createComputePipelineAsync({layout:d.createPipelineLayout({bindGroupLayouts:[bvhLayout,bridge.layout,workLayout]}),compute:{module:shader,entryPoint:'terraWorldBounce'}}),'pipeline');
  const bvh=d.createBindGroup({layout:bvhLayout,entries:inputs.map((b,binding)=>({binding,resource:{buffer:b}}))});
  const record=new Float32Array([0,0,1,0, 0,0,-1,0, .5,.5,.5,0, 0,0,-1,0, 0,0,0,0]);
  const cases=[{name:'on',light:[0,0,1],power:4},{name:'off',light:[0,0,1],power:0},{name:'blocked',light:[Math.SQRT1_2,0,Math.SQRT1_2],power:4},{name:'invalid',light:[0,0,0],power:4}];
  const reads:GPUBuffer[]=[];const encoder=d.createCommandEncoder();
  for(const c of cases){
   const work=buffer(80,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,record.buffer),paramData=new ArrayBuffer(64),f=new Float32Array(paramData),u=new Uint32Array(paramData);
   u[0]=packed.tlasRoot;u[1]=1;f.set(c.light,4);f.set([c.power,c.power,c.power],8);f[12]=.001;f[13]=10;
   const params=buffer(64,GPUBufferUsage.UNIFORM,paramData),read=buffer(80,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);reads.push(read);
   const group=d.createBindGroup({layout:workLayout,entries:[{binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:params}}]});
   const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bvh);pass.setBindGroup(1,bridge.group);pass.setBindGroup(2,group);pass.dispatchWorkgroups(1);pass.end();encoder.copyBufferToBuffer(work,0,read,0,80);
  }
  d.queue.submit([encoder.finish()]);const values:number[][]=[];
  for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');values.push(Array.from(new Float32Array(read.getMappedRange().slice(0)).slice(16,20)));read.unmap();}
  const expected=[.8*4*.5/Math.PI,.4*4*.5/Math.PI,.2*4*.5/Math.PI];
  if(values[0]![3]!==1||expected.some((x,i)=>Math.abs(values[0]![i]!-x)>1e-4))throw Error('visible bounce mismatch '+JSON.stringify({values,expected}));
  if(values[1]![3]!==1||values[1]!.slice(0,3).some(x=>Math.abs(x)>1e-6))throw Error('light off failed '+JSON.stringify(values));
  if(values[2]![3]!==0||values[2]!.slice(0,3).some(x=>Math.abs(x)>1e-6))throw Error('blocker failed '+JSON.stringify(values));
  if(values[3]![3]!==2)throw Error('invalid light must not become miss '+JSON.stringify(values));
  const error=await wait(d.popErrorScope(),'GPU error scope');if(error)throw Error(error.message);await wait(d.queue.onSubmittedWorkDone(),'GPU fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({on:values[0],off:values[1],blocked:values[2],invalid:values[3],expected,scope:'one synthetic sample; max ray distance 10 covers fixture bounds, .001 offset/tMin excludes nearer occluders; factor-only, no texture, temporal GI or general quality claim'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{
  const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const o of owners)o.destroy();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;
 }
})();};
