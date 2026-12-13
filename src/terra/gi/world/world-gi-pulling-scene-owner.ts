import type {StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import {prepareWorldGiCompactLookup,type WorldGiCompactLookup} from './world-gi-compact-lookup.ts';
import {createWorldGiPullingDrawBinding} from './world-gi-pulling-pipeline.ts';
import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

export interface WorldGiPullingSourceStream {
 readonly geometryId:number;readonly primitive:StaticPrimitive;
 /** Exact renderer-owned production 16-float interleaved data, under lease. */
 readonly vertices:Float32Array;readonly indices:Uint32Array;
 /** Opaque identity of the renderer draw's actual vertex/index source stream. */
 readonly rendererStreamIdentity:object;
 /** Generated tangents and flat-normal expansion are unsupported here. */
 readonly generatedTangents:boolean;
}
export interface WorldGiPullingSceneDraw {
 readonly instanceId:number;readonly geometryId:number;readonly primitiveId:number;readonly materialId:number;
 readonly rendererStreamIdentity:object;readonly indexCount:number;readonly group:GPUBindGroup;
}
export interface WorldGiPullingSceneOwner {
 readonly sourceIdentity:WorldGiSceneSnapshotSource;readonly sceneGeneration:number;
 readonly lookup:WorldGiCompactLookup;readonly draws:readonly WorldGiPullingSceneDraw[];
 readonly logicalCpuBytes:number;readonly gpuBytes:number;
 /** Call only after queue.submit; no submission is allowed after dispose starts. */
 markSubmitted():void;dispose():Promise<void>;
}
/** Opt-in scene preparation; caller reserves active/candidate/retired scene,
 * immutable inputs, borrowed radiance/pipeline, and GPU budget as one ledger.
 * GPU buffers belong to this owner, inputs are never transferred. The renderer
 * must compare generation, source and each rendererStreamIdentity before
 * publishing and encoding; calling retainSource is not proof of identity.
 * First subset requires authored normals, no COLOR_0, no generated tangents,
 * and exact indexed production 16-float interleaving. waitForRetirement must
 * resolve only after fence completion or device loss, including a rejected
 * fence; it must not reject. Error scope use must be serialized by caller. */
export async function prepareWorldGiPullingScene(device:GPUDevice,source:WorldGiSceneSnapshotSource,
 streams:readonly WorldGiPullingSourceStream[],options:{
 readonly sceneGeneration:number;readonly maxSamples:number;readonly albedoByMaterial:ReadonlyMap<number,readonly number[]>;
 /** Caller explicitly enables production COLOR_0 interleaving. */
 readonly allowVertexColors?:true;
 /** Explicit larger bounded work budget; otherwise capped at 20M. */
 readonly allowLargeWork?:true;
 readonly maxCpuBytes:number;readonly maxGpuBytes:number;readonly maxAggregateBytes:number;readonly sceneReservedBytes:number;readonly maxWork:number;
 readonly radiance:GPUBuffer;readonly directLights?:GPUBuffer;readonly pullingLayout:GPUBindGroupLayout;
 readonly retainSource:()=>{release():void};readonly reserve:(bytes:number)=>{release():void};
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;readonly yieldTurn?:()=>Promise<void>;
 readonly waitForRetirement:()=>Promise<void>;readonly raceDeviceLoss:<T>(promise:Promise<T>)=>Promise<T>;
}):Promise<WorldGiPullingSceneOwner>{
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new DOMException('Scene changed','AbortError');};
 if(!device||!source||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||!Array.isArray(streams)||!options||
    !safe(options.sceneGeneration,Number.MAX_SAFE_INTEGER)||!safe(options.maxSamples,128)||!options.maxSamples||
    !safe(options.maxCpuBytes,0x7fffffff)||!safe(options.maxGpuBytes,0x7fffffff)||
    !safe(options.maxAggregateBytes,10*1024**3)||!safe(options.sceneReservedBytes,10*1024**3)||
    !safe(options.maxWork,options.allowLargeWork===true?200_000_000:20_000_000)||typeof options.isCurrent!=='function'||typeof options.retainSource!=='function'||
    typeof options.reserve!=='function'||typeof options.waitForRetirement!=='function'||typeof options.raceDeviceLoss!=='function')throw Error('invalid pulling scene request');
 const ng=source.geometries.length,ni=source.instances.length;
 if(!ng||ng>4096||!ni||ni>4096||streams.length!==ng)throw Error('pulling scene count cap');
 let geometryBytes=0,geometryWork=0;
 for(const stream of streams){
  if(!stream||!(stream.vertices instanceof Float32Array)||!(stream.indices instanceof Uint32Array)||
     !stream.vertices.length||stream.vertices.length%16||!stream.indices.length||stream.indices.length%3)throw Error('invalid pulling stream');
  geometryBytes+=stream.vertices.byteLength+stream.indices.byteLength;
  geometryWork+=stream.vertices.length+stream.indices.length;
 }
 const logicalCpuBytes=ng*128+ni*256+options.maxSamples*528;
 const gpuBytes=geometryBytes+options.maxSamples*8+ni*32;
 const aggregate=options.sceneReservedBytes+logicalCpuBytes+gpuBytes;
 const work=geometryWork+ng+ni*2+options.maxSamples*130+2*Math.ceil(ng/32)+2*Math.ceil(ni/32);
 if(!Number.isSafeInteger(aggregate)||logicalCpuBytes>options.maxCpuBytes||gpuBytes>options.maxGpuBytes||
    aggregate>options.maxAggregateBytes||!Number.isSafeInteger(work)||work>options.maxWork)throw Error('pulling scene budget exceeded');
 current();
 const reservation=options.reserve(aggregate);if(!reservation||typeof reservation.release!=='function')throw Error('invalid pulling reservation');
 let lease:{release():void}|undefined;const buffers:GPUBuffer[]=[],bindings:Array<{disposeAfterFence():void}>=[];
 const release=()=>{try{lease?.release();}finally{reservation.release();}};
 const awaitAbort=<T>(promise:Promise<T>):Promise<T>=>{
  const signal=options.signal;if(!signal)return promise;
  return new Promise((resolve,reject)=>{
   const onAbort=()=>{signal.removeEventListener('abort',onAbort);reject(new DOMException('Scene changed','AbortError'));};
   if(signal.aborted){void promise.catch(()=>undefined);onAbort();return;}
   signal.addEventListener('abort',onAbort,{once:true});
   void promise.then(value=>{signal.removeEventListener('abort',onAbort);resolve(value);},error=>{signal.removeEventListener('abort',onAbort);reject(error);});
  });
 };
 try{
  lease=options.retainSource();if(!lease||typeof lease.release!=='function')throw Error('invalid source lease');current();
  const byId=new Map<number,WorldGiPullingSourceStream>();
  const fixed=(a:ArrayBufferView)=>{const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)return false;try{new Uint8Array(b,0,0);return true;}catch{return false;}};
  for(const stream of streams){
   if(!safe(stream.geometryId,0x7fffffff)||byId.has(stream.geometryId)||!stream.primitive||
      !stream.rendererStreamIdentity||typeof stream.rendererStreamIdentity!=='object'||stream.generatedTangents!==false||
      !fixed(stream.vertices)||!fixed(stream.indices))throw Error('invalid pulling stream identity');
   if(stream.vertices.byteLength>device.limits.maxStorageBufferBindingSize||stream.indices.byteLength>device.limits.maxStorageBufferBindingSize||
      stream.vertices.byteLength>device.limits.maxBufferSize||stream.indices.byteLength>device.limits.maxBufferSize)throw Error('pulling source exceeds device binding limits');
   byId.set(stream.geometryId,stream);
  }
  if(!options.radiance||(options.radiance.usage&GPUBufferUsage.STORAGE)===0)throw Error('pulling radiance storage unavailable');
  const lookup=prepareWorldGiCompactLookup(source,{sceneGeneration:options.sceneGeneration,maxSamples:options.maxSamples,
   maxCpuBytes:logicalCpuBytes,maxLookupGpuBytes:options.maxSamples*8,maxWork:Math.min(options.maxWork,1_000_000),
   albedoByMaterial:options.albedoByMaterial,isCurrent:()=>!options.signal?.aborted&&options.isCurrent()});
  const storageLimit=Math.min(device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize);
  if(!Number.isSafeInteger(storageLimit)||storageLimit<Math.max(lookup.entries.byteLength,lookup.selection.selectedCount*16)||
     device.limits.maxBufferSize<32||options.radiance.size<lookup.selection.selectedCount*16||options.radiance.size>storageLimit||
     (options.directLights&&(!(options.directLights.usage&GPUBufferUsage.STORAGE)||options.directLights.size>storageLimit||options.directLights.size<4)))
   throw Error('pulling borrowed resources exceed device limits');
  const yieldTurn=options.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0)));
  const geometry=new Map<number,{vertex:GPUBuffer;index:GPUBuffer;stream:WorldGiPullingSourceStream}>();
  const make=(size:number)=>{const b=device.createBuffer({size,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});buffers.push(b);return b;};
  // Pop both device-global scopes synchronously BEFORE awaiting or yielding.
  const scopedRace=<T>(p:Promise<T>)=>options.raceDeviceLoss(awaitAbort(p));
  const lookupBuffer=await screenScopedSetup(device,()=>make(lookup.entries.byteLength),scopedRace);
  for(let start=0;start<source.geometries.length;start+=32){
   current();const end=Math.min(start+32,source.geometries.length);
   await screenScopedSetup(device,()=>{for(let i=start;i<end;i++){
    const g=source.geometries[i]!,stream=byId.get(g.geometryId);if(!stream)throw Error('pulling source geometry absent');
    geometry.set(g.geometryId,{vertex:make(stream.vertices.byteLength),index:make(stream.indices.byteLength),stream});}},scopedRace);
   current();if(end<source.geometries.length)await awaitAbort(yieldTurn());
  }
  current();
  for(const g of source.geometries){
   current();const stream=byId.get(g.geometryId),p=stream?.primitive;
   if(!stream||!p||p.positions!==g.positions||p.indices!==g.indices||stream.indices!==p.indices||
      p.primitiveIndex!==g.primitiveId||p.materialIndex!==g.materialId||p.mode!==4||!p.attributes||
      (!options.allowVertexColors&&p.attributes.COLOR_0!==undefined)||!(p.normals instanceof Float32Array)||p.normals.length!==p.positions.length||
      stream.vertices.length!==p.positions.length/3*16)throw Error('unsupported or mismatched pulling primitive');
   const uv=p.attributes.TEXCOORD_0?.values,tangent=p.attributes.TANGENT?.values,color=p.attributes.COLOR_0,colorValues=color?.values,count=p.positions.length/3;
   if(color&&(!(colorValues instanceof Float64Array)||!fixed(colorValues)||color.count!==count||
      (color.componentsPerElement!==3&&color.componentsPerElement!==4)||colorValues.length!==count*color.componentsPerElement||
      !((color.componentType===5126&&!color.normalized)||((color.componentType===5121||color.componentType===5123)&&color.normalized))))throw Error('invalid pulling COLOR_0');
   if((uv&&(!fixed(uv)||uv.length!==count*2))||(tangent&&(!fixed(tangent)||tangent.length!==count*4))||
      !fixed(p.positions)||!fixed(p.normals)||!fixed(p.indices))throw Error('invalid pulling attributes');
   const vertexLength=stream.vertices.length,indexLength=stream.indices.length;
   const checkInputs=()=>{if(!fixed(stream.vertices)||!fixed(stream.indices)||!fixed(p.positions)||!fixed(p.normals!)||!fixed(p.indices)||
    stream.vertices.length!==vertexLength||stream.indices.length!==indexLength||(uv&&!fixed(uv))||(tangent&&!fixed(tangent))||
    p.attributes.COLOR_0!==color||(color&&(!colorValues||color.values!==colorValues||!fixed(colorValues)||colorValues.length!==count*color.componentsPerElement)))throw Error('pulling source detached');};
   const prepared=geometry.get(g.geometryId);if(!prepared||prepared.stream!==stream)throw Error('pulling allocation identity mismatch');
   const {vertex,index}=prepared,target=new Float32Array(vertex.getMappedRange());
   for(let start=0;start<vertexLength;start+=65536){
    current();checkInputs();const end=Math.min(start+65536,vertexLength);
    for(let i=start;i<end;i++){
     const v=Math.floor(i/16),component=i%16;
     const expected=component<3?p.positions[v*3+component]!:component<6?p.normals[v*3+component-3]!:
      component<8?(uv?.[v*2+component-6]??0):component<12?(tangent?.[v*4+component-8]??0):
      color&&component-12<color.componentsPerElement?colorValues![v*color.componentsPerElement+component-12]!:1;
     const actual=stream.vertices[i]!;
     if(!Number.isFinite(actual)||!Number.isFinite(expected)||(component>=12&&(expected<0||expected>1))||!Object.is(actual,Math.fround(expected)))throw Error('pulling production vertex mismatch');
     target[i]=actual;
    }
    if(end<vertexLength)await awaitAbort(yieldTurn());
   }
   vertex.unmap();current();checkInputs();
   const out=new Uint32Array(index.getMappedRange());
   for(let start=0;start<indexLength;start+=65536){
    current();checkInputs();const end=Math.min(start+65536,indexLength);
    for(let i=start;i<end;i++){const v=stream.indices[i]!;if(v>=count)throw Error('pulling index outside geometry');out[i]=v;}
    if(end<indexLength)await awaitAbort(yieldTurn());
   }
   index.unmap();current();checkInputs();
  }
  current();new Uint32Array(lookupBuffer.getMappedRange()).set(lookup.entries);lookupBuffer.unmap();
  const draws:WorldGiPullingSceneDraw[]=[];
  for(let start=0;start<lookup.draws.length;start+=32){
   current();const end=Math.min(start+32,lookup.draws.length);
   const batch=await screenScopedSetup(device,()=>lookup.draws.slice(start,end).map(draw=>{
   const g=geometry.get(draw.geometryId);if(!g)throw Error('pulling draw geometry missing');
   const binding=createWorldGiPullingDrawBinding(device,options.pullingLayout,{radiance:options.radiance,lookup:lookupBuffer,
    vertices:g.vertex,indices:g.index,...(options.directLights?{directLights:options.directLights}:{}),
    vertexCount:g.stream.vertices.length/16,indexCount:g.stream.indices.length,firstEntry:draw.firstEntry,entryCount:draw.entryCount,
    sampleCount:lookup.selection.selectedCount,maxExtraBytes:32});
   bindings.push(binding);
   return Object.freeze({instanceId:draw.instanceId,geometryId:draw.geometryId,primitiveId:draw.primitiveId,materialId:draw.materialId,
    rendererStreamIdentity:g.stream.rendererStreamIdentity,indexCount:binding.indexCount,group:binding.group});
   }),scopedRace);
   draws.push(...batch);current();if(end<lookup.draws.length)await awaitAbort(yieldTurn());
  }
  current();let submitted=false,disposing=false,task:Promise<void>|undefined;
  return Object.freeze({sourceIdentity:source,sceneGeneration:options.sceneGeneration,lookup,draws:Object.freeze(draws),logicalCpuBytes,gpuBytes,
   markSubmitted(){if(disposing)throw Error('pulling scene is retiring');submitted=true;},
   dispose(){return task??=(async()=>{disposing=true;if(submitted)await options.waitForRetirement();
    try{for(const b of bindings)try{b.disposeAfterFence();}catch{}for(const b of buffers)try{b.destroy();}catch{}}finally{release();}})();}});
 }catch(error){for(const b of bindings)try{b.disposeAfterFence();}catch{}for(const b of buffers)try{b.destroy();}catch{}release();throw error;}
}
