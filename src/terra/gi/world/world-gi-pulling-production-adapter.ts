import type {StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import type {GltfMaterialDescriptor} from '../../gltf/materials/gltf-materials.ts';
import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import {prepareWorldGiPullingScene,type WorldGiPullingSceneOwner,type WorldGiPullingSourceStream} from './world-gi-pulling-scene-owner.ts';

/** Narrow projection of a live production draw. Renderer must create this
 * descriptor under a scene lease and validate its actual vertex/index/model
 * identity and model values via validateDraw immediately before every encode.
 * GPU contents cannot be inspected here; provenance requires that renderer
 * originally uploaded createInterleavedGeometry(primitive) unchanged. */
export interface WorldGiPullingProductionDraw {
 readonly drawIdentity:object;readonly instanceId:number;readonly primitive:StaticPrimitive;
 readonly vertex:GPUBuffer;readonly index:GPUBuffer;readonly indexCount:number;readonly model:Float32Array;
 readonly materialId:number;readonly material:GltfMaterialDescriptor;
 readonly doubleSided:boolean;readonly blend:boolean;readonly unsupportedPipeline:boolean;
}
export interface WorldGiPullingProductionCandidate {
 readonly sceneGeneration:number;readonly poseRevision:number;readonly sourceIdentity:WorldGiSceneSnapshotSource;
 readonly owner:WorldGiPullingSceneOwner;
 /** Counts original opaque triangle instances, not pixels or surface area. */
 readonly coverage:Readonly<{totalTriangles:number;selectedTriangles:number;unselectedTriangles:number;visibleCoverage:'unknown'}>;
 readonly stagingBytes:number;readonly aggregateReservationBytes:number;
 /** Fails after scene/pose/draw revision changes or disposal begins. */
 assertCurrent():void;
 markSubmitted():void;
 dispose():Promise<void>;
}
/** Opt-in adapter for a complete static OPAQUE production scene.
 * Default factor-only mode supports one material. texturedBaseColor explicitly
 * allows multiple base-color materials with UV0. MASK, BLEND, double-sided,
 * COLOR_0, missing normals, generated tangents, animated and morphed geometry
 * remain unsupported, never silently approximated.
 *
 * reserve(aggregate) is one logical ledger reservation covering current active,
 * candidate and retired resources + staging + owner through GPU retirement.
 * Source buffers never transfer. waitForRetirement must resolve only on fence
 * completion/device loss, including rejected fence. GPU error scopes require
 * serialization with all other device scope users. */
export async function prepareWorldGiPullingProductionCandidate(device:GPUDevice,source:WorldGiSceneSnapshotSource,
 draws:readonly WorldGiPullingProductionDraw[],options:{
 readonly sceneGeneration:number;readonly poseRevision:number;readonly staticScene:boolean;readonly completeBvhCoverage:boolean;
 /** Explicit opt-in to base-color-only textured materials with UV0. */
 readonly texturedBaseColor?:true;
 /** Diagnostic Lambert bounce uses geometric normals and MR diffuse fraction. */
 readonly geometricNormalMr?:true;
 /** Preserve verified production COLOR_0 for diagnostic material shading. */
 readonly allowVertexColors?:true;
 /** Emissive is independently validated by the diagnostic material owner. */
 readonly allowEmissive?:true;
 /** Opt in to bounded larger work; defaults remain capped at 20M. */
 readonly allowLargeWork?:true;
 readonly maxSamples:number;readonly maxCpuBytes:number;readonly maxGpuBytes:number;readonly maxAggregateBytes:number;
 readonly sceneReservedBytes:number;readonly maxWork:number;readonly radiance:GPUBuffer;readonly directLights:GPUBuffer;readonly pullingLayout:GPUBindGroupLayout;
 readonly isCurrent:()=>boolean;readonly validateDraw:(draw:WorldGiPullingProductionDraw)=>boolean;
 readonly signal?:AbortSignal;readonly yieldTurn?:()=>Promise<void>;readonly retainSource:()=>{release():void};
 readonly reserve:(aggregateBytes:number)=>{release():void};readonly waitForRetirement:()=>Promise<void>;
 readonly raceDeviceLoss:<T>(promise:Promise<T>)=>Promise<T>;
}):Promise<WorldGiPullingProductionCandidate>{
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!device||!source||!options||!Array.isArray(draws)||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||
    !draws.length||draws.length!==source.instances.length||draws.length>2048||!source.geometries.length||source.geometries.length>2048||
    source.maskDraws!==0||source.excludedBlendDraws!==0||options.staticScene!==true||options.completeBvhCoverage!==true||
    (options.geometricNormalMr===true&&options.texturedBaseColor!==true)||
    ((options.allowVertexColors===true||options.allowEmissive===true)&&options.geometricNormalMr!==true)||
    !safe(options.sceneGeneration,Number.MAX_SAFE_INTEGER)||!safe(options.poseRevision,Number.MAX_SAFE_INTEGER)||
    !safe(options.maxSamples,128)||!options.maxSamples||!safe(options.maxCpuBytes,0x7fffffff)||!safe(options.maxGpuBytes,0x7fffffff)||
    !safe(options.maxAggregateBytes,10*1024**3)||!safe(options.sceneReservedBytes,10*1024**3)||!safe(options.maxWork,options.allowLargeWork===true?200_000_000:20_000_000)||
    typeof options.isCurrent!=='function'||typeof options.validateDraw!=='function'||typeof options.reserve!=='function'||
    typeof options.retainSource!=='function'||typeof options.waitForRetirement!=='function'||typeof options.raceDeviceLoss!=='function')
  throw Error('invalid or unsupported pulling production scene');
 const ng=source.geometries.length,ni=draws.length;
 let stagingBytes=0,indexBytes=0,vertexChunks=0,indexChunks=0;
 for(const geometry of source.geometries){
  if(!geometry||!(geometry.positions instanceof Float32Array)||!geometry.positions.length||geometry.positions.length%3||
     !(geometry.indices instanceof Uint32Array)||!geometry.indices.length||geometry.indices.length%3)throw Error('invalid source geometry');
  stagingBytes+=geometry.positions.length/3*64;indexBytes+=geometry.indices.byteLength;
  vertexChunks+=Math.ceil((geometry.positions.length/3)/4096);indexChunks+=Math.ceil(geometry.indices.length/65536);
 }
 const adapterBytes=ng*128+ni*256,ownerCpu=ng*128+ni*256+options.maxSamples*528;
 const gpuUpper=stagingBytes+indexBytes+options.maxSamples*8+ni*32;
 const aggregate=options.sceneReservedBytes+stagingBytes+adapterBytes+ownerCpu+gpuUpper;
 // Every current() also rechecks up to ni production draws; charge these
 // checks conservatively for both staging and owner chunk boundaries.
 const work=stagingBytes/4*2+indexBytes/4+ng*2+ni*(8+ng*4+vertexChunks*3+indexChunks*2+2*Math.ceil(ng/32)+2*Math.ceil(ni/32))+options.maxSamples*130;
 if(!Number.isSafeInteger(aggregate)||!Number.isSafeInteger(work)||stagingBytes+adapterBytes+ownerCpu>options.maxCpuBytes||
    gpuUpper>options.maxGpuBytes||aggregate>options.maxAggregateBytes||work>options.maxWork)throw Error('pulling production budget exceeded');
 const current=()=>{if(options.signal?.aborted||!options.isCurrent()||draws.some(draw=>!options.validateDraw(draw)))throw new DOMException('Scene or draw changed','AbortError');};
 current();
 const reservation=options.reserve(aggregate);if(!reservation||typeof reservation.release!=='function')throw Error('invalid pulling production reservation');
 const abortable=<T>(promise:Promise<T>):Promise<T>=>{const signal=options.signal;if(!signal)return promise;return new Promise((resolve,reject)=>{
  const stop=()=>{signal.removeEventListener('abort',stop);reject(new DOMException('Scene changed','AbortError'));};
  if(signal.aborted){void promise.catch(()=>undefined);stop();return;}signal.addEventListener('abort',stop,{once:true});
  void promise.then(value=>{signal.removeEventListener('abort',stop);resolve(value);},error=>{signal.removeEventListener('abort',stop);reject(error);});
 });};
 let owner:WorldGiPullingSceneOwner|undefined,sourceLease:{release():void}|undefined;
 const release=()=>{try{sourceLease?.release();}finally{reservation.release();}};
 try{
  sourceLease=options.retainSource();if(!sourceLease||typeof sourceLease.release!=='function')throw Error('invalid pulling production lease');current();
  const geometryById=new Map(source.geometries.map(g=>[g.geometryId,g])),streamsById=new Map<number,WorldGiPullingSourceStream>();
  const albedo=new Map<number,readonly number[]>(),materials=new Map<number,GltfMaterialDescriptor>();let oneMaterial:number|undefined,materialIdentity:GltfMaterialDescriptor|undefined;
  for(let i=0;i<draws.length;i++){
   const draw:WorldGiPullingProductionDraw=draws[i]!,instance:WorldGiSceneSnapshotSource['instances'][number]=source.instances[i]!;
   const geometry=geometryById.get(instance.geometryId),p=draw.primitive,m=draw.material;
   if(!draw||!instance||!geometry||!draw.drawIdentity||typeof draw.drawIdentity!=='object'||!options.validateDraw(draw)||
      draw.instanceId!==instance.instanceId||draw.materialId!==geometry.materialId||!p||p.positions!==geometry.positions||p.indices!==geometry.indices||
      p.primitiveIndex!==geometry.primitiveId||p.materialIndex!==geometry.materialId||p.mode!==4||
      !(p.normals instanceof Float32Array)||p.normals.length!==p.positions.length||(!options.allowVertexColors&&p.attributes.COLOR_0!==undefined)||
      draw.doubleSided||draw.blend||draw.unsupportedPipeline||!m||m.sourceIndex!==draw.materialId||m.parameters.alphaMode!=='OPAQUE'||
      (!options.geometricNormalMr&&m.parameters.pbrMetallicRoughness.metallicFactor!==0)||
      !Number.isFinite(m.parameters.pbrMetallicRoughness.metallicFactor)||m.parameters.pbrMetallicRoughness.metallicFactor<0||m.parameters.pbrMetallicRoughness.metallicFactor>1||
      (!options.allowEmissive&&m.parameters.emissiveFactor.some(v=>v!==0))||
      (options.texturedBaseColor?Object.entries(m.textures).some(([key,value])=>key!=='baseColor'&&!(options.geometricNormalMr&&(key==='metallicRoughness'||key==='normal'))&&!(options.allowEmissive&&key==='emissive')&&!!value):Object.values(m.textures).some(Boolean))||
      draw.indexCount!==p.indices.length||!draw.vertex||!draw.index||!(draw.vertex.usage&GPUBufferUsage.VERTEX)||
      !(draw.index.usage&GPUBufferUsage.INDEX)||draw.vertex.size!==p.positions.length/3*64||draw.index.size!==p.indices.byteLength||
      !(draw.model instanceof Float32Array)||draw.model.length!==16||draw.model.some((v,j)=>!Object.is(v,instance.model[j])))
    throw Error('unsupported or mismatched pulling production draw');
   if(options.texturedBaseColor){
    const prior=materials.get(draw.materialId);if(prior&&prior!==m)throw Error('pulling material identity changed');materials.set(draw.materialId,m);
    const uv=p.attributes.TEXCOORD_0;
    if(m.textures.baseColor&&m.textures.baseColor.texCoord!==0)throw Error('textured pulling requires UV0 material');
    if(options.geometricNormalMr&&[m.textures.metallicRoughness,m.textures.normal].some(t=>t&&(t.texCoord!==0||t.colorSpace!=='linear')))
     throw Error('MR and normal textures require linear UV0');
    if(!uv||uv.count!==p.positions.length/3||uv.componentsPerElement!==2||uv.values.length!==uv.count*2||
       !((uv.componentType===5126&&!uv.normalized)||((uv.componentType===5121||uv.componentType===5123)&&uv.normalized)))throw Error('textured pulling requires supported UV0');
   }else if(oneMaterial===undefined){oneMaterial=draw.materialId;materialIdentity=m;}
   else if(oneMaterial!==draw.materialId||materialIdentity!==m)throw Error('factor-only pulling requires one material identity');
   const c=m.parameters.pbrMetallicRoughness.baseColorFactor;
   if(c.length!==4||[c[0],c[1],c[2]].some(v=>!Number.isFinite(v)||v!<0||v!>1))throw Error('invalid pulling material');
   albedo.set(draw.materialId,Object.freeze([c[0]!,c[1]!,c[2]!]));
   const existing=streamsById.get(geometry.geometryId);
   if(existing){const id=existing.rendererStreamIdentity as {vertex:GPUBuffer;index:GPUBuffer};
    if(existing.primitive!==p||id.vertex!==draw.vertex||id.index!==draw.index)throw Error('pulling shared stream changed');continue;}
   const uv=p.attributes.TEXCOORD_0?.values,tangent=p.attributes.TANGENT?.values,color=p.attributes.COLOR_0,count=p.positions.length/3;
   if(color&&(!(color.values instanceof Float64Array)||color.count!==count||(color.componentsPerElement!==3&&color.componentsPerElement!==4)||
      color.values.length!==count*color.componentsPerElement||!((color.componentType===5126&&!color.normalized)||
      ((color.componentType===5121||color.componentType===5123)&&color.normalized))))throw Error('invalid pulling COLOR_0');
   if((uv&&uv.length!==count*2)||(tangent&&tangent.length!==count*4))throw Error('invalid pulling production attributes');
   // Renderer currently calls createInterleavedGeometry(primitive) without
   // generatedTangents. Reconstruct identical 16f bytes without blocking on a
   // single full-scene allocation/loop; owner independently revalidates them.
   const vertices=new Float32Array(count*16);
   for(let start=0;start<count;start+=4096){
    current();const end=Math.min(start+4096,count);
    for(let v=start;v<end;v++){
     const at=v*16;vertices.set(p.positions.subarray(v*3,v*3+3),at);vertices.set(p.normals.subarray(v*3,v*3+3),at+3);
     if(uv){vertices[at+6]=uv[v*2]!;vertices[at+7]=uv[v*2+1]!;}
     if(tangent)for(let k=0;k<4;k++)vertices[at+8+k]=tangent[v*4+k]!;
     for(let c=0;c<4;c++){const value=color&&c<color.componentsPerElement?color.values[v*color.componentsPerElement+c]!:1;
      if(!Number.isFinite(value)||value<0||value>1)throw Error('invalid pulling COLOR_0 component');vertices[at+12+c]=value;}
    }
    if(end<count)await abortable((options.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0))))());
   }
   streamsById.set(geometry.geometryId,{geometryId:geometry.geometryId,primitive:p,vertices,indices:p.indices,
    rendererStreamIdentity:Object.freeze({vertex:draw.vertex,index:draw.index}),generatedTangents:false});
  }
  current();if(streamsById.size!==ng)throw Error('pulling geometry coverage incomplete');
  const streams=source.geometries.map(g=>{const stream=streamsById.get(g.geometryId);if(!stream)throw Error('pulling source geometry absent');return stream;});
  owner=await prepareWorldGiPullingScene(device,source,streams,{sceneGeneration:options.sceneGeneration,maxSamples:options.maxSamples,albedoByMaterial:albedo,
   ...(options.allowVertexColors?{allowVertexColors:true as const}:{}),...(options.allowLargeWork?{allowLargeWork:true as const}:{}),
   maxCpuBytes:options.maxCpuBytes-stagingBytes-adapterBytes,maxGpuBytes:options.maxGpuBytes,maxAggregateBytes:options.maxAggregateBytes,
   sceneReservedBytes:options.sceneReservedBytes+stagingBytes+adapterBytes,maxWork:options.maxWork,radiance:options.radiance,directLights:options.directLights,pullingLayout:options.pullingLayout,
   retainSource:()=>({release(){}}),reserve:()=>({release(){}}),isCurrent:()=>{try{current();return true;}catch{return false;}},
   signal:options.signal,yieldTurn:options.yieldTurn,waitForRetirement:options.waitForRetirement,raceDeviceLoss:options.raceDeviceLoss});
  current();if(owner.sourceIdentity!==source||owner.sceneGeneration!==options.sceneGeneration||owner.draws.length!==draws.length)throw Error('pulling owner identity changed');
  let disposing=false,disposeTask:Promise<void>|undefined;const candidateOwner=owner;owner=undefined;
  return Object.freeze({sceneGeneration:options.sceneGeneration,poseRevision:options.poseRevision,sourceIdentity:source,owner:candidateOwner,
   coverage:Object.freeze({totalTriangles:candidateOwner.lookup.selection.totalTriangles,selectedTriangles:candidateOwner.lookup.selection.selectedCount,
    unselectedTriangles:candidateOwner.lookup.selection.unselectedCount,visibleCoverage:'unknown' as const}),
   stagingBytes,aggregateReservationBytes:aggregate,
   assertCurrent(){if(disposing)throw Error('pulling candidate retired');current();},
   markSubmitted(){if(disposing)throw Error('pulling candidate retired');current();candidateOwner.markSubmitted();},
   dispose(){return disposeTask??=(async()=>{disposing=true;await candidateOwner.dispose();release();})();}});
 }catch(error){if(owner)await owner.dispose();release();throw error;}
}
