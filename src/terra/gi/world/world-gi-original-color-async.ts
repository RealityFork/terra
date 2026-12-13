import type {StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
type Entry={readonly geometryId:number;readonly primitive:StaticPrimitive};
type UvIdentity={readonly sourceIdentity:WorldGiSceneSnapshotSource;readonly sceneGeneration:number;readonly geometry:Uint32Array};
const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
const fixed=(a:ArrayBufferView)=>{const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)return false;
 try{new Uint8Array(b,0,0);return true;}catch{return false;}};

/** Source and UV metadata must be immutable under a caller-held scene lease.
 * This CPU/GPU payload uses the exact original UV vertexBase ordering. No live
 * buffers are transferred. The immutable lease and aggregate budget remain
 * held until release, which caller must delay until the consumer fence/loss. */
export async function snapshotWorldGiOriginalColors(source:WorldGiSceneSnapshotSource,entries:readonly Entry[],uv:UvIdentity,options:{
 readonly sceneGeneration:number;readonly maxBytes:number;readonly maxBufferBytes:number;readonly sceneReservedBytes:number;readonly maxWork:number;
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;readonly yieldTurn?:()=>Promise<void>;
 readonly reserve:(bytes:number)=>{release():void};readonly retainSource:()=>{release():void};
}):Promise<Readonly<{sourceIdentity:WorldGiSceneSnapshotSource;sceneGeneration:number;uvGeometryIdentity:Uint32Array;colors:Float32Array;
 readonly payloadBytes:number;readonly aggregateBytes:number;release():void}>>{
 if(!source||!uv||!options||!Array.isArray(source.geometries)||!Array.isArray(entries)||!source.geometries.length||
    source.geometries.length>4096||entries.length!==source.geometries.length||source.maskDraws!==0||
    uv.sourceIdentity!==source||uv.sceneGeneration!==options.sceneGeneration||!(uv.geometry instanceof Uint32Array)||
    uv.geometry.length!==source.geometries.length*8||!fixed(uv.geometry)||
    !safe(options.sceneGeneration,Number.MAX_SAFE_INTEGER)||!safe(options.maxBytes,10*1024**3)||
    !safe(options.maxBufferBytes,128*1024*1024)||options.maxBufferBytes<1||!safe(options.sceneReservedBytes,10*1024**3)||
    !safe(options.maxWork,100_000_000)||typeof options.isCurrent!=='function'||typeof options.reserve!=='function'||typeof options.retainSource!=='function')
  throw Error('invalid original color snapshot');
 const uvGeometry=uv.geometry;
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new DOMException('Scene changed','AbortError');
  if(uv.geometry!==uvGeometry||!fixed(uvGeometry)||uvGeometry.length!==source.geometries.length*8)throw Error('original UV geometry changed');};current();
 const byId=new Map<number,StaticPrimitive>();for(const e of entries){if(!e||!safe(e.geometryId,0x7fffffff)||!e.primitive||byId.has(e.geometryId))throw Error('invalid color geometry identity');byId.set(e.geometryId,e.primitive);}
 let vertices=0,indexBase=0;const seen=new Set<number>();
 for(let i=0;i<source.geometries.length;i++){
  const g=source.geometries[i]!,p=byId.get(g.geometryId),at=i*8;
  if(!g||seen.has(g.geometryId)||!p||p.positions!==g.positions||p.indices!==g.indices||p.primitiveIndex!==g.primitiveId||
     p.materialIndex!==g.materialId||!(g.positions instanceof Float32Array)||!fixed(g.positions)||!g.positions.length||g.positions.length%3||
     !(g.indices instanceof Uint32Array)||!fixed(g.indices)||!g.indices.length||g.indices.length%3||
     uv.geometry[at]!==g.geometryId||uv.geometry[at+1]!==indexBase||uv.geometry[at+2]!==vertices||
     uv.geometry[at+3]!==g.indices.length/3||uv.geometry[at+4]!==g.positions.length/3||uv.geometry[at+5]!==g.materialId||
     uv.geometry[at+6]!==0||uv.geometry[at+7]!==0)throw Error('original color geometry mismatch');
  seen.add(g.geometryId);const a=p.attributes.COLOR_0,n=g.positions.length/3;
  if(Object.hasOwn(p.attributes,'COLOR_0')&&!a)throw Error('uncertified absent COLOR_0');
  if(a&&(!(a.values instanceof Float64Array)||!fixed(a.values)||a.count!==n||
     (a.componentsPerElement!==3&&a.componentsPerElement!==4)||a.values.length!==n*a.componentsPerElement||
     !((a.componentType===5126&&!a.normalized)||((a.componentType===5121||a.componentType===5123)&&a.normalized))))
   throw Error('unsupported COLOR_0');
  vertices+=n;indexBase+=g.indices.length;
  if(!safe(vertices,8_000_000)||!safe(indexBase,24_000_000))throw Error('color vertex cap exceeded');
 }
 const payloadBytes=vertices*16,aggregateBytes=options.sceneReservedBytes+payloadBytes*3+source.geometries.length*128;
 if(!safe(aggregateBytes,options.maxBytes)||payloadBytes>options.maxBufferBytes||vertices*4>options.maxWork)
  throw Error('original color budget or work cap exceeded');
 const reservation=options.reserve(aggregateBytes);if(!reservation||typeof reservation.release!=='function')throw Error('invalid color reservation');
 let lease:{release():void}|undefined,released=false;
 const release=()=>{if(released)return;released=true;try{lease?.release();}finally{reservation.release();}};
 try{
  lease=options.retainSource();if(!lease||typeof lease.release!=='function')throw Error('invalid color source lease');current();
  const colors=new Float32Array(vertices*4),yieldTurn=options.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0)));
  const wait=<T>(promise:Promise<T>)=>{const signal=options.signal;if(!signal)return promise;return new Promise<T>((resolve,reject)=>{
   const abort=()=>{signal.removeEventListener('abort',abort);reject(new DOMException('Scene changed','AbortError'));};
   if(signal.aborted){void promise.catch(()=>undefined);abort();return;}signal.addEventListener('abort',abort,{once:true});
   void promise.then(v=>{signal.removeEventListener('abort',abort);resolve(v);},e=>{signal.removeEventListener('abort',abort);reject(e);});});};
  let base=0;
  for(let i=0;i<source.geometries.length;i++){
   const g=source.geometries[i]!,p=byId.get(g.geometryId)!,a=p.attributes.COLOR_0,count=g.positions.length/3;
   const position=g.positions,index=g.indices,values=a?.values;
   const check=()=>{current();if(g.positions!==position||g.indices!==index||p.positions!==position||p.indices!==index||p.attributes.COLOR_0!==a||
    position.length!==count*3||!fixed(position)||!fixed(index)||(a&&(!values||a.values!==values||values.length!==count*a.componentsPerElement||!fixed(values))))
    throw Error('original color source changed');};
   for(let start=0;start<count;start+=4096){
    check();const end=Math.min(count,start+4096);
    if(!a)colors.fill(1,(base+start)*4,(base+end)*4);
    else for(let v=start;v<end;v++)for(let k=0;k<4;k++){
     const x=k<a.componentsPerElement?values![v*a.componentsPerElement+k]!:1;
     if(!Number.isFinite(x)||x<0||x>1)throw Error('invalid COLOR_0 component');
     colors[(base+v)*4+k]=x;
    }
    if(end<count)await wait(yieldTurn());
   }
   check();base+=count;if(i+1<source.geometries.length)await wait(yieldTurn());
  }
  current();return Object.freeze({sourceIdentity:source,sceneGeneration:options.sceneGeneration,uvGeometryIdentity:uv.geometry,colors,payloadBytes,aggregateBytes,release});
 }catch(error){release();throw error;}
}
