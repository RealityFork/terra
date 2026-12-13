/** Versioned binary cache for static GI. It stores prepared data only; it does
 * not bake, validate scene semantics or claim that dynamic lighting is baked. */
export interface BakedGiCacheData {
 key:string;coefficientScale:number;atlasWidth:number;atlasHeight:number;bankCount:number;
 /** GPU ABI: PatchInfo[4 u32], MipInfo[8 u32]. */
 patchInfo:Uint32Array;mipInfo:Uint32Array;renderGeometry:Uint8Array;atlasFp16:Uint16Array;
}
const HEADER=80,VERSION=1,MAGIC=0x43494754;
function validate(data:BakedGiCacheData){
 if(!/^[0-9a-f]{64}$/.test(data.key)||!Number.isFinite(data.coefficientScale)||data.coefficientScale<=0||
  !Number.isSafeInteger(data.atlasWidth)||data.atlasWidth<1||!Number.isSafeInteger(data.atlasHeight)||data.atlasHeight<1||
  !Number.isSafeInteger(data.bankCount)||data.bankCount<1||!(data.patchInfo instanceof Uint32Array)||data.patchInfo.length%4||
  !(data.mipInfo instanceof Uint32Array)||data.mipInfo.length%8||!(data.renderGeometry instanceof Uint8Array)||
  !(data.atlasFp16 instanceof Uint16Array)||
  data.atlasFp16.length!==data.atlasWidth*data.atlasHeight*data.bankCount*7*4)
  throw new TypeError('invalid baked GI cache data');
}
export function serializeGI(data:BakedGiCacheData):Uint8Array {
 validate(data);
 const total=HEADER+data.patchInfo.byteLength+data.mipInfo.byteLength+data.renderGeometry.length+data.atlasFp16.byteLength;
 if(!Number.isSafeInteger(total)||total>0xffffffff)throw new RangeError('GI cache exceeds binary format limits');
 const out=new Uint8Array(total),view=new DataView(out.buffer);
 view.setUint32(0,MAGIC,true);view.setUint32(4,VERSION,true);view.setUint32(8,total,true);view.setFloat64(12,data.coefficientScale,true);
 view.setUint32(20,data.atlasWidth,true);view.setUint32(24,data.atlasHeight,true);view.setUint32(28,data.bankCount,true);
 view.setUint32(32,data.patchInfo.length,true);view.setUint32(36,data.mipInfo.length,true);view.setUint32(40,data.renderGeometry.length,true);
 view.setUint32(44,data.atlasFp16.length,true);
 for(let i=0;i<32;i++)out[48+i]=parseInt(data.key.slice(i*2,i*2+2),16);
 let offset=HEADER;
 for(const v of data.patchInfo){view.setUint32(offset,v,true);offset+=4;}
 for(const v of data.mipInfo){view.setUint32(offset,v,true);offset+=4;}
 out.set(data.renderGeometry,offset);offset+=data.renderGeometry.length;
 for(const v of data.atlasFp16){view.setUint16(offset,v,true);offset+=2;}
 return out;
}
export function deserializeGI(bytes:Uint8Array,expectedKey?:string):BakedGiCacheData {
 if(!(bytes instanceof Uint8Array)||bytes.byteLength<HEADER)throw new Error('truncated GI cache');
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
 if(view.getUint32(0,true)!==MAGIC||view.getUint32(4,true)!==VERSION||view.getUint32(8,true)!==bytes.byteLength)throw new Error('invalid GI cache header');
 const patchCount=view.getUint32(32,true),mipCount=view.getUint32(36,true),geometrySize=view.getUint32(40,true),atlasCount=view.getUint32(44,true);
 const total=HEADER+4*patchCount+4*mipCount+geometrySize+2*atlasCount;
 if(total!==bytes.byteLength||patchCount%4||mipCount%8)throw new Error('invalid GI cache section lengths');
 const key=Array.from(bytes.slice(48,80),x=>x.toString(16).padStart(2,'0')).join('');
 if(expectedKey!==undefined&&expectedKey!==key)throw new Error('GI cache key mismatch');
 let offset=HEADER;const patches=new Uint32Array(patchCount),mips=new Uint32Array(mipCount);
 for(let i=0;i<patchCount;i++,offset+=4)patches[i]=view.getUint32(offset,true);
 for(let i=0;i<mipCount;i++,offset+=4)mips[i]=view.getUint32(offset,true);
 const geometry=bytes.slice(offset,offset+geometrySize);offset+=geometrySize;
 const atlas=new Uint16Array(atlasCount);for(let i=0;i<atlasCount;i++,offset+=2)atlas[i]=view.getUint16(offset,true);
 const result:BakedGiCacheData={key,coefficientScale:view.getFloat64(12,true),atlasWidth:view.getUint32(20,true),
  atlasHeight:view.getUint32(24,true),bankCount:view.getUint32(28,true),patchInfo:patches,mipInfo:mips,renderGeometry:geometry,atlasFp16:atlas};
 validate(result);return result;
}
type Canonical=null|boolean|number|string|Canonical[]|{[key:string]:Canonical};
function canonicalize(value:Canonical):string {
 if(value===null||typeof value==='boolean'||typeof value==='string')return JSON.stringify(value);
 if(typeof value==='number'){if(!Number.isFinite(value))throw new TypeError('non-finite bake parameter');return JSON.stringify(value);}
 if(Array.isArray(value))return '['+value.map(canonicalize).join(',')+']';
 if(typeof value!=='object'||Object.getPrototypeOf(value)!==Object.prototype)throw new TypeError('bake parameters must be plain JSON data');
 return '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+canonicalize(value[k]!)).join(',')+'}';
}
/** Hash names, bytes and all supplied settings. Callers must include geometry,
 * materials, lights, environment, algorithm version and every bake parameter. */
export async function hashSceneAndBakeParameters(files:readonly {name:string;bytes:Uint8Array}[],parameters:Canonical):Promise<string>{
 const encoder=new TextEncoder(),seen=new Set<string>(),chunks:Uint8Array[]=[];
 for(const file of [...files].sort((a,b)=>a.name.localeCompare(b.name))){
  if(!file.name||seen.has(file.name)||!(file.bytes instanceof Uint8Array))throw new TypeError('invalid scene resource');
  seen.add(file.name);const name=encoder.encode(file.name),header=new Uint8Array(8),v=new DataView(header.buffer);
  v.setUint32(0,name.length,true);v.setUint32(4,file.bytes.length,true);chunks.push(header,name,file.bytes);
 }
 const config=encoder.encode(canonicalize(parameters)),header=new Uint8Array(4);new DataView(header.buffer).setUint32(0,config.length,true);chunks.push(header,config);
 const total=chunks.reduce((sum,x)=>sum+x.length,0);if(!Number.isSafeInteger(total)||total>0xffffffff)throw new RangeError('scene hash input too large');
 const bytes=new Uint8Array(total);let offset=0;for(const c of chunks){bytes.set(c,offset);offset+=c.length;}
 const digest=await crypto.subtle.digest('SHA-256',bytes.buffer);
 return Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');
}
function openDatabase():Promise<IDBDatabase>{
 return new Promise((resolve,reject)=>{const r=indexedDB.open('terra-baked-gi',1);
  r.onupgradeneeded=()=>{if(!r.result.objectStoreNames.contains('gi'))r.result.createObjectStore('gi');};
  r.onerror=()=>reject(r.error);r.onsuccess=()=>resolve(r.result);});
}
export async function saveGIToIndexedDB(data:BakedGiCacheData):Promise<void>{
 const bytes=serializeGI(data),db=await openDatabase();
 try{await new Promise<void>((resolve,reject)=>{const tx=db.transaction('gi','readwrite');tx.objectStore('gi').put(bytes,data.key);
  tx.oncomplete=()=>resolve();tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error??Error('GI cache transaction aborted'));});}
 finally{db.close();}
}
export async function loadGIFromIndexedDB(key:string):Promise<BakedGiCacheData|null>{
 if(!/^[0-9a-f]{64}$/.test(key))throw new TypeError('invalid GI cache key');
 const db=await openDatabase();
 try{const bytes=await new Promise<unknown>((resolve,reject)=>{const tx=db.transaction('gi','readonly'),r=tx.objectStore('gi').get(key);
  r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);tx.onabort=()=>reject(tx.error??Error('GI cache transaction aborted'));});
  if(bytes===undefined)return null;if(!(bytes instanceof Uint8Array))throw new Error('invalid GI cache record');
  return deserializeGI(bytes,key);
 }finally{db.close();}
}
