import {buildWorldGiBvhInWorker,type WorldGiBvhInput,type WorldGiBvhLimits} from './world-gi-bvh-builder.ts';
import {packWorldGiBvh} from './world-gi-bvh-pack.ts';
interface Scope {onmessage:((e:{data:unknown})=>void)|null;postMessage(message:unknown,transfer:Transferable[]):void}
const scope=globalThis as unknown as Scope;
if(typeof document==='undefined'&&typeof scope.postMessage==='function'){
 scope.onmessage=event=>{
  const r=event.data as {type?:unknown;input?:WorldGiBvhInput;limits?:WorldGiBvhLimits;maxPackedBytes?:number;maxBufferBytes?:number}|null;
  if(r?.type!=='build-pack'||!r.input||!r.limits||r.maxPackedBytes===undefined||r.maxBufferBytes===undefined)return;
  try{
   const snapshot=buildWorldGiBvhInWorker(r.input,r.limits);
   const result=packWorldGiBvh(snapshot,{maxBytes:r.maxPackedBytes,maxBufferBytes:r.maxBufferBytes});
   scope.postMessage({type:'result',result},[result.nodes,result.triangleOrder,result.instanceOrder,result.geometries,result.positions,result.indices,result.instances]);
  }catch(error){scope.postMessage({type:'error',message:error instanceof Error?error.message:String(error)},[]);}
 };
}
