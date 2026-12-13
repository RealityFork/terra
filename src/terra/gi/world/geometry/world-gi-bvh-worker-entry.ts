import {buildWorldGiBvhInWorker, type WorldGiBvhInput, type WorldGiBvhLimits} from './world-gi-bvh-builder.ts';
interface Scope { onmessage:((e:{data:unknown})=>void)|null;postMessage(message:unknown,transfer:Transferable[]):void }
const scope=globalThis as unknown as Scope;
if(typeof document==='undefined'&&typeof scope.postMessage==='function'){
 scope.onmessage=event=>{
  const request=event.data as {type?:unknown;input?:WorldGiBvhInput;limits?:WorldGiBvhLimits}|null;
  if(request?.type!=='build'||!request.input||!request.limits)return;
  try{
   const result=buildWorldGiBvhInWorker(request.input,request.limits);
   const buffers:Transferable[]=[result.nodes,result.triangleOrder.buffer as ArrayBuffer,result.instanceOrder.buffer as ArrayBuffer];
   for(const g of result.geometries)buffers.push(g.positions.buffer as ArrayBuffer,g.indices.buffer as ArrayBuffer);
   for(const i of result.instances)buffers.push(i.model.buffer as ArrayBuffer,i.inverseModel.buffer as ArrayBuffer);
   scope.postMessage({type:'result',result},buffers);
  }catch(error){scope.postMessage({type:'error',message:error instanceof Error?error.message:String(error)},[]);}
 };
}
