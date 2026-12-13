import {validateWorldGiOriginalUvPayload} from './world-gi-original-uv-validation.ts';
self.onmessage=(event:MessageEvent)=>{
 try{
  const value=event.data as {uv:Float32Array;indices:Uint32Array;geometry:Uint32Array};
  validateWorldGiOriginalUvPayload(value.uv,value.indices,value.geometry);
  self.postMessage({type:'ready',...value},{transfer:[value.uv.buffer,value.indices.buffer,value.geometry.buffer]});
 }catch(error){self.postMessage({type:'error',message:error instanceof Error?error.message:String(error)});}
};
