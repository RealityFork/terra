import {createStaticRendererHdrToneMap} from '../src/terra/renderer/static/static-renderer-hdr-tonemap.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let d:GPUDevice|undefined;const tex:GPUTexture[]=[],buf:GPUBuffer[]=[];
 let plain:Awaited<ReturnType<typeof createStaticRendererHdrToneMap>>|undefined,aa:Awaited<ReturnType<typeof createStaticRendererHdrToneMap>>|undefined;
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  d=await adapter.requestDevice();const device=d;device.pushErrorScope('validation');
  const image=device.createTexture({size:[5,3],format:'rgba32float',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});tex.push(image);
  const pixels=new Float32Array(5*3*4);for(let y=0;y<3;y++)for(let x=0;x<5;x++){
   const v=x<2?0:4,i=(y*5+x)*4;pixels.set([v,v,v,1],i);
  }
  device.queue.writeTexture({texture:image},pixels,{bytesPerRow:80},[5,3]);
  const output=()=>{const t=device.createTexture({size:[5,3],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});tex.push(t);return t;};
  const no=output(),yes=output();
  plain=await createStaticRendererHdrToneMap(device,'rgba8unorm');
  aa=await createStaticRendererHdrToneMap(device,'rgba8unorm',true);
  const a=device.createBuffer({size:768,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  const b=device.createBuffer({size:768,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buf.push(a,b);
  const encoder=device.createCommandEncoder();plain.encode(encoder,image.createView(),no.createView());aa.encode(encoder,image.createView(),yes.createView());
  encoder.copyTextureToBuffer({texture:no},{buffer:a,bytesPerRow:256},[5,3]);
  encoder.copyTextureToBuffer({texture:yes},{buffer:b,bytesPerRow:256},[5,3]);device.queue.submit([encoder.finish()]);
  await Promise.all([a.mapAsync(GPUMapMode.READ),b.mapAsync(GPUMapMode.READ)]);
  const before=new Uint8Array(a.getMappedRange().slice(0)),after=new Uint8Array(b.getMappedRange().slice(0));a.unmap();b.unmap();
  const get=(pixels:Uint8Array,x:number)=>pixels[256+x*4]!;
  if(!(get(after,1)>get(before,1)&&get(after,2)<get(before,2)&&get(after,0)===get(before,0)&&get(after,4)===get(before,4)))
   throw Error('edge or uniform result incorrect '+JSON.stringify({before:[0,1,2,4].map(x=>get(before,x)),after:[0,1,2,4].map(x=>get(after,x))}));
  const error=await device.popErrorScope();if(error)throw Error(error.message);
  result.textContent='PASS: AA smooths the HDR edge and preserves flat pixels: '+JSON.stringify({before:[0,1,2,4].map(x=>get(before,x)),after:[0,1,2,4].map(x=>get(after,x))});
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await Promise.allSettled([plain?.dispose(),aa?.dispose()]);for(const b of buf)b.destroy();for(const t of tex)t.destroy();d?.destroy();button.disabled=false;}
})();};
