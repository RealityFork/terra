import {createDirectionalShadowMap} from '../src/terra/lighting/shadows/directional-shadow.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let d:GPUDevice|undefined;const maps:Awaited<ReturnType<typeof createDirectionalShadowMap>>[]=[],tex:GPUTexture[]=[],buf:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  d=await adapter.requestDevice();const device=d;device.pushErrorScope('validation');
  const nearest=await createDirectionalShadowMap(device,{width:32,height:32,comparisonFilter:'nearest'});
  const linear=await createDirectionalShadowMap(device,{width:32,height:32,comparisonFilter:'linear'});maps.push(nearest,linear);
  const positions=new Float32Array([-1,-1,.4,0,-1,.4,-1,3,.4,0,-1,.4,0,3,.4,-1,3,.4]);
  const verts=device.createBuffer({size:positions.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});buf.push(verts);device.queue.writeBuffer(verts,0,positions);
  const shader=device.createShaderModule({code:`
@group(0) @binding(0) var shadow:texture_depth_2d;
@group(0) @binding(1) var compare:sampler_comparison;
struct Out {@builtin(position) p:vec4f}
@vertex fn vs(@builtin(vertex_index) i:u32)->Out{let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));var o:Out;o.p=vec4f(p[i],0,1);return o;}
@fragment fn fs(o:Out)->@location(0) vec4f{
 let u=select(select(.75,.5,o.p.x<2.0),.25,o.p.x<1.0);
 let v=textureSampleCompareLevel(shadow,compare,vec2f(u,.5),.5);return vec4f(v,v,v,1);
}`});
  const info=await shader.getCompilationInfo();if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join('; '));
  const pipeline=await device.createRenderPipelineAsync({layout:'auto',vertex:{module:shader,entryPoint:'vs'},fragment:{module:shader,entryPoint:'fs',targets:[{format:'rgba8unorm'}]}});
  const output=(map:typeof nearest)=>{const t=device.createTexture({size:[3,1],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});tex.push(t);
   const g=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:map.depthView},{binding:1,resource:map.comparisonSampler}]});
   const b=device.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buf.push(b);return {t,g,b};};
  const a=output(nearest),b=output(linear),id=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  const encoder=device.createCommandEncoder();
  for(const [map,target] of [[nearest,a],[linear,b]] as const){
   map.encodeCasters(encoder,verts,6,id);
   const pass=encoder.beginRenderPass({colorAttachments:[{view:target.t.createView(),loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:1}}]});
   pass.setPipeline(pipeline);pass.setBindGroup(0,target.g);pass.draw(3);pass.end();
   encoder.copyTextureToBuffer({texture:target.t},{buffer:target.b,bytesPerRow:256},[3,1]);
  }
  device.queue.submit([encoder.finish()]);await Promise.all([a.b.mapAsync(GPUMapMode.READ),b.b.mapAsync(GPUMapMode.READ)]);
  const av=new Uint8Array(a.b.getMappedRange().slice(0)),bv=new Uint8Array(b.b.getMappedRange().slice(0));a.b.unmap();b.b.unmap();
  const n=[av[0],av[4],av[8]],l=[bv[0],bv[4],bv[8]];
  if(l[0]!==0||l[2]!==255||!(l[1]!>60&&l[1]!<195)||!(n[1]===0||n[1]===255))
   throw Error('shadow interpolation mismatch '+JSON.stringify({n,l}));
  const error=await device.popErrorScope();if(error)throw Error(error.message);
  result.textContent='PASS: blocked, interpolated edge, lit: '+JSON.stringify({nearest:n,linear:l});
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{if(d)await d.queue.onSubmittedWorkDone().catch(()=>undefined);for(const m of maps)m.destroy();for(const b of buf)b.destroy();for(const t of tex)t.destroy();d?.destroy();button.disabled=false;}
})();};
