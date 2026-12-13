import { Matrix4 } from 'three';
import { composeScreenDiffuseShader } from '../src/terra/gi/screen/screen-diffuse-shader.ts';

const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{
  let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],errors:string[]=[];
  try{
   const adapter=await navigator.gpu?.requestAdapter();if(!adapter){status='skip';message='WebGPU unavailable';return;}
   device=await adapter.requestDevice();const d=device;d.addEventListener('uncapturederror',event=>errors.push(event.error.message));
   void d.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
   const depth=()=>{const t=d.createTexture({size:[2,2],format:'depth32float',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});textures.push(t);return t;};
   const occupied=depth(),background=depth();
   const sampled=()=>{const t=d.createTexture({size:[2,2],format:'rgba16float',usage:GPUTextureUsage.COPY_DST|GPUTextureUsage.TEXTURE_BINDING});textures.push(t);return t;};
   const normal=sampled(),source=sampled();
   // Left-column normals face away from the camera ray; right-column normals face it.
   const normals=new Uint16Array([0,0,0xbc00,0x3c00,0,0,0x3c00,0x3c00,0,0,0xbc00,0x3c00,0,0,0x3c00,0x3c00]);
   const radiance=new Uint16Array(Array(4).fill([0x4000,0x3800,0x3400,0x3c00]).flat());
   d.queue.writeTexture({texture:normal},normals,{bytesPerRow:16,rowsPerImage:2},[2,2]);
   d.queue.writeTexture({texture:source},radiance,{bytesPerRow:16,rowsPerImage:2},[2,2]);
   const near=.1,far=100,projection=new Float32Array([1,0,0,0,0,1,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
   const inverse=new Float32Array(new Matrix4().fromArray(projection).invert().toArray());
   const packed=new ArrayBuffer(144);new Float32Array(packed,0,16).set(projection);new Float32Array(packed,64,16).set(inverse);
   new Float32Array(packed,128,2).set([.26,.1]);new Uint32Array(packed,136,1)[0]=8;
   const uniform=d.createBuffer({size:144,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(uniform);d.queue.writeBuffer(uniform,0,packed);
   const outputBuffer=d.createBuffer({size:192,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});buffers.push(outputBuffer);
   const readback=d.createBuffer({size:192,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(readback);
   const depthValue=(far/(near-far)*-2+near*far/(near-far))/2;
   const depthShader=d.createShaderModule({code:`@vertex fn vertexMain(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
    var p=array<vec2<f32>,3>(vec2<f32>(-1.,-1.),vec2<f32>(3.,-1.),vec2<f32>(-1.,3.));
    return vec4<f32>(p[i],${depthValue},1.);
   }`});
   const depthPipeline=d.createRenderPipeline({layout:'auto',vertex:{module:depthShader,entryPoint:'vertexMain'},
    primitive:{topology:'triangle-list'},depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'always'}});
   const code=composeScreenDiffuseShader(/* wgsl */ `
    @group(0) @binding(0) var depthTex:texture_depth_2d;
    @group(0) @binding(1) var emptyTex:texture_depth_2d;
    @group(0) @binding(2) var normals:texture_2d<f32>;
    @group(0) @binding(3) var sources:texture_2d<f32>;
    @group(0) @binding(4) var<uniform> params:TerraScreenTraceParams;
    @group(0) @binding(5) var<storage,read_write> results:array<vec4<f32>>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
     if(id.x>=6u){return;}
     var p=params;var origin=vec3<f32>(0.,0.,-1.);var direction=vec3<f32>(0.,0.,-1.);
     if(id.x==1u){direction=vec3<f32>(1.,0.,0.);p.stepLength=2.;}
     if(id.x==2u){p.stepLength=.6;}
     if(id.x==3u){origin.x=-.2;}
     if(id.x==5u){origin.z=-1.95;p.stepLength=.1;}
     var hit=vec4<f32>(0.);
     if(id.x==4u){hit=terraTraceScreenDiffuse(emptyTex,normals,sources,p,origin,direction);}
     else{hit=terraTraceScreenDiffuse(depthTex,normals,sources,p,origin,direction);}
     let contribution=terraScreenBounceContribution(hit.rgb,vec3<f32>(0.,0.,-1.),vec3<f32>(0.,0.,-1.),1.0/3.141592653589793);
     results[id.x*2u]=hit;results[id.x*2u+1u]=vec4<f32>(terraResolveScreenBounce(contribution,vec3<f32>(.5),1u),1.);
    }`);
   d.pushErrorScope('validation');
   const shader=d.createShaderModule({label:'Terra SSGI traced diffuse numerical oracle',code});
   const compilation=await shader.getCompilationInfo();
   const issues=compilation.messages.filter(item=>item.type==='error');if(issues.length)throw Error('WGSL compilation: '+issues.map(item=>item.message).join(' | '));
   const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
   const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
    {binding:0,resource:occupied.createView()},{binding:1,resource:background.createView()},
    {binding:2,resource:normal.createView()},{binding:3,resource:source.createView()},
    {binding:4,resource:{buffer:uniform}},{binding:5,resource:{buffer:outputBuffer}}]});
   const encoder=d.createCommandEncoder();
   const write=encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:occupied.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
   write.setPipeline(depthPipeline);write.draw(3);write.end();
   const empty=encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:background.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});empty.end();
   const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(6);pass.end();
   encoder.copyBufferToBuffer(outputBuffer,0,readback,0,192);d.queue.submit([encoder.finish()]);
   await readback.mapAsync(GPUMapMode.READ);const values=new Float32Array(readback.getMappedRange().slice(0));readback.unmap();
   const gpuError=await d.popErrorScope();if(gpuError)throw Error(gpuError.message);
   const expected=[2,.5,.25,1,1,.25,.125,1];
   for(let i=0;i<expected.length;i++)if(Math.abs(values[i]!-expected[i]!)>1e-4)throw Error('Hit/bounce mismatch '+JSON.stringify({actual:Array.from(values.slice(0,8)),expected}));
   for(let caseIndex=1;caseIndex<6;caseIndex++){
    const actual=Array.from(values.slice(caseIndex*8,caseIndex*8+3));const flag=values[caseIndex*8+3];
    if(flag!==0||actual.some(v=>v!==0))throw Error('Unexpected non-hit '+JSON.stringify({caseIndex,actual,flag}));
   }
   await d.queue.onSubmittedWorkDone();await new Promise<void>(resolve=>setTimeout(resolve,0));if(errors.length)throw Error(errors.join(' | '));
   status='pass';message=JSON.stringify({hit:Array.from(values.slice(0,4)),bounce:Array.from(values.slice(4,8)),missCases:['offscreen','occluded','backface','background','first sample behind surface'],scope:'2×2 synthetic depth/normal/radiance GPU oracle, one diffuse hit, no public renderer integration'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device.destroy();}
   output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;button.disabled=false;}
 })();
};
