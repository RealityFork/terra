import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { createTerraStaticDirectionalShadowResources, type TerraStaticDirectionalShadowResources } from '../src/terra/renderer/static/static-renderer-directional-shadow.ts';
import { fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';
import { packMaterial } from '../src/terra/renderer/static/static-renderer-material-rows.ts';
import { shadowSidednessFixture } from './terra-public-shadow-sidedness-fixture.ts';

const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const W = 64, px = 48, py = 32;
const linear = (v: number) => { const x=v/255; return x<=0.04045?x/12.92:((x+0.055)/1.055)**2.4; };
const projection = new Float32Array([2/3,0,0,0, 0,2/3,0,0, 0,0,-0.5,0, 0,0,0.7,1]);
const point = [(2*(px+0.5)/W-1)*1.5, (1-2*(py+0.5)/W)*1.5, 0] as const;
const light = [1.6,0,1] as const;
const center = [0,0,0] as const;
const radius = 3.6742346141747673;
const lightMatrix = fitTerraStaticDirectionalShadow(center,radius,light);

button.addEventListener('click', () => {
  button.disabled=true; output.dataset.state='running'; output.textContent='RUNNING';
  let timedOut=false;
  const run = async () => {
    let device: GPUDevice | undefined, renderer: TerraStaticGlbRenderer | undefined, shadow: TerraStaticDirectionalShadowResources | undefined;
    const owned: Array<{destroy():void}> = [];
    const errors: string[] = [];
    let status='fail', message='';
    try {
      if(!navigator.gpu) throw new Error('SKIP: WebGPU unavailable');
      const adapter=await navigator.gpu.requestAdapter();
      if(!adapter) throw new Error('SKIP: No WebGPU adapter');
      device=await adapter.requestDevice();
      const d=device;
      d.addEventListener('uncapturederror', event=>errors.push(event.error.message));
      void d.lost.then(info=>{if(info.reason!=='destroyed') errors.push('device lost: '+info.message);});
      const materialLayout=d.createBindGroupLayout({entries:[
        {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:160}},
        ...[1,3,5,7,9].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const,viewDimension:'2d' as const}})),
        ...[2,4,6,8,10].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}})),
      ]});
      const modelLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:'uniform',minBindingSize:144}}]});
      const makeBuffer=(size:number,usage:number) => {const b=d.createBuffer({size,usage});owned.push(b);return b;};
      const sceneBuffer=makeBuffer(112,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      const shBuffer=makeBuffer(160,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      const materialBuffer=makeBuffer(160,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      const modelBuffer=makeBuffer(144,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      const sceneData=new Float32Array(28);sceneData.set(projection);sceneData.set([0,0,5,1],16);d.queue.writeBuffer(sceneBuffer,0,sceneData);
      const model=new Float32Array(36);for(const i of [0,5,10,15,16,21,26,31,32]) model[i]=1;d.queue.writeBuffer(modelBuffer,0,model);
      const material=packMaterial({baseColorFactor:new Float32Array([0.8,0.8,0.8,1]),metallicFactor:0,roughnessFactor:1,
        emissiveFactor:new Float32Array([0,0,0]),alphaMode:'OPAQUE',alphaCutoff:0.5,doubleSided:false});
      d.queue.writeBuffer(materialBuffer,0,material.buffer as ArrayBuffer,material.byteOffset,material.byteLength);
      const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});owned.push(white);
      const normal=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});owned.push(normal);
      d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
      d.queue.writeTexture({texture:normal},new Uint8Array([128,128,255,255]),{bytesPerRow:4},[1,1]);
      const sampler=d.createSampler({magFilter:'linear',minFilter:'linear'});
      const materialGroup=d.createBindGroup({layout:materialLayout,entries:[
        {binding:0,resource:{buffer:materialBuffer}}, ...[1,3,5,7,9].map(binding=>({binding,resource:(binding===7?normal:white).createView()})),
        ...[2,4,6,8,10].map(binding=>({binding,resource:sampler})),
      ]});
      const modelGroup=d.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:modelBuffer}}]});
      shadow=await createTerraStaticDirectionalShadowResources(d,'rgba8unorm',512,{sceneBuffer,sceneBytes:112,shBuffer,shBytes:160,materialLayout,modelLayout});
      const lightData=new Float32Array(24);lightData.set(lightMatrix);
      const length=Math.hypot(...light);lightData.set(light.map(v=>v/length),16);lightData.set([1,1,1],20);d.queue.writeBuffer(shadow.lightBuffer,0,lightData);
      const p=[[-1.5,-1.5],[1.5,-1.5],[1.5,1.5],[-1.5,1.5]];
      const indices=[0,1,2,0,2,3];
      const world=new Float32Array(indices.flatMap(i=>[p[i]![0]!,p[i]![1]!,0]));
      const vertices=new Float32Array(indices.flatMap(i=>[p[i]![0]!,p[i]![1]!,0, 0,0,1, 0,0, 1,0,0,1, 1,1,1,1]));
      const worldBuffer=makeBuffer(world.byteLength,GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST);d.queue.writeBuffer(worldBuffer,0,world);
      const vertexBuffer=makeBuffer(vertices.byteLength,GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST);d.queue.writeBuffer(vertexBuffer,0,vertices);
      const color=d.createTexture({size:[W,W],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});owned.push(color);
      const depth=d.createTexture({size:[W,W],format:'depth24plus',usage:GPUTextureUsage.RENDER_ATTACHMENT});owned.push(depth);
      const read=makeBuffer(256,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
      const render = async (real:boolean) => {
        const enc=d.createCommandEncoder();shadow!.map.encodeCasters(enc,worldBuffer,real?6:0,lightMatrix,undefined,
          real?[{firstVertex:0,vertexCount:6,doubleSided:false,mirrored:false}]:[]);
        const pass=enc.beginRenderPass({colorAttachments:[{view:color.createView(),loadOp:'clear',storeOp:'store',clearValue:{r:0,g:0,b:0,a:1}}],
          depthStencilAttachment:{view:depth.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
        pass.setPipeline(shadow!.pipelines[0]!);pass.setBindGroup(0,shadow!.sceneGroup);pass.setBindGroup(1,materialGroup);
        pass.setBindGroup(2,modelGroup);pass.setBindGroup(3,shadow!.shadowGroup);pass.setVertexBuffer(0,vertexBuffer);pass.draw(6);pass.end();
        enc.copyTextureToBuffer({texture:color,origin:[px,py,0]},{buffer:read,bytesPerRow:256},[1,1]);d.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);const result=Array.from(new Uint8Array(read.getMappedRange()).slice(0,4));read.unmap();return result;
      };
      const clear=await render(false), real=await render(true);
      const compute=d.createShaderModule({code:`
struct Params { matrix:mat4x4<f32>, point:vec4<f32> };
@group(0) @binding(0) var depthMap:texture_depth_2d;
@group(0) @binding(1) var comparison:sampler_comparison;
@group(0) @binding(2) var<uniform> params:Params;
@group(0) @binding(3) var<storage,read_write> out:array<vec4<f32>,10>;
@compute @workgroup_size(1) fn main() {
  let clip=params.matrix*params.point;let ndc=clip.xyz/clip.w;
  let uv=vec2<f32>(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  let dims=vec2<f32>(textureDimensions(depthMap));let referenceDepth=ndc.z-0.001;
  out[0]=vec4<f32>(uv,ndc.z,referenceDepth);
  for(var y:i32 = -1;y<=1;y++){for(var x:i32 = -1;x<=1;x++){
    let tc=uv+vec2<f32>(f32(x),f32(y))/dims;
    let texel=vec2<i32>(floor(tc*dims));
    let z=textureLoad(depthMap,texel,0);
    let visibility=textureSampleCompareLevel(depthMap,comparison,tc,referenceDepth);
    out[u32((y+1)*3+x+1)+1u]=vec4<f32>(z,visibility,f32(texel.x),f32(texel.y));
  }}
}`});
      const pipeline=d.createComputePipeline({layout:'auto',compute:{module:compute,entryPoint:'main'}});
      const params=makeBuffer(80,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);const paramData=new Float32Array(20);paramData.set(lightMatrix);paramData.set([...point,1],16);d.queue.writeBuffer(params,0,paramData);
      const storage=makeBuffer(160,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC), map=makeBuffer(160,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
      const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:shadow.map.depthView},{binding:1,resource:shadow.map.comparisonSampler},{binding:2,resource:{buffer:params}},{binding:3,resource:{buffer:storage}}]});
      const encoder=d.createCommandEncoder();const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(1);pass.end();encoder.copyBufferToBuffer(storage,0,map,0,160);d.queue.submit([encoder.finish()]);
      await map.mapAsync(GPUMapMode.READ);const values=Array.from(new Float32Array(map.getMappedRange()).slice());map.unmap();
      renderer=await createTerraStaticGlbRenderer(canvas,{device:d,format:'rgba8unorm',directLighting:'bounded'});
      await renderer.setScene(shadowSidednessFixture({mask:true,back:false,mirrored:false,doubleSided:false,noCaster:true}));
      renderer.render({viewProjectionMatrix:projection,cameraPosition:[0,0,5]},{directLights:[{kind:'directional',light:{directionToLight:light,irradiance:[1,1,1]}}]});
      await d.queue.onSubmittedWorkDone();
      const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(v=>v?resolve(v):reject(new Error('canvas PNG unavailable')),'image/png'));
      const bitmap=await createImageBitmap(blob);const scratch=document.createElement('canvas');scratch.width=W;scratch.height=W;
      const context=scratch.getContext('2d');if(!context) throw new Error('2D capture unavailable');context.drawImage(bitmap,0,0);bitmap.close();
      const direct=Array.from(context.getImageData(px,py,1,1).data);
      const taps=Array.from({length:9},(_,i)=>({depth:values[4+i*4],visibility:values[5+i*4],x:values[6+i*4],y:values[7+i*4]}));
      const vis=taps.reduce((sum,t)=>sum+t.visibility!,0)/9;
      if(!values.every(Number.isFinite)||taps.some(t=>t.visibility!==0&&t.visibility!==1)||clear[0]!<=real[0]!||vis>=1)
        throw new Error('Expected measurable self-shadow and finite tap samples: '+JSON.stringify({clear,real,values}));
      if(Math.abs(linear(clear[0]!)-linear(direct[0]!))>0.03) throw new Error('Clear shadow receiver differs from public direct: '+JSON.stringify({clear,direct}));
      await new Promise<void>(resolve=>setTimeout(resolve,0));if(errors.length) throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({point,light,center,radius,lightMatrix:Array.from(lightMatrix),clear,real,direct,
        linear:{clear:linear(clear[0]!),real:linear(real[0]!),direct:linear(direct[0]!)},uv:values.slice(0,2),receiverDepth:values[2],referenceDepth:values[3],taps,meanVisibility:vis,
        scope:'production shadow receiver + caster; test-only tap compute; public direct uses PNG capture. Not a bias recommendation.'},null,2);
    } catch(error) {
      const detail=String(error instanceof Error?error.message:error);
      status=detail.startsWith('SKIP:')?'skip':'fail';
      message=(status==='skip'?detail:String(error instanceof Error?error.stack??error.message:error))+(errors.length?'\\nGPU: '+errors.join(' | '):'');
    }
    finally {try {await renderer?.dispose();await device?.queue.onSubmittedWorkDone();shadow?.destroy();for(const item of owned)item.destroy();device?.destroy();} catch(e){status='fail';message+='\\nCleanup failed: '+String(e);} }
    if(timedOut){output.dataset.state='fail';output.textContent='FAIL: timed out; late work settled.\\n'+status.toUpperCase()+': '+message;}
    else {output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;}
  };
  const pending=run();let timer=0;
  void Promise.race([pending,new Promise<void>(resolve=>{timer=window.setTimeout(()=>{timedOut=true;output.dataset.state='fail';output.textContent='FAIL: timed out; cleanup remains pending';resolve();},60000);})])
    .then(()=>{clearTimeout(timer);void pending.then(()=>{button.disabled=false;});});
});
