import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import { createTerraGltfPunctualPbrRendererPipeline } from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';

const result=document.querySelector<HTMLPreElement>('#result')!;
const EXT='KHR_lights_punctual';
const gltf={
  extensionsUsed:[EXT],
  extensions:{[EXT]:{lights:[{type:'point',color:[0.9,0.75,0.6],intensity:0.8,range:5}]}},
  nodes:[{extensions:{[EXT]:{light:0}}}],
};
const world=[new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,2,1])];
const BASE:[number,number,number]=[0.7,0.42,0.22];
const ROUGHNESS=0.55;
const LIGHTS_PER_BUFFER=1;
function bytes(values:readonly number[]):Uint8Array<ArrayBuffer>{
  const source=new Float32Array(values);
  const copy=new Uint8Array(new ArrayBuffer(source.byteLength));
  copy.set(new Uint8Array(source.buffer as ArrayBuffer));
  return copy;
}
function close(actual:number,expected:number,label:string):void{
  if(Math.abs(actual-expected)>0.012)throw new Error(`${label}: GPU ${actual}, CPU ${expected}`);
}
async function run():Promise<void>{
  if(!navigator.gpu)throw new Error('navigator.gpu unavailable');
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter)throw new Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice();
  let uncaptured='';
  const onError=(event:Event)=>{uncaptured=(event as GPUUncapturedErrorEvent).error.message;};
  device.addEventListener('uncapturederror',onError);
  void device.lost.then(info=>{if(info.reason!=='destroyed')uncaptured=`device lost: ${info.message}`;});
  let lights:Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>>|undefined;
  let vertex:GPUBuffer|undefined,scene:GPUBuffer|undefined,diffuseSh:GPUBuffer|undefined,material:GPUBuffer|undefined,model:GPUBuffer|undefined;
  let target:GPUTexture|undefined,readback:GPUBuffer|undefined;
  const fixtureTextures:GPUTexture[]=[];
  try{
    lights=await createGltfPunctualLightGpuBuffer(device,gltf,world,{capacity:LIGHTS_PER_BUFFER});
    const sceneLayout=device.createBindGroupLayout({label:'renderer fixture material group',entries:[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:96}},
      {binding:1,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:2,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}},
      {binding:3,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:4,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}},
      {binding:5,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:6,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}},
      {binding:7,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:8,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}},
      {binding:9,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:10,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering'}},
    ]});
    const modelLayout=device.createBindGroupLayout({label:'renderer fixture model group',entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:144}},
    ]});
    const pipeline=await createTerraGltfPunctualPbrRendererPipeline(device,{
      format:'rgba8unorm',materialLayout:sceneLayout,modelLayout,
      vertexBuffers:[{arrayStride:64,attributes:[
        {shaderLocation:0,offset:0,format:'float32x3'},
        {shaderLocation:1,offset:12,format:'float32x3'},
        {shaderLocation:2,offset:24,format:'float32x2'},
        {shaderLocation:3,offset:32,format:'float32x4'},
        {shaderLocation:4,offset:48,format:'float32x4'},
      ]}],
      alphaMode:'OPAQUE',
      depthStencil:undefined,
      label:'renderer builder standalone imported-light fixture',
    });
    const materialLayout=pipeline.pipeline.getBindGroupLayout(1);
    const actualModelLayout=pipeline.pipeline.getBindGroupLayout(2);
    const pixels=new Uint8Array([255,255,255,255]);
    const darkPixels=new Uint8Array([0,0,0,255]);
    const normalPixels=new Uint8Array([128,128,255,255]);
    const makeTexture=(label:string,pixel:Uint8Array)=> {
      const texture=device.createTexture({label,size:{width:1,height:1},format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
      fixtureTextures.push(texture);
      device.queue.writeTexture({texture},pixel,{bytesPerRow:4,rowsPerImage:1},{width:1,height:1});
      return texture;
    };
    const white=makeTexture('white material fixture texture',pixels);
    const black=makeTexture('black emissive fixture texture',darkPixels);
    const flatNormal=makeTexture('flat normal fixture texture',normalPixels);
    const sampler=device.createSampler({magFilter:'linear',minFilter:'linear'});
    const views={white:white.createView(),black:black.createView(),normal:flatNormal.createView()};
    scene=device.createBuffer({size:112,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    diffuseSh=device.createBuffer({size:160,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    material=device.createBuffer({size:160,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    model=device.createBuffer({size:144,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    const sceneValues=new Float32Array(28);
    sceneValues.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],0);
    sceneValues.set([0,0,3,0],16);
    sceneValues.set([0,0,0,0],20);
    sceneValues.set([0,0,0,0],24);
    device.queue.writeBuffer(scene,0,bytes(Array.from(sceneValues)));
    device.queue.writeBuffer(diffuseSh,0,new Uint8Array(new ArrayBuffer(160)));
    const materialValues=new Float32Array(40);
    materialValues.set([BASE[0],BASE[1],BASE[2],1],0);
    materialValues.set([0,0,0,1],4);
    materialValues.set([0,ROUGHNESS,0,1],8);
    materialValues.set([0,0.5,0,0],12);
    materialValues.set([1,0,0,0],16);
    materialValues.set([0,1,0,0],20);
    materialValues.set([1,0,0,0,0,1,0,0,1,0,0,0,0,1,0,0],24);
    device.queue.writeBuffer(material,0,bytes(Array.from(materialValues)));
    const modelValues=new Float32Array(36);
    modelValues.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],0);
    modelValues.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],16);
    modelValues.set([1,0,0,0],32);
    device.queue.writeBuffer(model,0,bytes(Array.from(modelValues)));
    const materialGroup=device.createBindGroup({layout:materialLayout,entries:[
      {binding:0,resource:{buffer:material}},{binding:1,resource:views.white},{binding:2,resource:sampler},
      {binding:3,resource:views.white},{binding:4,resource:sampler},{binding:5,resource:views.black},{binding:6,resource:sampler},
      {binding:7,resource:views.normal},{binding:8,resource:sampler},{binding:9,resource:views.white},{binding:10,resource:sampler},
    ]});
    const modelGroup=device.createBindGroup({layout:actualModelLayout,entries:[{binding:0,resource:{buffer:model}}]});
    const selection=pipeline.selectSceneBinding({sceneUniformBuffer:scene,diffuseShUniformBuffer:diffuseSh,lights});
    if(selection.lightingMode!=='punctual-direct')throw new Error('expected active punctual direct binding');
    const triangle=[
      -0.8,-0.8,0, 0,0,1, 0,0, 1,0,0,1, 1,1,1,1,
       0.8,-0.8,0, 0,0,1, 1,0, 1,0,0,1, 1,1,1,1,
       0.0, 0.8,0, 0,0,1, 0.5,1, 1,0,0,1, 1,1,1,1,
    ];
    vertex=device.createBuffer({size:triangle.length*4,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(vertex,0,bytes(triangle));
    target=device.createTexture({size:{width:16,height:16},format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
    const rowPitch=256;
    readback=device.createBuffer({size:rowPitch*16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const encoder=device.createCommandEncoder({label:'renderer API imported punctual PBR draw'});
    const pass=encoder.beginRenderPass({colorAttachments:[{view:target.createView(),clearValue:{r:0,g:0,b:0,a:1},loadOp:'clear',storeOp:'store'}]});
    pass.setPipeline(selection.pipeline);
    pass.setBindGroup(0,selection.sceneBindGroup);
    pass.setBindGroup(1,materialGroup);pass.setBindGroup(2,modelGroup);
    pass.setVertexBuffer(0,vertex);pass.draw(3);pass.end();
    encoder.copyTextureToBuffer({texture:target},{buffer:readback,bytesPerRow:rowPitch,rowsPerImage:16},{width:16,height:16});
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const bytesOut=new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const offset=8*rowPitch+8*4;
    const actual:[number,number,number]=[bytesOut[offset]!/255,bytesOut[offset+1]!/255,bytesOut[offset+2]!/255];
    const lightValues=adaptGltfPunctualLights(gltf,world);
    const expected=evaluateGltfPunctualPbrDirectSum(lightValues,[0,0,0],[0,0,1],[0,0,3],{
      baseColor:BASE,metallic:0,roughness:ROUGHNESS,
    });
    const clamped=expected.map(value=>Math.max(0,Math.min(1,value)));
    for(let i=0;i<3;i++)close(actual[i]!,clamped[i]!,`center raster RGB ${i}`);
    if(uncaptured)throw new Error(`uncaptured GPU error: ${uncaptured}`);
    result.textContent=`PASS · renderer pipeline builder compiled, scene group bound imported light buffer, and static PBR draw matched CPU at center pixel.\nmode=${selection.lightingMode}, gpu=[${actual.map(x=>x.toFixed(4)).join(', ')}], cpu=[${clamped.map(x=>x.toFixed(4)).join(', ')}]\nThis fixture uses a static triangle and direct-only pipeline; shadow, CSM, SSAO and other viewer gates remain caller-selected fallbacks.`;
  }finally{
    device.removeEventListener('uncapturederror',onError);
    vertex?.destroy();scene?.destroy();diffuseSh?.destroy();material?.destroy();model?.destroy();readback?.destroy();
    for(const texture of fixtureTextures) texture.destroy();
    target?.destroy();
    await lights?.dispose();
    device.destroy();
  }
}
void run().catch(error=>{result.textContent=`FAIL · ${String(error)}`;result.style.color='#ff9a9a';});
