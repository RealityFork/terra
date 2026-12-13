import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { createTerraPatchGiPbrRasterShader } from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';

function align4(n:number):number{return Math.ceil(n/4)*4;}
function buildGlb():Uint8Array{
  const p=new Float32Array([-1,-1,0,3,-1,0,-1,3,0]),bin=new Uint8Array(p.buffer.slice(0));
  const material={
    pbrMetallicRoughness:{baseColorFactor:[0.7,0.5,0.3,1],metallicFactor:0,roughnessFactor:0.5},
    emissiveFactor:[0.2,0.5,1],alphaMode:'OPAQUE',
    extensions:{[KHR_MATERIALS_EMISSIVE_STRENGTH]:{emissiveStrength:8}},
  };
  const doc={
    asset:{version:'2.0',generator:'Terra static renderer emissive strength GPU fixture'},
    extensionsUsed:[KHR_MATERIALS_EMISSIVE_STRENGTH],
    extensionsRequired:[KHR_MATERIALS_EMISSIVE_STRENGTH],
    buffers:[{byteLength:bin.byteLength}],bufferViews:[{buffer:0,byteOffset:0,byteLength:bin.byteLength}],
    accessors:[{bufferView:0,componentType:5126,count:3,type:'VEC3',min:[-1,-1,0],max:[3,3,0]}],
    meshes:[{primitives:[{attributes:{POSITION:0},material:0}]}],
    nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0,materials:[material],
  };
  const json=new TextEncoder().encode(JSON.stringify(doc)),jl=align4(json.byteLength),bl=align4(bin.byteLength),total=12+8+jl+8+bl;
  const out=new Uint8Array(total),v=new DataView(out.buffer);
  v.setUint32(0,0x46546c67,true);v.setUint32(4,2,true);v.setUint32(8,total,true);v.setUint32(12,jl,true);v.setUint32(16,0x4e4f534a,true);
  out.fill(0x20,20,20+jl);out.set(json,20);const o=20+jl;v.setUint32(o,bl,true);v.setUint32(o+4,0x004e4942,true);out.set(bin,o+8);return out;
}
function identity4():Float32Array{return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);}
function baseMaterial(strength:number):Float32Array{
  const rows=[1,0,0,0,0,1,0,0];
  return new Float32Array([0.7,0.5,0.3,1,0.2,0.5,1,strength,0,0.5,0,1,0,0.5,1,0,...rows,...rows,...rows]);
}
function half(bits:number):number{const s=bits&0x8000?-1:1,e=bits>>>10&31,f=bits&1023;if(e===0)return s*Math.pow(2,-14)*f/1024;if(e===31)return f===0?s*Infinity:NaN;return s*Math.pow(2,e-15)*(1+f/1024);}
function assertRgb(gpu:number[],expected:number[],label:string):void{for(let i=0;i<3;i++){const tol=0.003+Math.abs(expected[i]!)*0.002;if(!Number.isFinite(gpu[i])||Math.abs(gpu[i]!-expected[i]!)>tol)throw new Error(label+' channel '+i+': GPU='+gpu[i]+' expected='+expected[i]+' tol='+tol);}}
async function compile(module:GPUShaderModule):Promise<void>{const info=await module.getCompilationInfo(),errs=info.messages.filter(m=>m.type==='error');if(errs.length)throw new Error(errs.map(m=>'line '+m.lineNum+': '+m.message).join('; '));}
export async function runTerraStaticRendererEmissiveStrengthGpuFixture():Promise<string>{
  if(!navigator.gpu)throw new Error('navigator.gpu is unavailable');
  const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw new Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice(),buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];
  try{
    const parsed=parseGLB(buildGlb());
    const scene=parseStaticSceneGLB(buildGlb(),undefined,{emissiveStrengthHandling:'external'});
    const material=prepareTerraStaticRendererEmissiveMaterial(scene.materials[0]!);
    const shaders=[terraViewerShader,createTerraPatchGiPbrRasterShader()];
    const modules=shaders.map((code,i)=>device.createShaderModule({label:i===0?'public static PBR emissive':'public static opt-in GI PBR emissive',code}));
    await Promise.all(modules.map(compile));
    const sceneLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:112}},
      {binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:160}},
    ]});
    const materialLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:160}},
      ...[1,3,5,7,9].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const,viewDimension:'2d' as const}})),
      ...[2,4,6,8,10].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}})),
    ]});
    const modelLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:'uniform',minBindingSize:144}}]});
    const giLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage',minBindingSize:16}}]});
    const layouts=[
      device.createPipelineLayout({bindGroupLayouts:[sceneLayout,materialLayout,modelLayout]}),
      device.createPipelineLayout({bindGroupLayouts:[sceneLayout,materialLayout,modelLayout,giLayout]}),
    ];
    const attributes=[
      {shaderLocation:0,offset:0,format:'float32x3' as const},{shaderLocation:1,offset:12,format:'float32x3' as const},
      {shaderLocation:2,offset:24,format:'float32x2' as const},{shaderLocation:3,offset:32,format:'float32x4' as const},
      {shaderLocation:4,offset:48,format:'float32x4' as const},
    ];
    device.pushErrorScope('validation');
    const pipelines=modules.map((module,i)=>device.createRenderPipeline({
      label:i===0?'public static PBR':'public static opt-in GI PBR',
      layout:layouts[i]!,
      vertex:{module,entryPoint:'vertexMain',buffers:i===1?[
        {arrayStride:64,attributes},
        {arrayStride:4,attributes:[{shaderLocation:5,offset:0,format:'uint32' as const}]},
      ]:[{arrayStride:64,attributes}]},
      fragment:{module,entryPoint:'fragmentMain',targets:[{format:'rgba16float'}]},
      primitive:{topology:'triangle-list'},
    }));
    const pipelineError=await device.popErrorScope();if(pipelineError)throw new Error('static emissive pipeline rejected: '+pipelineError.message);
    const makeBuffer=(label:string,data:Float32Array,usage:GPUBufferUsageFlags)=>{
      const b=device.createBuffer({label,size:data.byteLength,usage:usage|GPUBufferUsage.COPY_DST});buffers.push(b);device.queue.writeBuffer(b,0,data);return b;
    };
    const sceneData=new Float32Array(28);sceneData.set(identity4(),0);sceneData.set([0,0,2,1],16);sceneData.set([0,0,2,10],20);sceneData.set([0,0,0,1],24);
    const sceneBuffer=makeBuffer('scene',sceneData,GPUBufferUsage.UNIFORM),shBuffer=makeBuffer('disabled SH',new Float32Array(40),GPUBufferUsage.UNIFORM);
    const materialBuffer=device.createBuffer({label:'160-byte static material',size:160,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(materialBuffer);
    const modelData=new Float32Array(36);modelData.set(identity4(),0);modelData.set(identity4(),16);modelData.set([1,0,0,0],32);
    const modelBuffer=makeBuffer('model',modelData,GPUBufferUsage.UNIFORM);
    const group0=device.createBindGroup({layout:sceneLayout,entries:[{binding:0,resource:{buffer:sceneBuffer}},{binding:1,resource:{buffer:shBuffer}}]});
    const materialTextures=Array.from({length:5},(_,i)=>{
      const t=device.createTexture({size:[1,1,1],format:i===0||i===2?'rgba8unorm-srgb':'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(t);
      device.queue.writeTexture({texture:t},new Uint8Array(i===3?[128,128,255,255]:[255,255,255,255]),{bytesPerRow:4,rowsPerImage:1},[1,1,1]);return t;
    });
    const samplers=Array.from({length:5},()=>device.createSampler({minFilter:'nearest',magFilter:'nearest'}));
    const group1=device.createBindGroup({layout:materialLayout,entries:[
      {binding:0,resource:{buffer:materialBuffer}},
      ...materialTextures.flatMap((t,i)=>[{binding:1+i*2,resource:t.createView()},{binding:2+i*2,resource:samplers[i]!}]),
    ]});
    const group2=device.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:modelBuffer}}]});
    const vertices=new Float32Array([
      -1,-1,0,0,0,1,0,0,1,0,0,1,1,1,1,1, 3,-1,0,0,0,1,1,0,1,0,0,1,1,1,1,1,
      -1,3,0,0,0,1,0,1,1,0,0,1,1,1,1,1,
    ]);
    const vertexBuffer=makeBuffer('GLB fullscreen triangle',vertices,GPUBufferUsage.VERTEX);
    const patchIndexBuffer=device.createBuffer({label:'GI patch sentinel',size:12,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});buffers.push(patchIndexBuffer);
    device.queue.writeBuffer(patchIndexBuffer,0,new Uint32Array([0,0,0]));
    const giData=makeBuffer('GI radiance',new Float32Array([0.1,0.2,0.3,1]),GPUBufferUsage.STORAGE);
    const giGroup=device.createBindGroup({layout:giLayout,entries:[{binding:0,resource:{buffer:giData}}]});
    const output=device.createTexture({size:[1,1,1],format:'rgba16float',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});textures.push(output);
    const readback=device.createBuffer({size:256,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(readback);
    device.queue.writeBuffer(materialBuffer,0,baseMaterial(material.strength));
    const results:number[][]=[];
    for(let variant=0;variant<2;variant++){
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pipelines[variant]!);pass.setBindGroup(0,group0);pass.setBindGroup(1,group1);pass.setBindGroup(2,group2);
      if(variant===1){pass.setBindGroup(3,giGroup);pass.setVertexBuffer(0,vertexBuffer);pass.setVertexBuffer(1,patchIndexBuffer);}
      else pass.setVertexBuffer(0,vertexBuffer);
      pass.draw(3);pass.end();encoder.copyTextureToBuffer({texture:output},{buffer:readback,bytesPerRow:256,rowsPerImage:1},[1,1,1]);device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);const view=new DataView(readback.getMappedRange());const rgb=[0,1,2].map(c=>half(view.getUint16(c*2,true)));readback.unmap();
      const expected=variant===0?[1.6,4,8]:[1.7,4.2,8.3];
      assertRgb(rgb,expected,variant===0?'ordinary PBR emissive':'opt-in GI plus emissive');results.push(rgb);
    }
    return 'PASS: actual GLB strength=8 produced linear HDR PBR '+JSON.stringify(results[0])+' and GI+emissive '+JSON.stringify(results[1])+' with the explicit GI contribution only.';
  }finally{
    for(const b of buffers){try{b.destroy()}catch{}}
    for(const t of textures){try{t.destroy()}catch{}}
    device.destroy();
  }
}
