import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR, gltfDielectricF0FromIor } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { evaluateTerraGltfClearcoatDirect } from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import {
  composeTerraViewerIorClearcoatShader,
  prepareTerraViewerIorClearcoatMaterial,
} from '../src/terra/viewer/materials/viewer-ior-clearcoat-pbr.ts';

const CASES = [{ ior: 1.33, coat: 0.8, coatRoughness: 0.2 }, { ior: 2.42, coat: 0.55, coatRoughness: 0.65 }] as const;
function align4(n: number): number { return Math.ceil(n / 4) * 4; }
function buildGlb(): Uint8Array {
  const positions = new Float32Array([-1,-1,0, 3,-1,0, -1,3,0]);
  const bin = new Uint8Array(positions.buffer.slice(0));
  const json = {
    asset: { version: '2.0', generator: 'Terra combined IOR clearcoat PBR fixture' },
    extensionsUsed: [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT],
    extensionsRequired: [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bin.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }], scene: 0,
    materials: CASES.map((entry) => ({
      pbrMetallicRoughness: { baseColorFactor: [0.7,0.4,0.2,1], metallicFactor: 0.15, roughnessFactor: 0.45 },
      emissiveFactor: [0,0,0], alphaMode: 'OPAQUE',
      extensions: {
        [KHR_MATERIALS_IOR]: { ior: entry.ior },
        [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: entry.coat, clearcoatRoughnessFactor: entry.coatRoughness },
      },
    })),
  };
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = align4(encoded.byteLength), binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(total), view = new DataView(result.buffer);
  view.setUint32(0,0x46546c67,true); view.setUint32(4,2,true); view.setUint32(8,total,true);
  view.setUint32(12,jsonLength,true); view.setUint32(16,0x4e4f534a,true);
  result.fill(0x20,20,20+jsonLength); result.set(encoded,20);
  const offset=20+jsonLength; view.setUint32(offset,binLength,true); view.setUint32(offset+4,0x004e4942,true);
  result.set(bin,offset+8); return result;
}
function identity4(): Float32Array { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
function base160(): Float32Array {
  const rows=[1,0,0,0,0,1,0,0];
  return new Float32Array([0.7,0.4,0.2,1, 0,0,0,1, 0.15,0.45,0,1, 0,0.5,1,0, ...rows,...rows,...rows]);
}
function normalize(v:number[]):number[] { const m=Math.hypot(...v);return v.map(x=>x/m); }
function dot(a:number[],b:number[]):number { return a.reduce((s,x,i)=>s+x*b[i]!,0); }
function baseDirect(f0:number):number[] {
  const base=[0.7,0.4,0.2], metallic=0.15, rough=0.45;
  const normal=normalize([128/255*2-1,128/255*2-1,1]), view=[0,0,1];
  const lightPos=[0.4,0,2], distance=Math.hypot(...lightPos), light=normalize(lightPos);
  const h=normalize(view.map((v,i)=>v+light[i]!));
  const noV=Math.max(dot(normal,view),0), noL=Math.max(dot(normal,light),0);
  const noH=Math.max(0,Math.min(1,dot(normal,h))), voH=Math.max(0,Math.min(1,dot(view,h)));
  const alpha=Math.max(rough*rough,0.0025), a2=alpha*alpha;
  const db=(1-noH)*(1+noH)+noH*noH*a2, D=a2/(Math.PI*db*db);
  const vt=noL*Math.sqrt(Math.max(noV*noV*(1-a2)+a2,0));
  const lt=noV*Math.sqrt(Math.max(noL*noL*(1-a2)+a2,0));
  const vis=0.5/Math.max(vt+lt,1e-6), fp=(1-voH)**5;
  const f0rgb=base.map(c=>f0*(1-metallic)+c*metallic);
  const F=f0rgb.map(c=>c+(1-c)*fp);
  const diffuse=base.map((c,i)=>(1-F[i]!)*(1-metallic)*c/Math.PI);
  const specular=F.map(c=>D*vis*c);
  const ratio=distance/10, fb=Math.max(1-ratio**4,0), attenuation=fb*fb/Math.max(distance*distance,1e-4)*noL;
  return diffuse.map((c,i)=>(c+specular[i]!)*[8,6,4][i]!*attenuation);
}
function half(bits:number):number {
  const sign=bits&0x8000?-1:1, exp=bits>>>10&31, frac=bits&1023;
  if(exp===0)return sign*Math.pow(2,-14)*frac/1024;
  if(exp===31)return frac===0?sign*Infinity:NaN;
  return sign*Math.pow(2,exp-15)*(1+frac/1024);
}
function assertClose(actual:number,expected:number,label:string):void {
  const tolerance=0.004+Math.abs(expected)*0.006;
  if(!Number.isFinite(actual)||Math.abs(actual-expected)>tolerance)throw new Error(label+': GPU='+actual+' CPU='+expected+' tolerance='+tolerance);
}
async function assertCompile(module:GPUShaderModule):Promise<void>{
  const info=await module.getCompilationInfo(), errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw new Error(errors.map(m=>'line '+m.lineNum+': '+m.message).join('; '));
}
export async function runTerraViewerIorClearcoatGpuFixture():Promise<string>{
  if(!navigator.gpu)throw new Error('navigator.gpu is unavailable');
  const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw new Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice(), buffers:GPUBuffer[]=[], textures:GPUTexture[]=[];
  try {
    const document=parseGLB(buildGlb()).json;
    const materials=CASES.map((_,i)=>prepareTerraViewerIorClearcoatMaterial(document,i,base160()));
    const module=device.createShaderModule({label:'production Terra combined IOR clearcoat PBR',code:composeTerraViewerIorClearcoatShader()});
    await assertCompile(module);
    const sceneLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:112}},
      {binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:160}},
    ]});
    const materialLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:192}},
      ...[1,3,5,7,9].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const,viewDimension:'2d' as const}})),
      ...[2,4,6,8,10].map(binding=>({binding,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}})),
    ]});
    const modelLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:'uniform',minBindingSize:144}}]});
    const layout=device.createPipelineLayout({bindGroupLayouts:[sceneLayout,materialLayout,modelLayout]});
    device.pushErrorScope('validation');
    const pipeline=device.createRenderPipeline({
      layout,vertex:{module,entryPoint:'vertexMain',buffers:[{arrayStride:64,attributes:[
        {shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'},
        {shaderLocation:2,offset:24,format:'float32x2'},{shaderLocation:3,offset:32,format:'float32x4'},
        {shaderLocation:4,offset:48,format:'float32x4'},
      ]}]},fragment:{module,entryPoint:'fragmentMain',targets:[{format:'rgba16float'}]},primitive:{topology:'triangle-list'},
    });
    const pipelineError=await device.popErrorScope();if(pipelineError)throw new Error('combined pipeline rejected: '+pipelineError.message);
    const makeBuffer=(label:string,data:Float32Array,usage:GPUBufferUsageFlags)=>{
      const buffer=device.createBuffer({label,size:data.byteLength,usage:usage|GPUBufferUsage.COPY_DST});
      buffers.push(buffer);device.queue.writeBuffer(buffer,0,data);return buffer;
    };
    const scene=new Float32Array(28);scene.set(identity4(),0);scene.set([0,0,2,1],16);scene.set([0.4,0,2,10],20);scene.set([8,6,4,1],24);
    const sceneBuffer=makeBuffer('combined scene',scene,GPUBufferUsage.UNIFORM),shBuffer=makeBuffer('disabled SH',new Float32Array(40),GPUBufferUsage.UNIFORM);
    const materialBuffer=device.createBuffer({label:'192-byte combined material',size:192,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(materialBuffer);
    const model=new Float32Array(36);model.set(identity4(),0);model.set(identity4(),16);model.set([1,0,0,0],32);
    const modelBuffer=makeBuffer('model',model,GPUBufferUsage.UNIFORM);
    const gpuTextures=Array.from({length:5},(_,i)=>{
      const texture=device.createTexture({size:[1,1,1],format:i===0||i===2?'rgba8unorm-srgb':'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
      textures.push(texture);device.queue.writeTexture({texture},new Uint8Array(i===3?[128,128,255,255]:[255,255,255,255]),{bytesPerRow:4,rowsPerImage:1},[1,1,1]);return texture;
    });
    const samplers=Array.from({length:5},()=>device.createSampler({minFilter:'nearest',magFilter:'nearest'}));
    const group0=device.createBindGroup({layout:sceneLayout,entries:[{binding:0,resource:{buffer:sceneBuffer}},{binding:1,resource:{buffer:shBuffer}}]});
    const group1=device.createBindGroup({layout:materialLayout,entries:[
      {binding:0,resource:{buffer:materialBuffer}},
      ...gpuTextures.flatMap((texture,i)=>[{binding:1+i*2,resource:texture.createView()},{binding:2+i*2,resource:samplers[i]!}]),
    ]});
    const group2=device.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:modelBuffer}}]});
    const vertices=new Float32Array([
      -1,-1,0,0,0,1,0,0,1,0,0,1,1,1,1,1, 3,-1,0,0,0,1,1,0,1,0,0,1,1,1,1,1,
      -1,3,0,0,0,1,0,1,1,0,0,1,1,1,1,1,
    ]);
    const vertexBuffer=makeBuffer('GLB fullscreen triangle',vertices,GPUBufferUsage.VERTEX);
    const output=device.createTexture({size:[1,1,1],format:'rgba16float',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});textures.push(output);
    const readback=device.createBuffer({size:256,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(readback);
    const results:string[]=[];
    for(let i=0;i<CASES.length;i++){
      const entry=CASES[i]!,material=materials[i]!;
      device.queue.writeBuffer(materialBuffer,0,material.values);
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pipeline);pass.setBindGroup(0,group0);pass.setBindGroup(1,group1);pass.setBindGroup(2,group2);pass.setVertexBuffer(0,vertexBuffer);pass.draw(3);pass.end();
      encoder.copyTextureToBuffer({texture:output},{buffer:readback,bytesPerRow:256,rowsPerImage:1},[1,1,1]);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const view=new DataView(readback.getMappedRange()),gpu=[0,1,2].map(c=>half(view.getUint16(c*2,true)));
      readback.unmap();
      const base=baseDirect(gltfDielectricF0FromIor(entry.ior));
      const dist=Math.hypot(0.4,0,2), ratio=dist/10, fade=Math.max(1-ratio**4,0);
      const attenuation=fade*fade/Math.max(dist*dist,1e-4);
      const expected=evaluateTerraGltfClearcoatDirect({
        baseLayerRadiance:base as [number,number,number],emissiveRadiance:[0,0,0],
        incidentRadiance:[8*attenuation,6*attenuation,4*attenuation],
        clearcoatFactor:entry.coat,clearcoatRoughnessFactor:entry.coatRoughness,
        clearcoatNormal:[0,0,1],viewDirection:[0,0,1],lightDirection:[0.4,0,2],
      }).radiance;
      gpu.forEach((value,c)=>assertClose(value,expected[c]!, 'IOR '+entry.ior+' clearcoat channel '+c));
      results.push('ior='+entry.ior+', coat='+entry.coat+', rough='+entry.coatRoughness);
    }
    return 'PASS: production 192-byte IOR+clearcoat PBR matched CPU oracle: '+results.join('; ');
  } finally {
    for(const buffer of buffers){try{buffer.destroy()}catch{}}
    for(const texture of textures){try{texture.destroy()}catch{}}
    device.destroy();
  }
}
