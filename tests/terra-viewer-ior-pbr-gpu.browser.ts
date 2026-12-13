import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { gltfDielectricF0FromIor } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { prepareTerraViewerIorPbrMaterial, composeTerraViewerIorPbrShader } from '../src/terra/viewer/materials/viewer-ior-pbr.ts';

const IORS = [1, 1.33, 1.5, 2.42] as const;
function align4(n: number): number { return Math.ceil(n / 4) * 4; }
function buildGlb(): Uint8Array {
  const positions = new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]);
  const bin = new Uint8Array(positions.buffer.slice(0));
  const json = {
    asset: { version: '2.0', generator: 'Terra IOR direct PBR fixture' },
    extensionsUsed: [KHR_MATERIALS_IOR],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bin.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }], scene: 0,
    materials: IORS.map((ior, i) => ({
      name: 'IOR ' + ior,
      pbrMetallicRoughness: { baseColorFactor: [0.7, 0.4, 0.2, 1], metallicFactor: 0.15, roughnessFactor: 0.45 },
      emissiveFactor: [0, 0, 0], alphaMode: 'OPAQUE',
      extensions: { [KHR_MATERIALS_IOR]: { ior } },
    })),
  };
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = align4(encoded.byteLength), binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(total), view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength); result.set(encoded, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true); view.setUint32(binOffset + 4, 0x004e4942, true);
  result.set(bin, binOffset + 8);
  return result;
}
function identity4(): Float32Array {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
}
function identityRows(): number[] { return [1,0,0,0, 0,1,0,0]; }
function baseMaterial160(metallic: number): Float32Array {
  return new Float32Array([
    0.7,0.4,0.2,1, 0,0,0,1,
    metallic,0.45,0,1, 0,0.5,1,0,
    ...identityRows(), ...identityRows(), ...identityRows(),
  ]);
}
function normalize(v: number[]): number[] { const m = Math.hypot(...v); return v.map((x) => x / m); }
function pbrCpu(iorF0: number, metallic: number): number[] {
  const base = [0.7,0.4,0.2];
  const n = normalize([128 / 255 * 2 - 1, 128 / 255 * 2 - 1, 1]);
  const v = [0,0,1], lightPosition = [0.4,0,2], distance = Math.hypot(...lightPosition), l = normalize(lightPosition);
  const h = normalize(v.map((x,i) => x + l[i]!));
  const noV = Math.max(0, n.reduce((s,x,i) => s + x * v[i]!,0));
  const noL = Math.max(0, n.reduce((s,x,i) => s + x * l[i]!,0));
  const noH = Math.max(0,Math.min(1,n.reduce((s,x,i) => s + x * h[i]!,0)));
  const voH = Math.max(0,Math.min(1,v.reduce((s,x,i) => s + x * h[i]!,0)));
  const alpha = Math.max(0.45 * 0.45,0.0025), a2 = alpha * alpha;
  const db = (1-noH)*(1+noH)+noH*noH*a2;
  const d = a2/(Math.PI*db*db);
  const vt = noL*Math.sqrt(Math.max(noV*noV*(1-a2)+a2,0));
  const lt = noV*Math.sqrt(Math.max(noL*noL*(1-a2)+a2,0));
  const vis = 0.5/Math.max(vt+lt,1e-6);
  const fPow = (1-voH)**5;
  const f0 = base.map((c) => iorF0*(1-metallic)+c*metallic);
  const f = f0.map((c) => c+(1-c)*fPow);
  const diffuse = base.map((c,i) => (1-f[i]!)*(1-metallic)*c/Math.PI);
  const specular = f.map((c) => d*vis*c);
  const ratio = distance/10, fadeBase = Math.max(1-ratio**4,0);
  const atten = fadeBase*fadeBase/Math.max(distance*distance,1e-4)*noL;
  return diffuse.map((x,i) => (x+specular[i]!)*[8,6,4][i]!*atten);
}
function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1, exp = bits >>> 10 & 31, frac = bits & 1023;
  if (exp===0) return sign*Math.pow(2,-14)*frac/1024;
  if (exp===31) return frac===0 ? sign*Infinity : NaN;
  return sign*Math.pow(2,exp-15)*(1+frac/1024);
}
function assertClose(gpu: number, cpu: number, label: string): void {
  const tolerance = 0.003 + Math.abs(cpu)*0.005;
  if (!Number.isFinite(gpu) || Math.abs(gpu-cpu)>tolerance) {
    throw new Error(label+': GPU='+gpu+', CPU='+cpu+', tolerance='+tolerance);
  }
}
function checkCompile(module: GPUShaderModule): Promise<void> {
  return module.getCompilationInfo().then((info) => {
    const errors=info.messages.filter((m)=>m.type==='error');
    if(errors.length) throw new Error(errors.map((m)=>'line '+m.lineNum+': '+m.message).join('; '));
  });
}
export async function runTerraViewerIorPbrGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter=await navigator.gpu.requestAdapter(); if(!adapter) throw new Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice(), buffers:GPUBuffer[]=[], textures:GPUTexture[]=[];
  try {
    const parsed=parseGLB(buildGlb()), document=parsed.json;
    const descriptors = (document.materials as unknown[]).map((_,i)=>prepareTerraViewerIorPbrMaterial(document,i,baseMaterial160(0.15)));
    const shader=device.createShaderModule({label:'production Terra direct PBR with material IOR',code:composeTerraViewerIorPbrShader()});
    await checkCompile(shader);
    const sceneLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:112}},
      {binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:160}},
    ]});
    const materialLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:176}},
      ...[1,3,5,7,9].map((binding)=>({binding,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'float' as const,viewDimension:'2d' as const}})),
      ...[2,4,6,8,10].map((binding)=>({binding,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'filtering' as const}})),
    ]});
    const modelLayout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:'uniform',minBindingSize:144}},
    ]});
    const layout=device.createPipelineLayout({bindGroupLayouts:[sceneLayout,materialLayout,modelLayout]});
    device.pushErrorScope('validation');
    const pipeline=device.createRenderPipeline({
      label:'IOR production PBR render pipeline',layout,
      vertex:{module:shader,entryPoint:'vertexMain',buffers:[{arrayStride:64,attributes:[
        {shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'},
        {shaderLocation:2,offset:24,format:'float32x2'},{shaderLocation:3,offset:32,format:'float32x4'},
        {shaderLocation:4,offset:48,format:'float32x4'},
      ]}]},
      fragment:{module:shader,entryPoint:'fragmentMain',targets:[{format:'rgba16float'}]},
      primitive:{topology:'triangle-list'},
    });
    const pipelineError=await device.popErrorScope(); if(pipelineError) throw new Error('IOR pipeline rejected: '+pipelineError.message);
    const makeBuffer=(label:string,data:Float32Array,usage:GPUBufferUsageFlags)=>{
      const buffer=device.createBuffer({label,size:data.byteLength,usage:usage|GPUBufferUsage.COPY_DST});
      buffers.push(buffer); device.queue.writeBuffer(buffer,0,data); return buffer;
    };
    const scene=new Float32Array(28); scene.set(identity4(),0); scene.set([0,0,2,1],16);
    scene.set([0.4,0,2,10],20); scene.set([8,6,4,1],24);
    const sh=new Float32Array(40);
    const sceneBuffer=makeBuffer('IOR scene',scene,GPUBufferUsage.UNIFORM);
    const shBuffer=makeBuffer('IOR disabled SH',sh,GPUBufferUsage.UNIFORM);
    const materialBuffer=device.createBuffer({label:'IOR 176-byte material',size:176,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}); buffers.push(materialBuffer);
    const model=new Float32Array(36); model.set(identity4(),0); model.set(identity4(),16); model.set([1,0,0,0],32);
    const modelBuffer=makeBuffer('IOR model',model,GPUBufferUsage.UNIFORM);
    const gpuTextures=Array.from({length:5},(_,i)=>{
      const texture=device.createTexture({label:'IOR neutral texture '+i,size:[1,1,1],format:i===0||i===2?'rgba8unorm-srgb':'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
      textures.push(texture);
      device.queue.writeTexture({texture},new Uint8Array(i===3?[128,128,255,255]:[255,255,255,255]),{bytesPerRow:4,rowsPerImage:1},[1,1,1]);
      return texture;
    });
    const samplers=Array.from({length:5},()=>device.createSampler({minFilter:'nearest',magFilter:'nearest'}));
    const group0=device.createBindGroup({layout:sceneLayout,entries:[{binding:0,resource:{buffer:sceneBuffer}},{binding:1,resource:{buffer:shBuffer}}]});
    const group1=device.createBindGroup({layout:materialLayout,entries:[
      {binding:0,resource:{buffer:materialBuffer}},
      ...gpuTextures.flatMap((texture,i)=>[{binding:1+i*2,resource:texture.createView()},{binding:2+i*2,resource:samplers[i]!}]),
    ]});
    const group2=device.createBindGroup({layout:modelLayout,entries:[{binding:0,resource:{buffer:modelBuffer}}]});
    const vertices=new Float32Array([
      -1,-1,0, 0,0,1, 0,0, 1,0,0,1, 1,1,1,1,
       3,-1,0, 0,0,1, 1,0, 1,0,0,1, 1,1,1,1,
      -1, 3,0, 0,0,1, 0,1, 1,0,0,1, 1,1,1,1,
    ]);
    const vertexBuffer=makeBuffer('IOR GLB triangle',vertices,GPUBufferUsage.VERTEX);
    const output=device.createTexture({size:[1,1,1],format:'rgba16float',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC}); textures.push(output);
    const readback=device.createBuffer({size:256,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}); buffers.push(readback);
    const cases = descriptors.flatMap((material,index)=>[0,0.4,1].map((metallic)=>({material,index,metallic})));
    const results:string[]=[];
    for(const testCase of cases) {
      const base=baseMaterial160(testCase.metallic);
      const values=new Float32Array(44); values.set(base); values.set(testCase.material.values.slice(40),40);
      device.queue.writeBuffer(materialBuffer,0,values);
      device.pushErrorScope('validation');
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pipeline);pass.setBindGroup(0,group0);pass.setBindGroup(1,group1);pass.setBindGroup(2,group2);pass.setVertexBuffer(0,vertexBuffer);pass.draw(3);pass.end();
      encoder.copyTextureToBuffer({texture:output},{buffer:readback,bytesPerRow:256,rowsPerImage:1},[1,1,1]);
      device.queue.submit([encoder.finish()]);
      const drawError=await device.popErrorScope();if(drawError)throw new Error('IOR draw rejected: '+drawError.message);
      await readback.mapAsync(GPUMapMode.READ);
      const view=new DataView(readback.getMappedRange());
      const gpu=[0,1,2].map((i)=>halfToFloat(view.getUint16(i*2,true)));
      readback.unmap();
      const expected=pbrCpu(testCase.material.values[40]!,testCase.metallic);
      gpu.forEach((value,i)=>assertClose(value,expected[i]!, 'IOR '+testCase.material.ior.ior+' metallic '+testCase.metallic+' channel '+i));
      results.push(testCase.material.ior.ior+'/'+testCase.metallic);
    }
    return 'PASS: production PBR pixel matched CPU oracle across IOR/metallic cases '+results.join(', ')+'.';
  } finally {
    for(const buffer of buffers){try{buffer.destroy()}catch{}}
    for(const texture of textures){try{texture.destroy()}catch{}}
    device.destroy();
  }
}
