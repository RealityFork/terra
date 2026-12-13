import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import {
  composeTerraGltfPunctualPbrCsmShader,
  evaluateTerraGltfPunctualPbrCsmDirectSum,
  prepareTerraPunctualCsmSelectionUniform,
  prepareTerraPunctualCsmShadowUniform,
  resolveTerraPunctualCsmSelection,
} from '../src/terra/gltf/lighting/gltf-punctual-csm.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const WIDTH = 320, HEIGHT = 64, ROW_PITCH = 1280;
const FORMAT: GPUTextureFormat = 'rgba8unorm';
const KEY = { sceneGeneration: 7, frameVersion: 91 };
const sceneDoc = {
  extensionsUsed: ['KHR_lights_punctual'],
  extensions: { KHR_lights_punctual: { lights: [
    { type: 'directional', color: [1,1,1], intensity: 1.4 },
    { type: 'point', color: [0.45,0.7,1], intensity: 4, range: 5 },
    { type: 'spot', color: [1,0.38,0.18], intensity: 7, range: 5,
      spot: { innerConeAngle: 0.12, outerConeAngle: 0.5 } },
  ] } },
  nodes: [
    { extensions: { KHR_lights_punctual: { light: 0 } } },
    { translation: [0,0,2], extensions: { KHR_lights_punctual: { light: 1 } } },
    { translation: [0.35,0,2], extensions: { KHR_lights_punctual: { light: 2 } } },
  ],
};
const matrices = [
  new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
  new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,2,1]),
  new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0.35,0,2,1]),
] as const;
const positions = [-0.8,-0.4,0,0.4,0.8] as const;
const caseLabels = [
  'unshadowed direct',
  'hard-split selected directional',
  'overlap-blended selected directional',
  'direction mismatch fallback',
  'frame-version mismatch fallback',
] as const;

function ownedBytes(source: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const result = new Uint8Array(new ArrayBuffer(source.byteLength));
  result.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  return result;
}
function makeBuffer(device: GPUDevice, track: GPUBuffer[], size: number, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ size, usage });
  track.push(buffer);
  return buffer;
}
function makeTexture(device: GPUDevice, track: GPUTexture[], label: string, pixel: number[]): GPUTexture {
  const texture = device.createTexture({ label, size: { width: 1, height: 1 }, format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  track.push(texture);
  device.queue.writeTexture({ texture }, new Uint8Array(pixel), { bytesPerRow: 4 }, { width: 1, height: 1 });
  return texture;
}
function close(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 0.04) {
    throw new Error(label + ': GPU ' + actual + ', CPU ' + expected);
  }
}
function materialData(): Float32Array {
  const values = new Float32Array(40);
  values.set([0.7,0.5,0.3,1],0);
  values.set([0,0,0,1],4);
  values.set([0,0.7,0,1],8);
  values.set([0,0.5,0,0],12);
  for (const [row0,row1] of [[16,20],[24,28],[32,36]]) {
    values.set([1,0,0,0],row0); values.set([0,1,0,0],row1);
  }
  return values;
}
function modelData(x: number): Float32Array {
  const values = new Float32Array(36);
  values.set([1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1],0);
  values.set([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],16);
  values.set([1,0,0,0],32);
  return values;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [], textures: GPUTexture[] = [];
  let lightBuffer: Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>> | undefined;
  let target: GPUTexture | undefined, readback: GPUBuffer | undefined;
  let uncaptured = '';
  let scopeDepth = 0;
  const onError = (event: Event) => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onError);
  void device.lost.then(info => { if (info.reason !== 'destroyed') uncaptured = 'device lost: ' + info.message; });
  try {
    lightBuffer = await createGltfPunctualLightGpuBuffer(device, sceneDoc, matrices, { capacity: 3 });
    const resolvedLights = adaptGltfPunctualLights(sceneDoc, matrices);
    const activeSelection = resolveTerraPunctualCsmSelection({
      lights: resolvedLights, ...KEY,
      cascadeSource: { ...KEY, lightIndex: 0, emissionDirection: resolvedLights[0]!.type === 'directional' ? resolvedLights[0]!.emissionDirection : [0,0,0] },
    });
    const cases = [
      resolveTerraPunctualCsmSelection({ lights: resolvedLights, ...KEY }),
      activeSelection,
      activeSelection,
      resolveTerraPunctualCsmSelection({
        lights: resolvedLights, ...KEY,
        cascadeSource: { ...KEY, lightIndex: 0, emissionDirection: [0,1,0] },
      }),
      resolveTerraPunctualCsmSelection({
        lights: resolvedLights, ...KEY,
        cascadeSource: { sceneGeneration: KEY.sceneGeneration, frameVersion: KEY.frameVersion - 1,
          lightIndex: 0, emissionDirection: resolvedLights[0]!.type === 'directional' ? resolvedLights[0]!.emissionDirection : [0,0,0] },
      }),
    ] as const;
    if (!cases[1].enabled || !cases[2].enabled || cases[3].enabled || cases[4].enabled) {
      throw new Error('selection resolver did not enforce source identity');
    }

    const hardSource = composeTerraGltfPunctualPbrCsmShader(3);
    const blendSource = composeTerraGltfPunctualPbrCsmShader(3, undefined, { overlapFraction: 0.25, pattern: 'box9' });
    const hardShader = device.createShaderModule({ label: 'punctual PBR + hard-split CSM receiver', code: hardSource });
    const blendShader = device.createShaderModule({ label: 'punctual PBR + overlap CSM receiver', code: blendSource });
    const compilations = await Promise.all([hardShader.getCompilationInfo(), blendShader.getCompilationInfo()]);
    const errors = compilations.flatMap(compilation => compilation.messages.filter(message => message.type === 'error'));
    if (errors.length) throw new Error('WGSL compilation failed: ' + errors.map(e => e.lineNum + ':' + e.linePos + ' ' + e.message).join('\n'));

    const fragment = GPUShaderStage.FRAGMENT, vertexStage = GPUShaderStage.VERTEX;
    const layout0 = device.createBindGroupLayout({ entries: [
      { binding:0, visibility:vertexStage|fragment, buffer:{type:'uniform',minBindingSize:112} },
      { binding:1, visibility:fragment, buffer:{type:'uniform',minBindingSize:160} },
      { binding:2, visibility:fragment, buffer:{type:'read-only-storage',minBindingSize:256} },
      { binding:3, visibility:fragment, buffer:{type:'uniform',minBindingSize:336} },
      { binding:4, visibility:fragment, buffer:{type:'uniform',minBindingSize:16} },
    ] });
    const layout1 = device.createBindGroupLayout({ entries: [
      {binding:0,visibility:fragment,buffer:{type:'uniform',minBindingSize:160}},
      {binding:1,visibility:fragment,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:2,visibility:fragment,sampler:{type:'filtering'}},
      {binding:3,visibility:fragment,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:4,visibility:fragment,sampler:{type:'filtering'}},
      {binding:5,visibility:fragment,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:6,visibility:fragment,sampler:{type:'filtering'}},
      {binding:7,visibility:fragment,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:8,visibility:fragment,sampler:{type:'filtering'}},
      {binding:9,visibility:fragment,texture:{sampleType:'float',viewDimension:'2d'}},
      {binding:10,visibility:fragment,sampler:{type:'filtering'}},
    ] });
    const layout2 = device.createBindGroupLayout({ entries: [
      {binding:0,visibility:vertexStage|fragment,buffer:{type:'uniform',minBindingSize:144}},
    ] });
    const layout3 = device.createBindGroupLayout({ entries: [
      {binding:0,visibility:fragment,texture:{sampleType:'depth',viewDimension:'2d'}},
      {binding:1,visibility:fragment,texture:{sampleType:'depth',viewDimension:'2d'}},
      {binding:2,visibility:fragment,texture:{sampleType:'depth',viewDimension:'2d'}},
      {binding:3,visibility:fragment,sampler:{type:'comparison'}},
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts:[layout0,layout1,layout2,layout3] });

    device.pushErrorScope('validation'); scopeDepth++;
    device.pushErrorScope('out-of-memory'); scopeDepth++;
    const createPipeline = (module: GPUShaderModule, label: string) => device.createRenderPipeline({
      label,layout:pipelineLayout,
      vertex:{module,entryPoint:'vertexMain',buffers:[{arrayStride:64,attributes:[
        {shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'},
        {shaderLocation:2,offset:24,format:'float32x2'},{shaderLocation:3,offset:32,format:'float32x4'},
        {shaderLocation:4,offset:48,format:'float32x4'},
      ]}]},
      fragment:{module,entryPoint:'fragmentMain',targets:[{format:FORMAT}]},
      primitive:{topology:'triangle-list',frontFace:'ccw',cullMode:'none'},
    });
    const hardPipeline = createPipeline(hardShader,'standalone punctual PBR hard-split CSM');
    const blendPipeline = createPipeline(blendShader,'standalone punctual PBR overlap-blended CSM');
    const pops=[device.popErrorScope(),device.popErrorScope()]; scopeDepth=0;
    const settled=await Promise.allSettled(pops);
    const scopeFailure=settled.find(item=>item.status==='rejected');
    if(scopeFailure?.status==='rejected') throw scopeFailure.reason;
    const gpuScopeError=settled.find(item=>item.status==='fulfilled'&&item.value!==null);
    if(gpuScopeError?.status==='fulfilled'&&gpuScopeError.value) throw new Error('pipeline validation: '+gpuScopeError.value.message);

    const scene = makeBuffer(device,buffers,112,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const sh = makeBuffer(device,buffers,160,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const csm = makeBuffer(device,buffers,336,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const sceneData = new Float32Array(28);
    sceneData.set([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],0); sceneData.set([0,0,3,0],16);
    device.queue.writeBuffer(scene,0,ownedBytes(sceneData));
    device.queue.writeBuffer(sh,0,new Uint8Array(new ArrayBuffer(160)));
    const csmData = prepareTerraPunctualCsmShadowUniform({
      view:[1,0,0,0, 0,1,0,0, 0,0,-1,0, 0,0,0,1],
      splitFarDepths:[0.5,1,100],
      lightViewProjections:[
        [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
        [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
        [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
      ],
    },KEY.sceneGeneration,KEY.frameVersion);
    device.queue.writeBuffer(csm,0,ownedBytes(csmData));
    const selectionBuffers = cases.map((item,index)=>{
      const buffer=makeBuffer(device,buffers,16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(buffer,0,ownedBytes(prepareTerraPunctualCsmSelectionUniform(item).bytes));
      return buffer;
    });

    const material = makeBuffer(device,buffers,160,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(material,0,ownedBytes(materialData()));
    const white=makeTexture(device,textures,'white PBR texture',[255,255,255,255]);
    const black=makeTexture(device,textures,'black emissive texture',[0,0,0,255]);
    const flat=makeTexture(device,textures,'flat normal texture',[128,128,255,255]);
    const sampler=device.createSampler({magFilter:'nearest',minFilter:'nearest'});
    const materialGroup=device.createBindGroup({layout:layout1,entries:[
      {binding:0,resource:{buffer:material}},{binding:1,resource:white.createView()},{binding:2,resource:sampler},
      {binding:3,resource:white.createView()},{binding:4,resource:sampler},{binding:5,resource:black.createView()},
      {binding:6,resource:sampler},{binding:7,resource:flat.createView()},{binding:8,resource:sampler},
      {binding:9,resource:white.createView()},{binding:10,resource:sampler},
    ]});
    const modelGroups=positions.map((x)=>{
      const model=makeBuffer(device,buffers,144,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
      const data=new Float32Array(36);
      data.set([1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1],0);
      data.set([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],16);
      data.set([1,0,0,0],32);
      device.queue.writeBuffer(model,0,ownedBytes(data));
      return device.createBindGroup({layout:layout2,entries:[{binding:0,resource:{buffer:model}}]});
    });
    const sceneGroups=selectionBuffers.map((selection)=>device.createBindGroup({layout:layout0,entries:[
      {binding:0,resource:{buffer:scene}},{binding:1,resource:{buffer:sh}},
      {binding:2,resource:{buffer:lightBuffer!.buffer,size:lightBuffer!.byteLength}},
      {binding:3,resource:{buffer:csm,size:336}},{binding:4,resource:{buffer:selection,size:16}},
    ]}));

    const shadowTextures=[0,1,2].map((index)=>{
      const texture=device.createTexture({label:'punctual CSM depth '+index,size:{width:16,height:16},format:'depth32float',
        usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
      textures.push(texture); return texture;
    });
    const receiverGroup=device.createBindGroup({layout:layout3,entries:[
      {binding:0,resource:shadowTextures[0]!.createView()},
      {binding:1,resource:shadowTextures[1]!.createView()},
      {binding:2,resource:shadowTextures[2]!.createView()},
      {binding:3,resource:device.createSampler({compare:'less-equal',minFilter:'nearest',magFilter:'nearest'})},
    ]});
    const casterModule=device.createShaderModule({code:`
struct Out { @builtin(position) p: vec4<f32> }
@vertex fn vs(@location(0) p:vec3<f32>)->Out { var o:Out; o.p=vec4<f32>(p,1.0); return o; }
@fragment fn fs() {}
`});
    const casterPipeline=device.createRenderPipeline({
      layout:'auto',vertex:{module:casterModule,entryPoint:'vs',buffers:[{arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]},
      fragment:{module:casterModule,entryPoint:'fs',targets:[]},
      primitive:{topology:'triangle-list',cullMode:'none'},
      depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'},
    });
    const casterVertices=makeBuffer(device,buffers,36,GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(casterVertices,0,ownedBytes(new Float32Array([-1,-1,0.2, 3,-1,0.2, -1,3,0.2])));
    for(let index=0;index<3;index++){
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{
        view:shadowTextures[index]!.createView(),depthLoadOp:'clear',depthClearValue:1,depthStoreOp:'store',
      }});
      if(index===0){pass.setPipeline(casterPipeline);pass.setVertexBuffer(0,casterVertices);pass.draw(3);}
      pass.end();device.queue.submit([encoder.finish()]);
    }

    const packedPositions=new Float32Array([
      -0.12,-0.16,0.5, 0,0,1, 0,0, 1,0,0,1, 1,1,1,1,
       0.12,-0.16,0.5, 0,0,1, 1,0, 1,0,0,1, 1,1,1,1,
       0,0.16,0.5, 0,0,1, 0.5,1, 1,0,0,1, 1,1,1,1,
    ]);
    const vertex=makeBuffer(device,buffers,packedPositions.byteLength,GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(vertex,0,ownedBytes(packedPositions));
    target=device.createTexture({size:{width:WIDTH,height:HEIGHT},format:FORMAT,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
    readback=makeBuffer(device,buffers,ROW_PITCH*HEIGHT,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    const encoder=device.createCommandEncoder({label:'render punctual CSM selection cases'});
    const pass=encoder.beginRenderPass({colorAttachments:[{view:target.createView(),clearValue:{r:0,g:0,b:0,a:1},loadOp:'clear',storeOp:'store'}]});
    pass.setVertexBuffer(0,vertex);
    for(let i=0;i<cases.length;i++){
      pass.setPipeline(i===2?blendPipeline:hardPipeline);
      pass.setBindGroup(0,sceneGroups[i]!);pass.setBindGroup(1,materialGroup);
      pass.setBindGroup(2,modelGroups[i]!);pass.setBindGroup(3,receiverGroup);pass.draw(3);
    }
    pass.end();
    encoder.copyTextureToBuffer({texture:target},{buffer:readback,bytesPerRow:ROW_PITCH,rowsPerImage:HEIGHT},{width:WIDTH,height:HEIGHT});
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const pixels=new Uint8Array(readback.getMappedRange().slice(0));readback.unmap();

    const cpu = positions.map((x,index) => {
      const point: [number,number,number] = [x,0,0.5];
      const view: [number,number,number] = [-x,0,2.5];
      const pbrMaterial = {baseColor:[0.7,0.5,0.3] as const,metallic:0,roughness:0.7};
      if (index === 1) {
        return evaluateTerraGltfPunctualPbrCsmDirectSum(resolvedLights,point,[0,0,1],view,pbrMaterial,cases[index]!,()=>0);
      }
      if (index === 2) {
        return evaluateTerraGltfPunctualPbrCsmDirectSum(resolvedLights,point,[0,0,1],view,pbrMaterial,cases[index]!,()=>0.5);
      }
      return evaluateGltfPunctualPbrDirectSum(resolvedLights,point,[0,0,1],view,pbrMaterial);
    });
    const pixelX=[32,96,160,224,288];
    const values: number[][]=[];
    for(let i=0;i<cases.length;i++){
      const offset=32*ROW_PITCH+pixelX[i]!*4;
      const actual=[pixels[offset]!/255,pixels[offset+1]!/255,pixels[offset+2]!/255];
      const expected=cpu[i]!.map(value=>Math.max(0,Math.min(1,value)));
      for(let c=0;c<3;c++)close(actual[c]!,expected[c]!,caseLabels[i]+' rgb '+c);
      values.push(actual);
    }
    if(values[1]!.every(channel=>channel<0.01)||values[2]!.every(channel=>channel<0.01)) {
      throw new Error('directional shadow also removed point/spot direct contribution');
    }
    if(!(values[1]![0]!<values[0]![0]!))throw new Error('hard-split selected directional shadow did not reduce direct contribution');
    if(!(values[1]![0]!<values[2]![0]!&&values[2]![0]!<values[0]![0]!)) {
      throw new Error('overlap visibility did not produce an intermediate selected-directional contribution');
    }
    for(let c=0;c<3;c++){
      close(values[3]![c]!,values[0]![c]!, 'direction mismatch fail-open '+c);
      close(values[4]![c]!,values[0]![c]!, 'frame mismatch fail-open '+c);
    }
    if(uncaptured)throw new Error('uncaptured GPU error: '+uncaptured);
    result.textContent='PASS candidate · no GPU run claimed by fixture author.\n'+
      caseLabels.map((label,i)=>label+': rgb ['+values[i]!.map(x=>x.toFixed(3)).join(', ')+']').join('\n')+
      '\nHard split and overlap blend are shown separately. The CSM visibility is attached to one directional storage index only. Point/spot and other lights remain direct and unshadowed. Direction/version mismatches disable the CSM selector. No viewer integration is exercised.';
    for(const value of values){
      const swatch=document.createElement('span');swatch.textContent=' ';
      swatch.style.backgroundColor='rgb('+value.map(x=>Math.round(x*255)).join(',')+')';
      result.parentElement?.append(swatch);
    }
  } finally {
    if(scopeDepth>0){while(scopeDepth-->0){try{await device.popErrorScope();}catch{}}}
    await lightBuffer?.dispose();
    for(const buffer of buffers){try{buffer.destroy();}catch{}}
    for(const texture of textures){try{texture.destroy();}catch{}}
    target?.destroy();readback?.destroy();
    device.removeEventListener('uncapturederror',onError);
    device.destroy();
  }
}
void run().catch(error=>{result.textContent='FAIL · '+(error instanceof Error?error.stack??error.message:String(error));result.style.color='#ff9a9a';});
