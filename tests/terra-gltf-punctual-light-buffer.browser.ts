import { createGltfPunctualLightGpuBuffer, TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { evaluatePunctualLighting, PUNCTUAL_LIGHTING_WGSL, type PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const extension='KHR_lights_punctual';
const sourceDocument={
  extensionsUsed:[extension],
  extensions:{[extension]:{lights:[
    {name:'directional',type:'directional',color:[0.8,0.65,0.4],intensity:1.7},
    {name:'point',type:'point',color:[0.35,0.7,1],intensity:8,range:9},
    {name:'spot',type:'spot',color:[1,0.45,0.2],intensity:11,range:8,spot:{innerConeAngle:0.16,outerConeAngle:0.55}},
  ]}},
  nodes:[
    {extensions:{[extension]:{light:0}}},
    {extensions:{[extension]:{light:1}}},
    {extensions:{[extension]:{light:2}}},
  ],
};
function matrix(elements: number[]): Float32Array { return new Float32Array(elements); }
const worldMatrices=[
  // Local -Z points down world -Y; source translates independently.
  matrix([1,0,0,0, 0,0,-1,0, 0,1,0,0, 0,0,0,1]),
  matrix([1,0,0,0, 0,1,0,0, 0,0,1,0, 2,3,1,1]),
  // Local -Z becomes world -Y; spot source at (0,4,0).
  matrix([1,0,0,0, 0,0,-1,0, 0,1,0,0, 0,4,0,1]),
];
type V3=readonly [number,number,number];
interface Sample { readonly point:V3; readonly normal:V3; readonly label:string; }
const samples:Sample[]=[
  {label:'all three sources contribute',point:[0,0,0],normal:[0.25,1,0.15]},
  {label:'point range falloff',point:[2,1,1],normal:[0,1,0]},
  {label:'spot cone cutoff',point:[4,0,0],normal:[0,1,0]},
];
function expected(lights:PunctualLighting[],sample:Sample):[number,number,number] {
  const out:[number,number,number]=[0,0,0];
  for(const light of lights){
    const value=evaluatePunctualLighting(light,sample.point);
    const normalLength=Math.hypot(sample.normal[0],sample.normal[1],sample.normal[2]);
    const cosine=Math.max(0,(sample.normal[0]*value.directionToLight[0]+sample.normal[1]*value.directionToLight[1]+sample.normal[2]*value.directionToLight[2])/normalLength);
    for(let c=0;c<3;c++) out[c]+=value.incidentRgb[c]*cosine;
  }
  return out;
}
const shader=PUNCTUAL_LIGHTING_WGSL+TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL+`
struct Sample { point: vec4<f32>, normal: vec4<f32> };
@group(0) @binding(0) var<storage,read> lightBuffer: TerraGltfPunctualLightBufferData;
@group(0) @binding(1) var<storage,read> sampleBuffer: array<Sample>;
@group(0) @binding(2) var<storage,read_write> outputBuffer: array<vec4<f32>>;
@compute @workgroup_size(1) fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
  let i=id.x;
  if(i>=arrayLength(&sampleBuffer) || i>=arrayLength(&outputBuffer)) { return; }
  let sample=sampleBuffer[i];
  var sum=vec3<f32>(0.0);
  for(var lightIndex=0u; lightIndex<lightBuffer.header.x; lightIndex+=1u) {
    sum += terraGltfPunctualLightLambertian(lightBuffer.lights[lightIndex],sample.point.xyz,sample.normal.xyz);
  }
  outputBuffer[i]=vec4<f32>(sum,f32(lightBuffer.header.x));
}
`;
function close(actual:number,expectedValue:number,label:string):void {
  if(!Number.isFinite(actual)||Math.abs(actual-expectedValue)>3e-4*Math.max(1,Math.abs(expectedValue)))
    throw new Error(`${label}: GPU ${actual}, CPU ${expectedValue}`);
}
async function run():Promise<void>{
  if(!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter) throw new Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice();
  let uncaptured='';
  const onError=(event:Event)=>{uncaptured=(event as GPUUncapturedErrorEvent).error.message;};
  device.addEventListener('uncapturederror',onError);
  void device.lost.then(info=>{if(info.reason!=='destroyed')uncaptured=`device lost: ${info.message}`;});
  let lightResource:Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>>|undefined;
  let sampleBuffer:GPUBuffer|undefined,outputBuffer:GPUBuffer|undefined,readback:GPUBuffer|undefined;
  try{
    const requiredLightBytes=16+4*80;
    const requiredSampleBytes=samples.length*32;
    if(requiredLightBytes>device.limits.maxStorageBufferBindingSize||requiredSampleBytes>device.limits.maxStorageBufferBindingSize||
       samples.length*16>device.limits.maxStorageBufferBindingSize||device.limits.maxStorageBuffersPerShaderStage<3)
      throw new Error('fixture exceeds device storage-buffer binding or stage-count limit');
    const module=device.createShaderModule({label:'glTF punctual light packed-buffer shader',code:shader});
    const info=await module.getCompilationInfo();
    const diagnostics=info.messages.filter(message=>message.type==='error');
    if(diagnostics.length) throw new Error(diagnostics.map(message=>`${message.lineNum}:${message.linePos} ${message.message}`).join('\n'));
    device.pushErrorScope('validation');
    let pipeline:GPUComputePipeline|undefined;
    let pipelineCreateError:unknown;
    try{pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'evaluate'}});}
    catch(error){pipelineCreateError=error;}
    const pipelineError=device.popErrorScope();
    const validationError=await pipelineError;
    if(pipelineCreateError) throw new Error(`pipeline creation failed: ${String(pipelineCreateError)}`);
    if(validationError) throw new Error(`shader pipeline validation failed: ${validationError.message}`);
    if(!pipeline) throw new Error('pipeline creation returned no pipeline');
    lightResource=await createGltfPunctualLightGpuBuffer(device,sourceDocument,worldMatrices,{capacity:4});
    if(lightResource.lightCount!==3) throw new Error(`expected 3 imported node-bound lights, got ${lightResource.lightCount}`);
    const sampleBytes=new ArrayBuffer(samples.length*32);
    const sf=new Float32Array(sampleBytes);
    samples.forEach((s,i)=>sf.set([s.point[0],s.point[1],s.point[2],0,s.normal[0],s.normal[1],s.normal[2],0],i*8));
    sampleBuffer=device.createBuffer({size:sampleBytes.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    outputBuffer=device.createBuffer({size:samples.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    readback=device.createBuffer({size:samples.length*16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    device.queue.writeBuffer(sampleBuffer,0,new Uint8Array(sampleBytes));
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:lightResource.buffer}},
      {binding:1,resource:{buffer:sampleBuffer}},
      {binding:2,resource:{buffer:outputBuffer}},
    ]});
    const encoder=device.createCommandEncoder({label:'glTF document to packed light buffer to compute readback'});
    const pass=encoder.beginComputePass();
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(samples.length);pass.end();
    encoder.copyBufferToBuffer(outputBuffer,0,readback,0,samples.length*16);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu=new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const lights= (await import('../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts')).adaptGltfPunctualLights(sourceDocument,worldMatrices);
    const lines:string[]=[];
    samples.forEach((sample,i)=>{
      const cpu=expected(lights,sample);
      for(let c=0;c<3;c++) close(gpu[i*4+c]!,cpu[c],`${sample.label} rgb[${c}]`);
      close(gpu[i*4+3]!,3,`${sample.label} light count`);
      lines.push(`PASS ${sample.label}: ${gpu[i*4].toFixed(6)}, ${gpu[i*4+1].toFixed(6)}, ${gpu[i*4+2].toFixed(6)}`);
    });
    if(uncaptured) throw new Error(`uncaptured GPU error: ${uncaptured}`);
    result.textContent=`PASS · parsed glTF bindings → transformed light buffer → shared WGSL → compute/readback matches CPU sum\n${lines.join('\n')}\nNo viewer integration, PBR, shadows, runtime readback, or performance claim. This verifies the packed adapter and a standalone diffuse-light accumulation only.`;
  }finally{
    device.removeEventListener('uncapturederror',onError);
    sampleBuffer?.destroy();outputBuffer?.destroy();readback?.destroy();
    await lightResource?.dispose();
    device.destroy();
  }
}
void run().catch(error=>{result.textContent=`FAIL · ${String(error)}`;result.style.color='#ff9a9a';});
