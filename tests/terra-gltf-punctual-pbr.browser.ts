import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluateGltfPunctualPbrDirectSum, TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX, type TerraGltfPunctualPbrMaterial } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import type { LightingVec3 } from '../src/terra/lighting/punctual-lighting.ts';

const result=document.querySelector<HTMLPreElement>('#result')!;
const ext='KHR_lights_punctual';
const documentData={
  extensionsUsed:[ext],
  extensions:{[ext]:{lights:[
    {type:'directional',color:[0.8,0.65,0.4],intensity:1.7},
    {type:'point',color:[0.35,0.7,1],intensity:8,range:9},
    {type:'spot',color:[1,0.45,0.2],intensity:11,range:8,spot:{innerConeAngle:0.16,outerConeAngle:0.55}},
  ]}},
  nodes:[
    {extensions:{[ext]:{light:0}}},
    {extensions:{[ext]:{light:1}}},
    {extensions:{[ext]:{light:2}}},
  ],
};
function mat(elements:number[]):Float32Array{return new Float32Array(elements);}
const worldMatrices=[
  mat([1,0,0,0, 0,0,-1,0, 0,1,0,0, 0,0,0,1]),
  mat([1,0,0,0, 0,1,0,0, 0,0,1,0, 2,3,1,1]),
  mat([1,0,0,0, 0,0,-1,0, 0,1,0,0, 0,4,0,1]),
];
interface SurfaceCase{
  readonly label:string; readonly point:LightingVec3; readonly normal:LightingVec3;
  readonly view:LightingVec3; readonly material:TerraGltfPunctualPbrMaterial;
}
const surfaces:SurfaceCase[]=[
  {label:'dielectric sum: directional + point + spot',point:[0,0,0],normal:[0,1,0],view:[0,1,1],
    material:{baseColor:[0.72,0.36,0.18],metallic:0,roughness:0.48}},
  {label:'metallic rough highlight and range',point:[2,1,1],normal:[0,1,0],view:[0.2,0.9,0.3],
    material:{baseColor:[0.85,0.62,0.3],metallic:0.82,roughness:0.2}},
  {label:'high roughness with spot cone cutoff',point:[4,0,0],normal:[0,1,0],view:[0,1,1],
    material:{baseColor:[0.3,0.65,0.9],metallic:0.15,roughness:0.92}},
  {label:'back-facing surface',point:[0,0,0],normal:[0,-1,0],view:[0,1,1],
    material:{baseColor:[1,1,1],metallic:0,roughness:0.35}},
];
const shader=TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX+`
struct TerraPunctualPbrSurface {
  point: vec4<f32>,
  normal: vec4<f32>,
  view: vec4<f32>,
  baseColor: vec4<f32>,
  material: vec4<f32>,
};
@group(0) @binding(0) var<storage,read> lights: TerraGltfPunctualLightBufferData;
@group(0) @binding(1) var<storage,read> surfaces: array<TerraPunctualPbrSurface>;
@group(0) @binding(2) var<storage,read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1) fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
  let i=id.x;
  if(i>=arrayLength(&surfaces)||i>=arrayLength(&output)){return;}
  let surface=surfaces[i];
  let radiance=terraGltfPunctualPbrDirectSum(&lights,surface.point.xyz,surface.normal.xyz,
    surface.view.xyz,surface.baseColor.rgb,surface.material.x,surface.material.y);
  output[i]=vec4<f32>(radiance,f32(lights.header.x));
}
`;
function close(actual:number,expected:number,label:string):void{
  if(!Number.isFinite(actual)||Math.abs(actual-expected)>4e-3*Math.max(1,Math.abs(expected)))
    throw new Error(`${label}: GPU ${actual}, CPU ${expected}`);
}
async function run():Promise<void>{
  if(!navigator.gpu)throw new Error('navigator.gpu unavailable');
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter)throw new Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice();
  let gpuError='';
  const onError=(event:Event)=>{gpuError=(event as GPUUncapturedErrorEvent).error.message;};
  device.addEventListener('uncapturederror',onError);
  void device.lost.then(info=>{if(info.reason!=='destroyed')gpuError=`device lost: ${info.message}`;});
  let lightResources:Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>>|undefined;
  let surfaceBuffer:GPUBuffer|undefined,outputBuffer:GPUBuffer|undefined,readback:GPUBuffer|undefined;
  try{
    const lightBytes=16+4*80,surfaceBytes=surfaces.length*80,outputBytes=surfaces.length*16;
    if(lightBytes>device.limits.maxStorageBufferBindingSize||surfaceBytes>device.limits.maxStorageBufferBindingSize||
       outputBytes>device.limits.maxStorageBufferBindingSize||device.limits.maxStorageBuffersPerShaderStage<3)
      throw new Error('fixture exceeds WebGPU storage limits');
    const module=device.createShaderModule({label:'bounded glTF punctual direct PBR sum',code:shader});
    const info=await module.getCompilationInfo();
    const errors=info.messages.filter(message=>message.type==='error');
    if(errors.length)throw new Error(errors.map(e=>`${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
    device.pushErrorScope('validation');
    let pipeline:GPUComputePipeline|undefined,createError:unknown;
    try{pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'evaluate'}});}
    catch(error){createError=error;}
    const validation=await device.popErrorScope();
    if(createError)throw new Error(`pipeline create failed: ${String(createError)}`);
    if(validation)throw new Error(`pipeline validation failed: ${validation.message}`);
    if(!pipeline)throw new Error('pipeline missing');

    lightResources=await createGltfPunctualLightGpuBuffer(device,documentData,worldMatrices,{capacity:4});
    const surfaceData=new ArrayBuffer(surfaceBytes),f=new Float32Array(surfaceData);
    surfaces.forEach((s,i)=>{
      const o=i*20;
      f.set([s.point[0],s.point[1],s.point[2],0],o);
      f.set([s.normal[0],s.normal[1],s.normal[2],0],o+4);
      f.set([s.view[0],s.view[1],s.view[2],0],o+8);
      f.set([s.material.baseColor[0],s.material.baseColor[1],s.material.baseColor[2],1],o+12);
      f.set([s.material.metallic,s.material.roughness,0,0],o+16);
    });
    surfaceBuffer=device.createBuffer({size:surfaceBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    outputBuffer=device.createBuffer({size:outputBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    readback=device.createBuffer({size:outputBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    device.queue.writeBuffer(surfaceBuffer,0,new Uint8Array(surfaceData));
    const bindGroup=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:lightResources.buffer}},
      {binding:1,resource:{buffer:surfaceBuffer}},
      {binding:2,resource:{buffer:outputBuffer}},
    ]});
    const encoder=device.createCommandEncoder({label:'multi-light direct PBR integration fixture'});
    const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bindGroup);
    pass.dispatchWorkgroups(surfaces.length);pass.end();
    encoder.copyBufferToBuffer(outputBuffer,0,readback,0,outputBytes);device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu=new Float32Array(readback.getMappedRange().slice(0));readback.unmap();
    const lights=adaptGltfPunctualLights(documentData,worldMatrices);
    const lines:string[]=[];
    surfaces.forEach((surface,i)=>{
      const cpu=evaluateGltfPunctualPbrDirectSum(lights,surface.point,surface.normal,surface.view,surface.material);
      for(let c=0;c<3;c++)close(gpu[i*4+c]!,cpu[c]!,`${surface.label} channel ${c}`);
      close(gpu[i*4+3]!,3,`${surface.label} imported-light count`);
      lines.push(`PASS ${surface.label}: [${gpu[i*4].toFixed(5)}, ${gpu[i*4+1].toFixed(5)}, ${gpu[i*4+2].toFixed(5)}]`);
    });
    if(gpuError)throw new Error(`uncaptured GPU error: ${gpuError}`);
    result.textContent=`PASS · imported directional/point/spot packed buffer → bounded direct GGX sum → CPU reference\n${lines.join('\n')}\nNo ambient, IBL/GI, shadows, viewer integration, or performance claim. This fixture checks standalone direct metallic-roughness math only.`;
  }finally{
    device.removeEventListener('uncapturederror',onError);
    surfaceBuffer?.destroy();outputBuffer?.destroy();readback?.destroy();
    await lightResources?.dispose();
    device.destroy();
  }
}
void run().catch(error=>{result.textContent=`FAIL · ${String(error)}`;result.style.color='#ff9a9a';});
