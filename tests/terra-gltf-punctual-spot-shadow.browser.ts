import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX, evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  createTerraPunctualSpotShadowMap,
  evaluateTerraGltfPunctualPbrSpotShadowDirectSum,
  prepareTerraPunctualSpotShadowFrame,
  prepareTerraPunctualSpotShadowUniform,
  projectTerraSpotShadowPoint,
  resolveTerraPunctualSpotShadowFrame,
  TERRA_PUNCTUAL_SPOT_SHADOW_PBR_WGSL,
  TERRA_PUNCTUAL_SPOT_SHADOW_WGSL,
} from '../src/terra/gltf/lighting/gltf-punctual-spot-shadow.ts';

const result=document.querySelector<HTMLPreElement>('#result')!;
const WIDTH=512,HEIGHT=512;
const probes=[
  {label:'receiver behind GLB center block',point:[0.25,0.1,0.2] as const},
  {label:'visible receiver beside block',point:[-1.5,0.1,0.2] as const},
  {label:'outside spot projection fails open',point:[3,0.1,0.2] as const},
] as const;
const material={baseColor:[0.68,0.72,0.78] as const,metallic:0,roughness:0.82};
const up:[number,number,number]=[0,1,0],view:[number,number,number]=[0,1,0];
function fail(message:string):never{throw new Error(message);}
function copyView(source:ArrayBufferView):Uint8Array<ArrayBuffer>{
 const out=new Uint8Array(new ArrayBuffer(source.byteLength));
 out.set(new Uint8Array(source.buffer,source.byteOffset,source.byteLength));return out;
}
function transformPoint(m:ArrayLike<number>,p:ArrayLike<number>):[number,number,number]{
 const x=p[0]!,y=p[1]!,z=p[2]!;
 return [m[0]!*x+m[4]!*y+m[8]!*z+m[12]!,m[1]!*x+m[5]!*y+m[9]!*z+m[13]!,m[2]!*x+m[6]!*y+m[10]!*z+m[14]!];
}
function sub(a:ArrayLike<number>,b:ArrayLike<number>):[number,number,number]{return[a[0]!-b[0]!,a[1]!-b[1]!,a[2]!-b[2]!];}
function cross(a:ArrayLike<number>,b:ArrayLike<number>):[number,number,number]{return[a[1]!*b[2]!-a[2]!*b[1]!,a[2]!*b[0]!-a[0]!*b[2]!,a[0]!*b[1]!-a[1]!*b[0]!];}
function dot(a:ArrayLike<number>,b:ArrayLike<number>):number{return a[0]!*b[0]!+a[1]!*b[1]!+a[2]!*b[2]!;}
function occluded(origin:ArrayLike<number>,target:ArrayLike<number>,triangles:readonly (readonly number[])[]):boolean{
 const ray=sub(target,origin);
 for(const tri of triangles){
  const v0=tri.slice(0,3),v1=tri.slice(3,6),v2=tri.slice(6,9);
  const edge1=sub(v1,v0),edge2=sub(v2,v0),p=cross(ray,edge2),det=dot(edge1,p);
  if(Math.abs(det)<1e-8)continue;
  const inv=1/det,tvec=sub(origin,v0),u=dot(tvec,p)*inv;
  if(u<0||u>1)continue;
  const q=cross(tvec,edge1),v=dot(ray,q)*inv;
  if(v<0||u+v>1)continue;
  const t=dot(edge2,q)*inv;
  if(t>1e-4&&t<1-1e-4)return true;
 }
 return false;
}
function assertClose(actual:number,expected:number,label:string):void{
 if(!Number.isFinite(actual)||Math.abs(actual-expected)>2e-3*Math.max(1,Math.abs(expected)))fail(label+': GPU '+actual+' CPU '+expected);
}
function makeBuffer(device:GPUDevice,track:GPUBuffer[],label:string,data:ArrayBufferView,usage:GPUBufferUsageFlags):GPUBuffer{
 const source=copyView(data);const aligned=Math.ceil(source.byteLength/4)*4;
 const bytes=new Uint8Array(new ArrayBuffer(aligned));bytes.set(source);
 const buffer=device.createBuffer({label,size:aligned,usage});track.push(buffer);device.queue.writeBuffer(buffer,0,bytes);return buffer;
}
async function run():Promise<void>{
 if(!navigator.gpu)fail('navigator.gpu unavailable');
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)fail('WebGPU adapter unavailable');
 const device=await adapter.requestDevice();
 const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];
 let lightResource:Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>>|undefined;
 let shadowMap:Awaited<ReturnType<typeof createTerraPunctualSpotShadowMap>>|undefined;
 let uncaptured='';let lost=false;
 const onError=(event:Event)=>{uncaptured=(event as GPUUncapturedErrorEvent).error.message;};
 device.addEventListener('uncapturederror',onError);
 void device.lost.then(info=>{if(info.reason!=='destroyed'){lost=true;uncaptured='device lost: '+info.message;}});
 try{
  const glb=buildTerraPunctualLightDemoGlb(),parsedGlb=parseGLB(glb),doc=parsedGlb.json;
  const mesh=parseStaticGLB(glb,{sceneHandling:'external',punctualLightsHandling:'external'});
  const scene=importGltfScene(doc,undefined,{externalExtensions:[KHR_LIGHTS_PUNCTUAL]});
  const matrices:Array<ArrayLike<number>|undefined>=Array.from({length:(doc.nodes as unknown[]).length},(_,i)=>scene.getNode(i)?.worldMatrix);
  const frameInput={document:doc,worldMatrices:matrices,sceneGeneration:1,frameVersion:1,lightIndex:2,nodeIndex:4};
  const frame=resolveTerraPunctualSpotShadowFrame(prepareTerraPunctualSpotShadowFrame(frameInput),frameInput);
  const lights=adaptGltfPunctualLights(doc,matrices);
  const meshInstance=scene.meshInstances[0];if(!meshInstance)fail('generated GLB has no mesh instance');
  const primitive=mesh.primitives[0];if(!primitive)fail('generated GLB has no imported primitive');
  const meshWorld=meshInstance.node.worldMatrix;
  const worldPositions=new Float32Array(primitive.positions.length);
  for(let i=0;i<primitive.positions.length;i+=3){
   const world=transformPoint(meshWorld,primitive.positions.subarray(i,i+3));
   worldPositions.set(world,i);
  }
  const triangles:number[][]=[];
  for(let i=0;i+2<primitive.indices.length;i+=3){
   const a=transformPoint(meshWorld,primitive.positions.subarray(primitive.indices[i]!*3,primitive.indices[i]!*3+3));
   const b=transformPoint(meshWorld,primitive.positions.subarray(primitive.indices[i+1]!*3,primitive.indices[i+1]!*3+3));
   const c=transformPoint(meshWorld,primitive.positions.subarray(primitive.indices[i+2]!*3,primitive.indices[i+2]!*3+3));
   triangles.push([...a,...b,...c]);
  }
  const source=parseGLB(glb).json;
  const node=scene.getNode(4)!;
  const lightPosition=[node.worldMatrix[12]!,node.worldMatrix[13]!,node.worldMatrix[14]!];
  const expectedVisible=probes.map(probe=>{
   const proj=projectTerraSpotShadowPoint(frame,probe.point);
   return proj===null?1:occluded(lightPosition,probe.point,triangles)?0:1;
  });
  if(expectedVisible[0]!==0||expectedVisible[1]!==1)fail('fixture probe selection is not a robust blocked/lit pair: '+expectedVisible.join(','));
  const projectionChecks=probes.map(p=>projectTerraSpotShadowPoint(frame,p.point));
  if(!projectionChecks[0]||!projectionChecks[1])fail('blocked and visible control points must lie inside the spot frustum');
  const shadowUniform=prepareTerraPunctualSpotShadowUniform(frame,WIDTH,HEIGHT,{radius:0,receiverBias:0.001});
  shadowMap=await createTerraPunctualSpotShadowMap(device,WIDTH,HEIGHT);
  const target=shadowMap.target;if(!target)fail('spot shadow map allocation returned no target');
  // The texture is borrowed from shadowMap and is retired by its owner below.
  const cameraBytes=new Uint8Array(new ArrayBuffer(64));cameraBytes.set(new Uint8Array(frame.lightViewProjection.buffer,frame.lightViewProjection.byteOffset,64));
  const cameraBuffer=makeBuffer(device,buffers,'spot perspective camera matrix',cameraBytes,GPUBufferUsage.UNIFORM);
  const vertexBuffer=makeBuffer(device,buffers,'actual GLB world-space caster positions',worldPositions,GPUBufferUsage.VERTEX);
  const indexBuffer=makeBuffer(device,buffers,'actual GLB triangle indices',primitive.indices,GPUBufferUsage.INDEX);
  const renderShader=device.createShaderModule({label:'spot light perspective depth pass',code:`
struct Camera { viewProjection: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
struct VertexIn { @location(0) position: vec3<f32> }
@vertex fn vs(input:VertexIn)->@builtin(position) vec4<f32>{
 return camera.viewProjection*vec4<f32>(input.position,1.0);
}`});
  const renderInfo=await renderShader.getCompilationInfo();
  const renderErrors=renderInfo.messages.filter(m=>m.type==='error');
  if(renderErrors.length)fail('shadow vertex WGSL failed: '+renderErrors.map(e=>e.lineNum+':'+e.linePos+' '+e.message).join('\n'));
  device.pushErrorScope('validation');
  let depthPipeline:GPURenderPipeline|undefined,createError:unknown;
  try{depthPipeline=device.createRenderPipeline({label:'spot shadow depth-only pipeline',layout:'auto',
   vertex:{module:renderShader,entryPoint:'vs',buffers:[{arrayStride:12,stepMode:'vertex',attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]},
   primitive:{topology:'triangle-list',cullMode:'none'},
   depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'}});
  }catch(error){createError=error;}
  const validation=await device.popErrorScope();if(createError)fail('shadow pipeline creation failed: '+String(createError));if(validation)fail('shadow pipeline validation failed: '+validation.message);
  if(!depthPipeline)fail('shadow depth pipeline missing');
  const cameraGroup=device.createBindGroup({layout:depthPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:cameraBuffer}}]});
  const casterEncoder=device.createCommandEncoder({label:'render generated GLB geometry into selected spot perspective depth map'});
  const casterPass=casterEncoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:target.view,depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
  casterPass.setPipeline(depthPipeline);casterPass.setBindGroup(0,cameraGroup);casterPass.setVertexBuffer(0,vertexBuffer);
  casterPass.setIndexBuffer(indexBuffer,'uint32');casterPass.drawIndexed(primitive.indices.length);casterPass.end();
  device.queue.submit([casterEncoder.finish()]);

  lightResource=await createGltfPunctualLightGpuBuffer(device,doc,matrices,{capacity:3});
  const sampleBytes=new ArrayBuffer(probes.length*48),sampleFloats=new Float32Array(sampleBytes);
  probes.forEach((probe,i)=>sampleFloats.set([...probe.point,0,...up,0,...view,0],i*12));
  const probeBuffer=makeBuffer(device,buffers,'world-space receiver probes',sampleFloats,GPUBufferUsage.STORAGE);
  const outputBuffer=device.createBuffer({label:'spot shadow direct result and visibility',size:probes.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});buffers.push(outputBuffer);
  const readback=device.createBuffer({label:'spot shadow readback',size:probes.length*16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(readback);
  const uniformBuffer=makeBuffer(device,buffers,'selected spot shadow uniform',shadowUniform,GPUBufferUsage.UNIFORM);
  const shaderCode=TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX+'\n'+TERRA_PUNCTUAL_SPOT_SHADOW_WGSL+'\n'+TERRA_PUNCTUAL_SPOT_SHADOW_PBR_WGSL+`
struct Probe { point:vec4<f32>, normal:vec4<f32>, viewDirection:vec4<f32> }
@group(0) @binding(0) var<storage,read> lightBuffer:TerraGltfPunctualLightBufferData;
@group(0) @binding(1) var<storage,read> probes:array<Probe>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn evaluate(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=arrayLength(&probes)||i>=arrayLength(&output)){return;}
 let p=probes[i];
 let rgb=terraGltfPunctualPbrDirectSumSpotShadow(&lightBuffer,p.point.xyz,p.normal.xyz,p.viewDirection.xyz,vec3<f32>(0.68,0.72,0.78),0.0,0.82);
 let clip=terraSpotShadow.lightViewProjection*vec4<f32>(p.point.xyz,1.0);
 let visibility=terraSpotShadowVisibility(clip,terraSpotShadow.texelSize,terraSpotShadow.receiverBias,terraSpotShadow.sourceKey.y);
 output[i]=vec4<f32>(rgb,visibility);
}`;
  const computeShader=device.createShaderModule({label:'shared punctual direct PBR with selected-spot-only shadow',code:shaderCode});
  const compilation=await computeShader.getCompilationInfo();
  const shaderErrors=compilation.messages.filter(m=>m.type==='error');
  if(shaderErrors.length)fail('shadow/PBR WGSL failed: '+shaderErrors.map(e=>e.lineNum+':'+e.linePos+' '+e.message).join('\n'));
  device.pushErrorScope('validation');let computePipeline:GPUComputePipeline|undefined,computeCreateError:unknown;
  try{computePipeline=device.createComputePipeline({label:'selected spot shadow direct PBR compute fixture',layout:'auto',compute:{module:computeShader,entryPoint:'evaluate'}});}
  catch(error){computeCreateError=error;}
  const computeValidation=await device.popErrorScope();if(computeCreateError)fail('spot PBR compute pipeline failed: '+String(computeCreateError));if(computeValidation)fail('spot PBR compute validation failed: '+computeValidation.message);
  if(!computePipeline)fail('spot compute pipeline missing');
  const group0=device.createBindGroup({layout:computePipeline.getBindGroupLayout(0),entries:[
   {binding:0,resource:{buffer:lightResource.buffer}},{binding:1,resource:{buffer:probeBuffer}},
   {binding:2,resource:{buffer:outputBuffer}},{binding:5,resource:{buffer:uniformBuffer}},
  ]});
  const group3=device.createBindGroup({layout:computePipeline.getBindGroupLayout(3),entries:[
   {binding:0,resource:target.view},
  ]});
  const computeEncoder=device.createCommandEncoder({label:'selected spot-only shadow visibility/PBR readback'});
  const computePass=computeEncoder.beginComputePass();computePass.setPipeline(computePipeline);computePass.setBindGroup(0,group0);computePass.setBindGroup(3,group3);
  computePass.dispatchWorkgroups(probes.length);computePass.end();computeEncoder.copyBufferToBuffer(outputBuffer,0,readback,0,probes.length*16);
  device.queue.submit([computeEncoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);const gpu=new Float32Array(readback.getMappedRange().slice(0));readback.unmap();
  const lines:string[]=[];
  probes.forEach((probe,i)=>{
   const expected=evaluateTerraGltfPunctualPbrSpotShadowDirectSum(lights,probe.point,up,view,material,frame,()=>expectedVisible[i]!);
   for(let c=0;c<3;c++)assertClose(gpu[i*4+c]!,expected[c]!,probe.label+' direct rgb '+c);
   assertClose(gpu[i*4+3]!,expectedVisible[i]!,probe.label+' shadow visibility');
   lines.push(probe.label+': visibility '+gpu[i*4+3]!.toFixed(3)+', RGB ['+gpu[i*4].toFixed(4)+', '+gpu[i*4+1].toFixed(4)+', '+gpu[i*4+2].toFixed(4)+']');
  });
  if(uncaptured||lost)fail('uncaptured GPU failure: '+uncaptured);
  result.textContent='PASS — actual generated GLB geometry rendered from its selected spot perspective camera; source-indexed direct PBR shadows only spot index 2. '+lines.join('\n')+
   '\nBound: one depth32float map '+WIDTH+'×'+HEIGHT+' ('+(WIDTH*HEIGHT*4)+' B), radius 0 PCF in this exact-pixel fixture; point shadows not supported. No viewer/performance claim.';
 }finally{
  try{await device.queue.onSubmittedWorkDone();}catch{/* loss */}
  for(const buffer of buffers){try{buffer.destroy();}catch{/* cleanup */}}
  for(const texture of textures){try{texture.destroy();}catch{/* cleanup */}}
  try{await lightResource?.dispose();}catch{/* cleanup */}
  try{await shadowMap?.dispose();}catch{/* cleanup */}
  device.removeEventListener('uncapturederror',onError);try{device.destroy();}catch{/* cleanup */}
 }
}
void run().catch(error=>{result.textContent='FAIL — '+(error instanceof Error?error.stack??error.message:String(error));});
