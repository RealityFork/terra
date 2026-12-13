import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { KHR_LIGHTS_PUNCTUAL } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  createTerraPunctualPointShadowMap,
  evaluateTerraGltfPunctualPbrPointShadowDirectSum,
  prepareTerraPunctualPointShadowFrame,
  prepareTerraPunctualPointShadowUniform,
  resolveTerraPunctualPointShadowFrame,
  TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL,
  TERRA_PUNCTUAL_POINT_SHADOW_WGSL,
} from '../src/terra/gltf/lighting/gltf-punctual-point-shadow.ts';

const result=document.querySelector<HTMLPreElement>('#result')!;
const FACE_SIZE=128;
const probes=[
  {label:'receiver behind generated GLB center block',point:[0.25,0.1,0.2] as const},
  {label:'visible receiver beside block',point:[-1.5,0.1,0.2] as const},
  {label:'receiver beyond point range',point:[2.25,2.1,9] as const},
] as const;
const normal=[0,1,0] as const,view=[0,1,0] as const;
const material={baseColor:[0.68,0.72,0.78] as const,metallic:0,roughness:0.82};
function fail(message:string):never{throw new Error(message);}
function copyView(source:ArrayBufferView):Uint8Array<ArrayBuffer>{
 const out=new Uint8Array(new ArrayBuffer(source.byteLength));
 out.set(new Uint8Array(source.buffer,source.byteOffset,source.byteLength));return out;
}
function makeBuffer(device:GPUDevice,track:GPUBuffer[],label:string,data:ArrayBufferView,usage:GPUBufferUsageFlags):GPUBuffer{
 const source=copyView(data),aligned=Math.ceil(source.byteLength/4)*4,bytes=new Uint8Array(new ArrayBuffer(aligned));bytes.set(source);
 const buffer=device.createBuffer({label,size:aligned,usage:usage|GPUBufferUsage.COPY_DST});track.push(buffer);device.queue.writeBuffer(buffer,0,bytes);return buffer;
}
function transformPoint(m:ArrayLike<number>,p:ArrayLike<number>):[number,number,number]{
 const x=p[0]!,y=p[1]!,z=p[2]!;
 return[m[0]!*x+m[4]!*y+m[8]!*z+m[12]!,m[1]!*x+m[5]!*y+m[9]!*z+m[13]!,m[2]!*x+m[6]!*y+m[10]!*z+m[14]!];
}
function sub(a:ArrayLike<number>,b:ArrayLike<number>):[number,number,number]{return[a[0]!-b[0]!,a[1]!-b[1]!,a[2]!-b[2]!];}
function cross(a:ArrayLike<number>,b:ArrayLike<number>):[number,number,number]{return[a[1]!*b[2]!-a[2]!*b[1]!,a[2]!*b[0]!-a[0]!*b[2]!,a[0]!*b[1]!-a[1]!*b[0]!];}
function dot(a:ArrayLike<number>,b:ArrayLike<number>):number{return a[0]!*b[0]!+a[1]!*b[1]!+a[2]!*b[2]!;}
function occluded(origin:ArrayLike<number>,target:ArrayLike<number>,triangles:readonly (readonly number[])[]):boolean{
 const ray=sub(target,origin);
 for(const tri of triangles){
  const v0=tri.slice(0,3),v1=tri.slice(3,6),v2=tri.slice(6,9),edge1=sub(v1,v0),edge2=sub(v2,v0);
  const p=cross(ray,edge2),det=dot(edge1,p);if(Math.abs(det)<1e-8)continue;
  const inv=1/det,tvec=sub(origin,v0),u=dot(tvec,p)*inv;if(u<0||u>1)continue;
  const q=cross(tvec,edge1),v=dot(ray,q)*inv;if(v<0||u+v>1)continue;
  const t=dot(edge2,q)*inv;if(t>1e-4&&t<1-1e-4)return true;
 }
 return false;
}
function close(actual:number,expected:number,label:string):void{
 if(!Number.isFinite(actual)||Math.abs(actual-expected)>0.004*Math.max(1,Math.abs(expected)))
  fail(label+': GPU '+actual+' CPU '+expected);
}
async function run():Promise<void>{
 if(!navigator.gpu)fail('navigator.gpu unavailable');
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)fail('WebGPU adapter unavailable');
 const device=await adapter.requestDevice(),buffers:GPUBuffer[]=[];
 let lightResource:Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>>|undefined;
 let cube:Awaited<ReturnType<typeof createTerraPunctualPointShadowMap>>|undefined;
 let uncaptured='',lost=false;
 const onError=(event:Event)=>{uncaptured=(event as GPUUncapturedErrorEvent).error.message;};
 device.addEventListener('uncapturederror',onError);
 void device.lost.then(info=>{if(info.reason!=='destroyed'){lost=true;uncaptured='device lost: '+info.message;}});
 try{
  const glb=buildTerraPunctualLightDemoGlb(),doc=parseGLB(glb).json;
  const staticScene=parseStaticGLB(glb,{sceneHandling:'external',punctualLightsHandling:'external'});
  const scene=importGltfScene(doc,undefined,{externalExtensions:[KHR_LIGHTS_PUNCTUAL]});
  const matrices:Array<ArrayLike<number>|undefined>=Array.from({length:(doc.nodes as unknown[]).length},(_,i)=>scene.getNode(i)?.worldMatrix);
  const frameInput={document:doc,worldMatrices:matrices,sceneGeneration:3,frameVersion:8,lightIndex:1,nodeIndex:3};
  const frame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(frameInput),frameInput);
  const lights=adaptGltfPunctualLights(doc,matrices),sourceNode=scene.getNode(3);
  if(!sourceNode||!staticScene.primitives[0])fail('generated GLB scene input missing');
  const lightPosition=[sourceNode.worldMatrix[12]!,sourceNode.worldMatrix[13]!,sourceNode.worldMatrix[14]!];
  const instance=scene.meshInstances[0];if(!instance)fail('generated GLB has no mesh instance');
  const primitive=staticScene.primitives[0],meshWorld=instance.node.worldMatrix;
  const worldPositions=new Float32Array(primitive.positions.length),triangles:number[][]=[];
  for(let i=0;i<primitive.positions.length;i+=3)worldPositions.set(transformPoint(meshWorld,primitive.positions.subarray(i,i+3)),i);
  for(let i=0;i+2<primitive.indices.length;i+=3){
   const a=primitive.indices[i]!*3,b=primitive.indices[i+1]!*3,c=primitive.indices[i+2]!*3;
   triangles.push([...transformPoint(meshWorld,primitive.positions.subarray(a,a+3)),...transformPoint(meshWorld,primitive.positions.subarray(b,b+3)),...transformPoint(meshWorld,primitive.positions.subarray(c,c+3))]);
  }
  const expectedVisible=probes.map(p=>occluded(lightPosition,p.point,triangles)?0:1);
  if(expectedVisible[0]!==0||expectedVisible[1]!==1)fail('GLB control probes do not distinguish blocked and visible: '+expectedVisible.join(','));
  cube=await createTerraPunctualPointShadowMap(device,FACE_SIZE);
  const target=cube.target;if(!target)fail('point shadow cube allocation returned no target');
  const cameraBuffers=frame.faceViewProjections.map((matrix,face)=>makeBuffer(device,buffers,'point shadow face '+face+' camera',matrix,GPUBufferUsage.UNIFORM));
  const vertexBuffer=makeBuffer(device,buffers,'actual generated GLB world-space caster positions',worldPositions,GPUBufferUsage.VERTEX);
  const indexBuffer=makeBuffer(device,buffers,'actual generated GLB triangle indices',primitive.indices,GPUBufferUsage.INDEX);
  const shadowVertex=device.createShaderModule({label:'point shadow face depth vertex shader',code:`
struct Camera{viewProjection:mat4x4<f32>}
@group(0) @binding(0) var<uniform> camera:Camera;
struct In{@location(0) position:vec3<f32>}
@vertex fn vs(input:In)->@builtin(position) vec4<f32>{return camera.viewProjection*vec4<f32>(input.position,1.0);}
`});
  const vertexInfo=await shadowVertex.getCompilationInfo(),vertexErrors=vertexInfo.messages.filter(m=>m.type==='error');
  if(vertexErrors.length)fail('point depth vertex WGSL: '+vertexErrors.map(m=>m.message).join('\n'));
  device.pushErrorScope('validation');let depthPipeline:GPURenderPipeline|undefined,depthError:unknown;
  try{depthPipeline=device.createRenderPipeline({label:'point cube depth-only pipeline',layout:'auto',
   vertex:{module:shadowVertex,entryPoint:'vs',buffers:[{arrayStride:12,stepMode:'vertex',attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]},
   primitive:{topology:'triangle-list',cullMode:'none'},depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'}});}
  catch(error){depthError=error;}
  const depthValidation=await device.popErrorScope();
  if(depthError)fail('point depth pipeline failed: '+String(depthError));if(depthValidation)fail('point depth pipeline validation: '+depthValidation.message);
  if(!depthPipeline)fail('point depth pipeline missing');
  const faceGroups=cameraBuffers.map(buffer=>device.createBindGroup({layout:depthPipeline!.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer}}]}));
  const caster=device.createCommandEncoder({label:'render generated GLB into six point shadow cube faces'});
  for(let face=0;face<6;face++){
   const pass=caster.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:target.faceViews[face]!,depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
   pass.setPipeline(depthPipeline);pass.setBindGroup(0,faceGroups[face]!);pass.setVertexBuffer(0,vertexBuffer);pass.setIndexBuffer(indexBuffer,'uint32');pass.drawIndexed(primitive.indices.length);pass.end();
  }
  device.queue.submit([caster.finish()]);
  lightResource=await createGltfPunctualLightGpuBuffer(device,doc,matrices,{capacity:3});
  const probeData=new Float32Array(probes.length*12);
  probes.forEach((probe,i)=>probeData.set([...probe.point,0,...normal,0,...view,0],i*12));
  const probeBuffer=makeBuffer(device,buffers,'point direct-PBR receiver probes',probeData,GPUBufferUsage.STORAGE);
  const outputBuffer=device.createBuffer({label:'point shadow direct result and visibility',size:probes.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});buffers.push(outputBuffer);
  const readback=device.createBuffer({label:'point shadow output readback',size:probes.length*16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(readback);
  const uniform=prepareTerraPunctualPointShadowUniform(frame,FACE_SIZE,FACE_SIZE,{radius:1,receiverBias:0.001});
  const uniformBuffer=makeBuffer(device,buffers,'six-face point shadow uniform',uniform,GPUBufferUsage.UNIFORM);
  const shader=device.createShaderModule({label:'selected point-only shadow in shared direct PBR',code:TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX+'\n'+TERRA_PUNCTUAL_POINT_SHADOW_WGSL+'\n'+TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL+`
struct Probe{point:vec4<f32>,normal:vec4<f32>,viewDirection:vec4<f32>}
@group(0) @binding(0) var<storage,read> lightBuffer:TerraGltfPunctualLightBufferData;
@group(0) @binding(1) var<storage,read> probes:array<Probe>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn evaluate(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=arrayLength(&probes)||i>=arrayLength(&output)){return;}
 let p=probes[i];
 let rgb=terraGltfPunctualPbrDirectSumPointShadow(&lightBuffer,p.point.xyz,p.normal.xyz,p.viewDirection.xyz,vec3<f32>(0.68,0.72,0.78),0.0,0.82);
 let visibility=terraPointShadowVisibility(p.point.xyz,terraPointShadow.sourceKey.y,terraPointShadow.parameters.x);
 output[i]=vec4<f32>(rgb,visibility);
}`});
  const info=await shader.getCompilationInfo(),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)fail('point shadow/PBR WGSL failed: '+errors.map(m=>m.lineNum+':'+m.linePos+' '+m.message).join('\n'));
  device.pushErrorScope('validation');let pipeline:GPUComputePipeline|undefined,pipelineError:unknown;
  try{pipeline=device.createComputePipeline({label:'point shadow/PBR compute readback',layout:'auto',compute:{module:shader,entryPoint:'evaluate'}});}
  catch(error){pipelineError=error;}
  const validation=await device.popErrorScope();
  if(pipelineError)fail('point PBR compute pipeline failed: '+String(pipelineError));if(validation)fail('point PBR compute validation: '+validation.message);
  if(!pipeline)fail('point PBR compute pipeline missing');
  const group0=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
   {binding:0,resource:{buffer:lightResource.buffer}},{binding:1,resource:{buffer:probeBuffer}},
   {binding:2,resource:{buffer:outputBuffer}},{binding:6,resource:{buffer:uniformBuffer}},
  ]});
  const group3=device.createBindGroup({layout:pipeline.getBindGroupLayout(3),entries:[{binding:0,resource:target.arrayView}]});
  const encoder=device.createCommandEncoder({label:'sample point cube shadows and evaluate direct PBR'});
  const compute=encoder.beginComputePass();compute.setPipeline(pipeline);compute.setBindGroup(0,group0);compute.setBindGroup(3,group3);
  compute.dispatchWorkgroups(probes.length);compute.end();encoder.copyBufferToBuffer(outputBuffer,0,readback,0,probes.length*16);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);const actual=new Float32Array(readback.getMappedRange().slice(0));readback.unmap();
  const lines:string[]=[];
  probes.forEach((probe,i)=>{
   const expected=evaluateTerraGltfPunctualPbrPointShadowDirectSum(lights,probe.point,normal,view,material,frame,()=>expectedVisible[i]!);
   for(let channel=0;channel<3;channel++)close(actual[i*4+channel]!,expected[channel]!,probe.label+' RGB '+channel);
   close(actual[i*4+3]!,expectedVisible[i]!,probe.label+' visibility');
   lines.push(probe.label+': visibility '+actual[i*4+3]!.toFixed(3)+', RGB ['+actual[i*4]!.toFixed(4)+', '+actual[i*4+1]!.toFixed(4)+', '+actual[i*4+2]!.toFixed(4)+']');
  });
  if(lost||uncaptured)fail('GPU failure: '+uncaptured);
  result.textContent='PASS — generated GLB point node rendered into all six depth-array faces; selected point index 1 shadows only its own direct PBR contribution. '+lines.join('\n')+
   '\nBound: '+FACE_SIZE+'×'+FACE_SIZE+'×6 depth32float texels ('+(FACE_SIZE*FACE_SIZE*6*4)+' bytes), 3×3 face-remapped PCF. Point/spot/receiver tie and cross-face sampling are numerical prototype checks, not viewer/performance claims.';
 }finally{
  try{await device.queue.onSubmittedWorkDone();}catch{/* device lost */}
  for(const buffer of buffers){try{buffer.destroy();}catch{/* cleanup */}}
  try{await lightResource?.dispose();}catch{/* cleanup */}
  try{await cube?.dispose();}catch{/* cleanup */}
  device.removeEventListener('uncapturederror',onError);try{device.destroy();}catch{/* cleanup */}
 }
}
void run().catch(error=>{result.textContent='FAIL — '+(error instanceof Error?error.stack??error.message:String(error));});
