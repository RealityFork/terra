/**
 * Optional renderer-facing pipeline and group-0 scene binding for imported punctual lights.
 * It reuses the current viewer material/model groups and source PBR material shader, replacing
 * only the legacy single-light direct call. This pipeline is direct-only: callers must select
 * their existing shadow/CSM/SSAO/other gated pipeline while those modes are active.
 *
 * The created group 0 binds the viewer's existing SceneUniforms and DiffuseShUniforms plus
 * the 16-byte-header/80-byte-record imported light buffer. Updates and draw submissions must
 * use the same GPUDevice and one queue order. A fallback pipeline/group can be supplied for
 * disabled, missing, lost, disposed, or zero-count light sets.
 */
import { terraViewerShader } from '../../viewer/materials/viewer-shader.ts';
import { TERRA_GLTF_PUNCTUAL_PBR_WGSL } from './gltf-punctual-pbr.ts';
import { TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL } from './gltf-punctual-light-gpu.ts';
import { PUNCTUAL_LIGHTING_WGSL } from '../../lighting/punctual-lighting.ts';
import {
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES,
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES,
  type TerraGltfPunctualLightGpuBuffer,
} from './gltf-punctual-light-gpu.ts';
import type { GltfAlphaMode } from '../../materials/pbr.ts';

const SCENE_UNIFORMS_BYTES=112;
const DIFFUSE_SH_UNIFORMS_BYTES=160;
const LIGHT_BUFFER_MIN_BYTES=TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES+TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES;
const VERTEX_STAGE=0x1;
const FRAGMENT_STAGE=0x2;
const BLEND_STATE:GPUBlendState={
  color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha',operation:'add'},
  alpha:{srcFactor:'one',dstFactor:'one-minus-src-alpha',operation:'add'},
};

export class TerraGltfPunctualPbrRendererError extends Error {
  constructor(message:string){super(message);this.name='TerraGltfPunctualPbrRendererError';}
}
function fail(message:string):never{throw new TerraGltfPunctualPbrRendererError(message);}
function gpuErrorMessage(error:unknown):string {
  if(error&&typeof error==='object'&&'message' in error) return String((error as {message:unknown}).message);
  return error instanceof Error?error.message:String(error);
}
function replaceOnce(source:string,needle:string,replacement:string,label:string):string {
  const at=source.indexOf(needle);
  if(at<0||source.indexOf(needle,at+needle.length)>=0) fail('viewer shader seam '+label+' is missing or ambiguous');
  return source.slice(0,at)+replacement+source.slice(at+needle.length);
}

export function composeTerraGltfPunctualPbrViewerShader(sourceShader:string=terraViewerShader):string {
  const structMarker='struct SceneUniforms {';
  const injected=sourceShader.indexOf(structMarker);
  if(injected<0||sourceShader.indexOf(structMarker,injected+structMarker.length)>=0) {
    fail('viewer SceneUniforms shader seam is missing or ambiguous');
  }
  let shader=sourceShader.slice(0,injected)+PUNCTUAL_LIGHTING_WGSL+'\n'+TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL+'\n'+
    TERRA_GLTF_PUNCTUAL_PBR_WGSL+'\n'+sourceShader.slice(injected);
  shader=replaceOnce(shader,
    '@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;',
    '@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;\n'+
      '@group(0) @binding(2) var<storage, read> punctualLights: TerraGltfPunctualLightBufferData;',
    'scene storage binding');
  const callStart='  let direct = terraPbrDirectLighting(';
  const start=shader.indexOf(callStart);
  if(start<0||shader.indexOf(callStart,start+callStart.length)>=0) {
    fail('viewer direct-light call seam is missing or ambiguous');
  }
  const end=shader.indexOf('\n  );',start);
  if(end<0) fail('viewer direct-light call has no closing delimiter');
  const endExclusive=end+'\n  );'.length;
  const replacement='  let direct = terraGltfPunctualPbrDirectSum(\n'+
    '    &punctualLights, input.worldPosition, normal, viewDirection,\n'+
    '    baseColorLinear, metallic, roughness,\n'+
    '  );';
  shader=shader.slice(0,start)+replacement+shader.slice(endExclusive);
  return shader;
}

export interface TerraGltfPunctualPbrPipelineOptions {
  readonly format:GPUTextureFormat;
  /** Compatible existing viewer group-1 material layout. */
  readonly materialLayout:GPUBindGroupLayout;
  /** Compatible existing viewer group-2 model layout. */
  readonly modelLayout:GPUBindGroupLayout;
  readonly vertexBuffers:readonly GPUVertexBufferLayout[];
  readonly alphaMode?:GltfAlphaMode;
  readonly doubleSided?:boolean;
  readonly mirrored?:boolean;
  readonly primitive?:GPUPrimitiveState;
  readonly depthStencil?:GPUDepthStencilState;
  readonly multisample?:GPUMultisampleState;
  readonly label?:string;
  /** Tests and custom renderers may supply a compatible source shader string. */
  readonly sourceShader?:string;
}
export interface TerraGltfPunctualPbrSceneBuffers {
  readonly sceneUniformBuffer:GPUBuffer;
  readonly diffuseShUniformBuffer:GPUBuffer;
  readonly lights:TerraGltfPunctualLightGpuBuffer;
}
export interface TerraGltfPunctualPbrFallback {
  readonly pipeline:GPURenderPipeline;
  readonly sceneBindGroup:GPUBindGroup;
}
export type TerraGltfPunctualPbrLightingMode='punctual-direct'|'punctual-empty'|'fallback';
export interface TerraGltfPunctualPbrSceneSelection {
  readonly pipeline:GPURenderPipeline;
  readonly sceneBindGroup:GPUBindGroup;
  readonly lightingMode:TerraGltfPunctualPbrLightingMode;
}
export interface TerraGltfPunctualPbrRendererPipeline {
  readonly pipeline:GPURenderPipeline;
  readonly pipelineLayout:GPUPipelineLayout;
  readonly sceneBindGroupLayout:GPUBindGroupLayout;
  readonly shaderCode:string;
  createSceneBindGroup(buffers:TerraGltfPunctualPbrSceneBuffers):GPUBindGroup;
  selectSceneBinding(
    buffers:TerraGltfPunctualPbrSceneBuffers|undefined,
    options?:{readonly enabled?:boolean;readonly fallback?:TerraGltfPunctualPbrFallback},
  ):TerraGltfPunctualPbrSceneSelection;
}
function validateLightBuffer(device:GPUDevice,lights:TerraGltfPunctualLightGpuBuffer):void {
  if(lights.status!=='ready') fail('punctual-light buffer status must be ready');
  if(lights.error!==undefined) fail('punctual-light buffer has a failed update and must be refreshed before binding');
  if(!Number.isSafeInteger(lights.capacity)||lights.capacity<0||lights.capacity>256||
     !Number.isSafeInteger(lights.lightCount)||lights.lightCount<0||lights.lightCount>lights.capacity) {
    fail('punctual-light count/capacity is invalid');
  }
  const expected=TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES+
    lights.capacity*TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES;
  if(lights.byteLength!==expected||lights.byteLength<LIGHT_BUFFER_MIN_BYTES) {
    fail('punctual-light buffer byteLength does not match its declared capacity');
  }
  if(lights.byteLength>device.limits.maxBufferSize||lights.byteLength>device.limits.maxStorageBufferBindingSize||
     device.limits.maxStorageBuffersPerShaderStage<1) {
    fail('punctual-light storage buffer exceeds this device\'s storage limits');
  }
}

export async function createTerraGltfPunctualPbrRendererPipeline(
  device:GPUDevice,
  options:TerraGltfPunctualPbrPipelineOptions,
):Promise<TerraGltfPunctualPbrRendererPipeline> {
  if(!device?.limits||!device.queue||device.lost===undefined) fail('a live GPUDevice is required');
  if(!Array.isArray(options.vertexBuffers)||options.vertexBuffers.length===0) fail('vertexBuffers must contain the viewer vertex layout');
  if(!options.materialLayout||!options.modelLayout) fail('compatible material and model bind-group layouts are required');
  if(options.alphaMode!==undefined&&!['OPAQUE','MASK','BLEND'].includes(options.alphaMode)) fail('unsupported alphaMode');
  if(device.limits.maxStorageBuffersPerShaderStage<1) fail('device needs one fragment storage buffer for punctual lights');
  const shaderCode=composeTerraGltfPunctualPbrViewerShader(options.sourceShader);
  const module=device.createShaderModule({label:options.label??'Terra imported punctual direct PBR shader',code:shaderCode});
  const lossState: { info?: GPUDeviceLostInfo } = {};
  const compilationLost = device.lost.then((info) => {
    lossState.info = info;
    throw new TerraGltfPunctualPbrRendererError(
      'device lost during imported punctual PBR shader compilation: ' + info.message,
    );
  });
  const compilation=await Promise.race([module.getCompilationInfo(), compilationLost]);
  const compilationLoss = lossState.info;
  if (compilationLoss) {
    fail('device lost during imported punctual PBR shader compilation: ' + compilationLoss.message);
  }
  const errors=compilation.messages.filter(message=>message.type==='error');
  if(errors.length) fail('WGSL compilation failed: '+errors.map(message=>
    'line '+message.lineNum+':'+message.linePos+' '+message.message).join('\n'));

  let sceneBindGroupLayout:GPUBindGroupLayout|undefined;
  let pipelineLayout:GPUPipelineLayout|undefined;
  let pipeline:GPURenderPipeline|undefined;
  let operationError:unknown;
  let opened=0;
  try{
    device.pushErrorScope('validation');opened++;
    device.pushErrorScope('out-of-memory');opened++;
    sceneBindGroupLayout=device.createBindGroupLayout({label:'Terra imported punctual PBR scene bindings',entries:[
      {binding:0,visibility:VERTEX_STAGE|FRAGMENT_STAGE,buffer:{type:'uniform',minBindingSize:SCENE_UNIFORMS_BYTES}},
      {binding:1,visibility:FRAGMENT_STAGE,buffer:{type:'uniform',minBindingSize:DIFFUSE_SH_UNIFORMS_BYTES}},
      {binding:2,visibility:FRAGMENT_STAGE,buffer:{type:'read-only-storage',minBindingSize:LIGHT_BUFFER_MIN_BYTES}},
    ]});
    pipelineLayout=device.createPipelineLayout({label:'Terra imported punctual PBR pipeline layout',
      bindGroupLayouts:[sceneBindGroupLayout,options.materialLayout,options.modelLayout]});
    const alphaMode=options.alphaMode??'OPAQUE';
    const primitive:GPUPrimitiveState={
      topology:'triangle-list',
      frontFace:options.mirrored?'cw':'ccw',
      cullMode:options.doubleSided?'none':'back',
      ...options.primitive,
    };
    pipeline=device.createRenderPipeline({
      label:options.label??'Terra imported punctual direct PBR pipeline',
      layout:pipelineLayout,
      vertex:{module,entryPoint:'vertexMain',buffers:[...options.vertexBuffers]},
      fragment:{module,entryPoint:'fragmentMain',targets:[{
        format:options.format,
        ...(alphaMode==='BLEND'?{blend:BLEND_STATE}:{}),
      }]},
      primitive,
      ...(options.depthStencil?{depthStencil:options.depthStencil}:{}),
      ...(options.multisample?{multisample:options.multisample}:{}),
    });
  }catch(error){operationError=error;}
  const pops:Promise<GPUError|null>[]=[];
  while(opened>0){
    opened--;
    try{pops.push(device.popErrorScope());}catch(error){pops.push(Promise.reject(error));}
  }
  const scopeErrors:unknown[]=[];
  const settledScopes = await Promise.allSettled(pops);
  const setupLoss = lossState.info;
  if (setupLoss) {
    fail('device lost while resolving imported punctual PBR setup scopes: ' + setupLoss.message);
  }
  for(const settled of settledScopes){
    if(settled.status==='rejected')scopeErrors.push(settled.reason);
    else if(settled.value)scopeErrors.push(settled.value);
  }
  if(operationError||scopeErrors.length||!sceneBindGroupLayout||!pipelineLayout||!pipeline){
    const messages=[
      ...(operationError?[gpuErrorMessage(operationError)]:[]),
      ...scopeErrors.map(gpuErrorMessage),
    ];
    fail('unable to build imported punctual PBR pipeline'+(messages.length?': '+messages.join('; '):''));
  }
  const bindGroupLayout=sceneBindGroupLayout;
  const renderPipeline=pipeline;
  const layout=pipelineLayout;
  function createSceneBindGroup(buffers:TerraGltfPunctualPbrSceneBuffers):GPUBindGroup{
    if(!buffers.sceneUniformBuffer||buffers.sceneUniformBuffer.size<SCENE_UNIFORMS_BYTES) fail('scene uniform buffer must contain at least 112 bytes');
    if(!buffers.diffuseShUniformBuffer||buffers.diffuseShUniformBuffer.size<DIFFUSE_SH_UNIFORMS_BYTES) fail('diffuse SH uniform buffer must contain at least 160 bytes');
    validateLightBuffer(device,buffers.lights);
    try{
      return device.createBindGroup({label:'Terra imported punctual PBR scene group',layout:bindGroupLayout,entries:[
        {binding:0,resource:{buffer:buffers.sceneUniformBuffer,size:SCENE_UNIFORMS_BYTES}},
        {binding:1,resource:{buffer:buffers.diffuseShUniformBuffer,size:DIFFUSE_SH_UNIFORMS_BYTES}},
        {binding:2,resource:{buffer:buffers.lights.buffer,size:buffers.lights.byteLength}},
      ]});
    }catch(error){fail('unable to create imported punctual PBR scene group: '+String(error));}
  }
  function selectSceneBinding(
    buffers:TerraGltfPunctualPbrSceneBuffers|undefined,
    selection:{readonly enabled?:boolean;readonly fallback?:TerraGltfPunctualPbrFallback}={},
  ):TerraGltfPunctualPbrSceneSelection{
    const enabled=selection.enabled!==false;
    if(!buffers||!enabled||buffers.lights.status!=='ready'||buffers.lights.error!==undefined||buffers.lights.lightCount===0){
      if(selection.fallback) return {...selection.fallback,lightingMode:'fallback'};
      if(buffers&&enabled&&buffers.lights.status==='ready'&&buffers.lights.lightCount===0&&
         buffers.lights.byteLength>=LIGHT_BUFFER_MIN_BYTES){
        return {pipeline:renderPipeline,sceneBindGroup:createSceneBindGroup(buffers),lightingMode:'punctual-empty'};
      }
      fail('punctual direct path is unavailable; provide the existing viewer fallback pipeline and scene group');
    }
    return {pipeline:renderPipeline,sceneBindGroup:createSceneBindGroup(buffers),lightingMode:'punctual-direct'};
  }
  return Object.freeze({pipeline:renderPipeline,pipelineLayout:layout,sceneBindGroupLayout:bindGroupLayout,
    shaderCode,createSceneBindGroup,selectSceneBinding});
}
