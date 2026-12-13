/**
 * Viewer-facing renderer resources for one selected punctual point/spot shadow.
 * Builds two direct-PBR variants from the shared production shadow shader composers.
 * The caller owns frame ordering and all borrowed scene/material/model buffers.
 */
import type { TerraGltfPunctualLightGpuBuffer } from './gltf-punctual-light-gpu.ts';
import type { TerraGltfPunctualPbrPipelineOptions } from './gltf-punctual-pbr-renderer.ts';
import {
  composeTerraGltfPunctualPbrSelectedShadowShader,
  type TerraPunctualShadowShaderVariant,
} from './gltf-punctual-shadow-selector.ts';
import type { TerraPunctualShadowSceneFrame } from './gltf-punctual-shadow-scene-adapter.ts';
import {
  prepareTerraPunctualPointShadowUniform,
  type TerraPointShadowFrame,
} from './gltf-punctual-point-shadow.ts';
import {
  prepareTerraPunctualSpotShadowUniform,
  type TerraSpotShadowFrame,
} from './gltf-punctual-spot-shadow.ts';

export interface TerraPunctualShadowViewerPipeline {
  readonly kind: 'point'|'spot';
  readonly pipeline: GPURenderPipeline;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly sceneLayout: GPUBindGroupLayout;
  readonly receiverLayout: GPUBindGroupLayout;
  readonly uniformBuffer: GPUBuffer;
  createSceneGroup(scene: GPUBuffer, diffuseSh: GPUBuffer, lights: TerraGltfPunctualLightGpuBuffer): GPUBindGroup;
  createReceiverGroup(frame: TerraPunctualShadowSceneFrame): GPUBindGroup;
  writeFrame(frame: TerraPunctualShadowSceneFrame, radius?: number, receiverBias?: number): void;
}
export interface TerraPunctualShadowViewerPipelines {
  readonly point?: TerraPunctualShadowViewerPipeline;
  readonly spot?: TerraPunctualShadowViewerPipeline;
  readonly errors: Readonly<Partial<Record<'point'|'spot', string>>>;
  dispose(): void;
}
function message(error: unknown): string {
  if (error && typeof error === 'object' && 'message' in error) return String((error as {message: unknown}).message);
  return String(error);
}
function entriesBase(): GPUBindGroupLayoutEntry[] {
  return [
    {binding:0,visibility:3,buffer:{type:'uniform',minBindingSize:112}},
    {binding:1,visibility:2,buffer:{type:'uniform',minBindingSize:160}},
    {binding:2,visibility:2,buffer:{type:'read-only-storage',minBindingSize:96}},
  ];
}
async function buildOne(
  device: GPUDevice,
  options: TerraGltfPunctualPbrPipelineOptions,
  kind: 'point'|'spot',
): Promise<TerraPunctualShadowViewerPipeline> {
  let deviceLost = false;
  void device.lost.then(() => { deviceLost = true; }, () => { deviceLost = true; });
  const variant: TerraPunctualShadowShaderVariant = composeTerraGltfPunctualPbrSelectedShadowShader(kind, options.sourceShader);
  const module = device.createShaderModule({label:'Terra punctual '+kind+' shadow direct PBR',code:variant.shader});
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter((item)=>item.type==='error');
  if (deviceLost) throw new Error(kind+' shadow pipeline setup aborted because the GPU device was lost');
  if (errors.length) throw new Error(kind+' shadow WGSL: '+errors.map(e=>`line ${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
  let sceneLayout:GPUBindGroupLayout|undefined;
  let receiverLayout:GPUBindGroupLayout|undefined;
  let pipelineLayout:GPUPipelineLayout|undefined;
  let pipeline:GPURenderPipeline|undefined;
  let uniformBuffer:GPUBuffer|undefined;
  let operationError:unknown;
  let opened=0;
  try {
    device.pushErrorScope('validation');opened++;
    device.pushErrorScope('out-of-memory');opened++;
    sceneLayout=device.createBindGroupLayout({
      label:'Terra punctual '+kind+' shadow scene layout',
      entries:[...entriesBase(),...variant.sceneGroup],
    });
    receiverLayout=device.createBindGroupLayout({
      label:'Terra punctual '+kind+' shadow receiver layout',
      entries:[...variant.receiverGroup],
    });
    pipelineLayout=device.createPipelineLayout({
      label:'Terra punctual '+kind+' shadow pipeline layout',
      bindGroupLayouts:[sceneLayout,options.materialLayout,options.modelLayout,receiverLayout],
    });
    const alphaMode=options.alphaMode??'OPAQUE';
    pipeline=device.createRenderPipeline({
      label:'Terra punctual '+kind+' selected-source shadow PBR',
      layout:pipelineLayout,
      vertex:{module,entryPoint:'vertexMain',buffers:[...options.vertexBuffers]},
      fragment:{module,entryPoint:'fragmentMain',targets:[{format:options.format,...(alphaMode==='BLEND'?{blend:{
        color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha',operation:'add'},
        alpha:{srcFactor:'one',dstFactor:'one-minus-src-alpha',operation:'add'},
      }}:{})}]},
      primitive:{
        topology:'triangle-list',
        frontFace:options.mirrored?'cw':'ccw',
        cullMode:options.doubleSided?'none':'back',
        ...options.primitive,
      },
      ...(options.depthStencil?{depthStencil:options.depthStencil}:{}),
      ...(options.multisample?{multisample:options.multisample}:{}),
    });
    uniformBuffer=device.createBuffer({
      label:'Terra punctual '+kind+' shadow frame uniforms',
      size:variant.uniformBytes,
      usage:0x40|0x08,
    });
  } catch(error) { operationError=error; }
  const pops:Promise<GPUError|null>[]=[];
  while(opened>0) {
    opened--;
    try { pops.push(device.popErrorScope()); } catch(error) { pops.push(Promise.reject(error)); }
  }
  const settled=await Promise.allSettled(pops);
  const scopeErrors=settled.flatMap((item)=>item.status==='rejected'?[item.reason]:item.value?[item.value]:[]);
  if(deviceLost||operationError||scopeErrors.length||!sceneLayout||!receiverLayout||!pipelineLayout||!pipeline||!uniformBuffer) {
    try{uniformBuffer?.destroy();}catch{}
    throw new Error(kind+' shadow pipeline setup failed: '+[deviceLost?'GPU device lost':undefined,operationError,...scopeErrors].filter(Boolean).map(message).join('; '));
  }
  const receiverBinding=variant.receiverGroup[0]!.binding;
  return Object.freeze({
    kind,pipeline,pipelineLayout,sceneLayout,receiverLayout,uniformBuffer,
    createSceneGroup(scene:GPUBuffer,diffuseSh:GPUBuffer,lights:TerraGltfPunctualLightGpuBuffer) {
      if(lights.status!=='ready'||lights.error!==undefined||lights.lightCount<1||lights.byteLength<96) {
        throw new Error('current punctual light buffer is not bindable');
      }
      return device.createBindGroup({label:'Terra punctual '+kind+' shadow scene group',layout:sceneLayout,entries:[
        {binding:0,resource:{buffer:scene,size:112}},
        {binding:1,resource:{buffer:diffuseSh,size:160}},
        {binding:2,resource:{buffer:lights.buffer,size:lights.byteLength}},
        {binding:receiverBinding===0?5:6,resource:{buffer:uniformBuffer,size:variant.uniformBytes}},
      ]});
    },
    createReceiverGroup(frame:TerraPunctualShadowSceneFrame) {
      if(frame.mode!=='shadow-ready'||!frame.map||frame.map.kind!==kind) throw new Error('current '+kind+' shadow map is unavailable');
      let textureView:GPUTextureView;
      if(kind==='point') {
        if(frame.map.kind!=='point') throw new Error('current point shadow map is unavailable');
        textureView=frame.map.target.arrayView;
      } else {
        if(frame.map.kind!=='spot') throw new Error('current spot shadow map is unavailable');
        textureView=frame.map.target.view;
      }
      return device.createBindGroup({label:'Terra punctual '+kind+' shadow receiver group',layout:receiverLayout,entries:[
        {binding:receiverBinding,resource:textureView},
      ]});
    },
    writeFrame(frame:TerraPunctualShadowSceneFrame,radius=1,receiverBias=0.001) {
      if(frame.mode!=='shadow-ready'||!frame.map||frame.map.kind!==kind) throw new Error('cannot pack a non-ready '+kind+' shadow frame');
      let bytes:Uint8Array<ArrayBuffer>;
      if(kind==='point') {
        if(frame.map.kind!=='point'||!frame.pointFrame) throw new Error('current point shadow frame is missing');
        bytes=prepareTerraPunctualPointShadowUniform(frame.pointFrame,frame.map.target.faceSize,frame.map.target.faceSize,{radius,receiverBias});
      } else {
        if(frame.map.kind!=='spot'||!frame.spotFrame) throw new Error('current spot shadow frame is missing');
        bytes=prepareTerraPunctualSpotShadowUniform(frame.spotFrame,frame.map.target.width,frame.map.target.height,{radius,receiverBias});
      }
      device.queue.writeBuffer(uniformBuffer,0,bytes);
    },
  });
}
export async function createTerraPunctualShadowViewerPipelines(
  device: GPUDevice,
  options: TerraGltfPunctualPbrPipelineOptions,
): Promise<TerraPunctualShadowViewerPipelines> {
  const pointAttempt=buildOne(device,options,'point');
  const spotAttempt=buildOne(device,options,'spot');
  const settled=await Promise.allSettled([pointAttempt,spotAttempt]);
  const point=settled[0]!.status==='fulfilled'?settled[0]!.value:undefined;
  const spot=settled[1]!.status==='fulfilled'?settled[1]!.value:undefined;
  const errors:Partial<Record<'point'|'spot',string>>={};
  if(settled[0]!.status==='rejected')errors.point=message(settled[0]!.reason);
  if(settled[1]!.status==='rejected')errors.spot=message(settled[1]!.reason);
  let disposed=false;
  return Object.freeze({
    point,spot,errors:Object.freeze(errors),
    dispose() {
      if(disposed)return;disposed=true;
      try{point?.uniformBuffer.destroy();}catch{}
      try{spot?.uniformBuffer.destroy();}catch{}
    },
  });
}
