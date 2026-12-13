import { WORLD_GI_BOUNCE_WGSL } from '../../gi/world/world-gi-bounce.ts';
import { WORLD_GI_SCREEN_FIRST_WGSL } from '../../gi/world/world-gi-screen-first.ts';
import { snapshotScreenDiffuseFrame, type ScreenDiffuseFrame } from '../../gi/screen/screen-diffuse-frame.ts';
import type { ScreenDiffuseAttachments } from '../../gi/screen/screen-diffuse-attachments.ts';
import { createStaticWorldGiTemporal } from './static-renderer-world-gi-temporal.ts';
import { WORLD_GI_TEXTURED_BOUNCE_TRACE_WGSL, WORLD_GI_TEXTURED_BOUNCE_SHADE_WGSL } from '../../gi/world/world-gi-textured-bounce.ts';
import { WORLD_GI_MULTI_MATERIAL_SHADE_WGSL, validateWorldGiMaterialBatches } from '../../gi/world/world-gi-multi-material-bounce.ts';
import type { WorldGiSurfaceTextureBinding } from '../../gi/world/world-gi-surface-material-bindings.ts';
import { createWorldGiSurfaceBindings } from '../../gi/world/world-gi-surface-material-bindings.ts';
import type { WorldGiGpuBvh } from '../../gi/world/geometry/world-gi-bvh-gpu-owner.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';

export type TerraWorldGiGpuDiagnostics = Readonly<{
  coverage: 'unknown' | 'complete' | 'incomplete';
  frameId: number | null;
  invalidSamples: number | null;
  droppedSamples: number;
  lastObservedFrameId: number | null;
  lastObservedInvalidSamples: number | null;
  /** Latest sampled frame only; null while pending, dropped or stale. */
  branchCounts?: Readonly<{screen:number;world:number}> | null;
  /** Opt-in sampled diagnostic, null while pending/dropped; not a GPU timing. */
  reasonReport?: import('../../gi/world/world-gi-reason-summary.ts').WorldGiReasonReport | null;
  reason: string | null;
}>;

/** Bounded experimental owner. Scene/BVH/textures remain borrowed until dispose.
 * Output with an invalid ray is zero, and coverage is unknown until readback. */
export async function createStaticWorldGiGpu(device: GPUDevice, o: {
  bvh: WorldGiGpuBvh; material: GltfMaterialDescriptor; whiteView: GPUTextureView; whiteSampler: GPUSampler;
  records: Float32Array; rasterLayout: GPUBindGroupLayout; directBytes: number;
  textured?: { uv: Float32Array; geometry: Uint32Array; texture: WorldGiSurfaceTextureBinding; materials?: readonly { id: number; material: GltfMaterialDescriptor; texture: WorldGiSurfaceTextureBinding }[] };
  temporal?: { readonly maxFrames: number };
  /** Internal factor-only experimental screen-first pipeline; not a public renderer option. */
  screenFirst?: true;
  /** Use short synchronous GPU error scopes for cancellable factor-only preparation. */
  scopedSetup?: true;
  isCurrent: () => boolean; waitForRetirement: () => Promise<void>;
  raceDeviceLoss: <T>(p: Promise<T>) => Promise<T>;
}) {
  const stride = o.textured ? 28 : 20;
  const count = o.records.length / stride;
  if (!(o.records instanceof Float32Array) || !Number.isSafeInteger(count) || count < 1 || count > 128 ||
      !Array.from(o.records).every(Number.isFinite) || !o.isCurrent() ||
      device.limits.maxBindGroups < 3 || device.limits.maxStorageBuffersPerShaderStage < 8)
    throw Error('Invalid or unsupported world GI GPU setup');
  if (o.scopedSetup && (o.textured || o.temporal)) throw Error('Scoped preparation requires factor-only non-temporal world GI');
  if (o.screenFirst && (o.textured || o.temporal || device.limits.maxBindGroups < 4)) throw Error('Screen-first currently requires factor-only non-temporal world GI and four bind groups');
  if (o.textured?.materials) validateWorldGiMaterialBatches(o.textured.geometry, o.records, o.textured.materials.map(item => item.id));
  const buffers: GPUBuffer[] = [];
  const extraBindings: Array<Extract<ReturnType<typeof createWorldGiSurfaceBindings>, { state: 'ready' }>> = [];
  let binding: ReturnType<typeof createWorldGiSurfaceBindings> | undefined;
  let submitted = false, disposed = false, closing = false, busy = false, hybridPending = false, pending: Promise<void> | undefined;
  let temporal: Awaited<ReturnType<typeof createStaticWorldGiTemporal>> | undefined;
  let temporalFrame = 0, priorLight: readonly number[] | undefined;
  let frameId = 0, dropped = 0;
  let lastObservedFrameId: number | null = null, lastObservedInvalidSamples: number | null = null;
  let branchCounts:Readonly<{screen:number;world:number}>|null=null;
  let diagnostics: TerraWorldGiGpuDiagnostics = { coverage: 'unknown', frameId: null, invalidSamples: null, droppedSamples: 0, lastObservedFrameId, lastObservedInvalidSamples, reason: 'No frame sampled' };
  let fault: string | null = null;
  const onGpuError = (event: Event) => { branchCounts=null; fault = 'Uncaptured WebGPU error during world GI'; diagnostics = { coverage: 'incomplete', frameId, invalidSamples: null, droppedSamples: dropped, lastObservedFrameId, lastObservedInvalidSamples, reason: fault }; };
  device.addEventListener('uncapturederror', onGpuError);
  let disposeTask: Promise<void> | undefined;
  const destroy = () => { closing = true; return disposeTask ??= (async () => {
    if (disposed) return;
    if (submitted) await o.waitForRetirement();
    if (pending) await pending.catch(() => undefined);
    await temporal?.dispose();
    if (binding?.state === 'ready') try { binding.destroy(); } catch { /* lost */ }
    for (const extra of extraBindings) try { extra.destroy(); } catch { /* lost */ }
    for (const b of buffers) try { b.destroy(); } catch { /* lost */ }
    device.removeEventListener('uncapturederror', onGpuError);
    disposed = true;
  })(); };
  try {
    // The hybrid path never leaves device-global scopes open across an await.
    // Other existing paths keep their current behavior and require their own coordination.
    let screenScopes=0;
    const openScreenScopes=()=>{
      try{device.pushErrorScope('validation');screenScopes++;device.pushErrorScope('out-of-memory');screenScopes++;}
      catch(error){while(screenScopes){screenScopes--;try{void device.popErrorScope().catch(()=>undefined);}catch{}}throw error;}
    };
    const drainScreenScopes=async()=>{
      const popped:Promise<GPUError|null>[]=[];
      while(screenScopes){screenScopes--;try{popped.push(device.popErrorScope());}catch(error){popped.push(Promise.reject(error));}}
      const results=await o.raceDeviceLoss(Promise.allSettled(popped));
      for(const result of results)if(result.status==='rejected')throw result.reason;else if(result.value)throw result.value;
    };
    const shortScopes=!!(o.screenFirst||o.scopedSetup);
    if(shortScopes)openScreenScopes();else{device.pushErrorScope('validation');device.pushErrorScope('out-of-memory');}
    let failure: unknown, setup: {
      pipeline: GPUComputePipeline; groups: GPUBindGroup[]; work: GPUBuffer; params: GPUBuffer;
      output: GPUBuffer; staging: GPUBuffer; direct: GPUBuffer; rasterGroup: GPUBindGroup;
      hybrid?: { layout: GPUBindGroupLayout; params: GPUBuffer };
      shade?: { pipeline: GPUComputePipeline; receiverPipeline?: GPUComputePipeline; batches: readonly { id: number; group: GPUBindGroup; params: GPUBuffer; materialGroup: GPUBindGroup }[]; geometryCount: number };
    } | undefined;
    try {
      const bvhLayout = device.createBindGroupLayout({ entries: Array.from({length:7}, (_, binding) =>
        ({ binding, visibility:GPUShaderStage.COMPUTE, buffer:{type:'read-only-storage' as const} })) });
      const materialBatches = o.textured?.materials;
      const firstMaterial = materialBatches?.[0]?.material ?? o.material;
      const firstTexture = materialBatches?.[0]?.texture ?? o.textured?.texture;
      const baseIndex = firstMaterial.textures.baseColor?.index;
      if (o.textured && (baseIndex === undefined || o.textured.geometry.length === 0 || o.textured.geometry.length % 8 !== 0 ||
          o.textured.uv.length === 0 || o.textured.uv.length % 2 !== 0)) throw Error('Invalid world GI textured metadata');
      binding = createWorldGiSurfaceBindings(device, firstMaterial, { uv0:!!o.textured,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
        textures:o.textured ? new Map([[baseIndex!,firstTexture!]]) : new Map(),whiteFallback:{view:o.whiteView,sampler:o.whiteSampler} });
      if (binding.state !== 'ready') throw Error(binding.reason);
      const workLayout = device.createBindGroupLayout({entries:[
        {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
        {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:64}},
      ]});
      const hybridLayout=o.screenFirst?device.createBindGroupLayout({entries:[
        {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
        {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
        {binding:2,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
        {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:208}},
      ]}):undefined;
      const shader=device.createShaderModule({code:o.screenFirst?WORLD_GI_SCREEN_FIRST_WGSL:o.textured ? WORLD_GI_TEXTURED_BOUNCE_TRACE_WGSL : WORLD_GI_BOUNCE_WGSL,label:'Terra world GI GPU-only bounce'});
      if(shortScopes)await drainScreenScopes();
      const info=await o.raceDeviceLoss(shader.getCompilationInfo());
      const errors=info.messages.filter(x=>x.type==='error');if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
      if(shortScopes)openScreenScopes();
      const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:o.textured ? [bvhLayout,workLayout] : [bvhLayout,binding.layout,workLayout,...(hybridLayout?[hybridLayout]:[])]});
      if(shortScopes)await drainScreenScopes();
      const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:pipelineLayout,
        compute:{module:shader,entryPoint:o.textured ? 'terraTexturedBounceTrace' : 'terraWorldBounce'}}));
      if(!o.isCurrent())throw Error('World GI scene changed');
      if(shortScopes)openScreenScopes();
      const make=(size:number,usage:GPUBufferUsageFlags,label:string)=>{const b=device.createBuffer({size,usage,label});buffers.push(b);return b;};
      const hybrid=hybridLayout?{layout:hybridLayout,params:make(208,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra screen-first parameters')}:undefined;
      const work=make(o.records.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,'Terra world GI GPU records');
      const params=make(64,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra world GI GPU params');
      const output=make(count*16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,'Terra world GI GPU output');
      const staging=make(count*16,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST,'Terra world GI GPU diagnostics');
      const direct=make(o.directBytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra world GI GPU direct light');
      const recordCopy=new Float32Array(o.records.length);recordCopy.set(o.records);
      submitted=true;device.queue.writeBuffer(work,0,recordCopy);
      const bvhs=[o.bvh.nodes,o.bvh.triangleOrder,o.bvh.instanceOrder,o.bvh.geometries,o.bvh.positions,o.bvh.indices,o.bvh.instances];
      const bvhGroup=device.createBindGroup({layout:bvhLayout,entries:bvhs.map((buffer,binding)=>({binding,resource:{buffer}}))});
      const workGroup=device.createBindGroup({layout:workLayout,entries:[{binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:params}}]});
      const groups=o.textured ? [bvhGroup,workGroup] : [bvhGroup,binding.group,workGroup];
      let shade: NonNullable<typeof setup>['shade'];
      if (o.textured) {
        const uv=make(o.textured.uv.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra world GI UV0');
        const geometry=make(o.textured.geometry.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra world GI UV geometry');
        const uvCopy=new Float32Array(o.textured.uv.length);uvCopy.set(o.textured.uv);
        const geometryCopy=new Uint32Array(o.textured.geometry.length);geometryCopy.set(o.textured.geometry);
        device.queue.writeBuffer(uv,0,uvCopy);device.queue.writeBuffer(geometry,0,geometryCopy);
        const shadeLayout=device.createBindGroupLayout({entries:[
          {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
          {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
          {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
          {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
          {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:32}},
        ]});
        const shadeShader=device.createShaderModule({code:materialBatches ? WORLD_GI_MULTI_MATERIAL_SHADE_WGSL : WORLD_GI_TEXTURED_BOUNCE_SHADE_WGSL,label:'Terra world GI textured shade'});
        const shadeInfo=await o.raceDeviceLoss(shadeShader.getCompilationInfo());
        const shadeErrors=shadeInfo.messages.filter(x=>x.type==='error');if(shadeErrors.length)throw Error(shadeErrors.map(x=>x.message).join('; '));
        const shadePipelineLayout=device.createPipelineLayout({bindGroupLayouts:[binding.layout,shadeLayout]});
        const shadePipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:shadePipelineLayout,
          compute:{module:shadeShader,entryPoint:materialBatches ? 'terraWorldDonorMaterial' : 'terraTexturedBounceShade'}}));
        const receiverPipeline=materialBatches ? await o.raceDeviceLoss(device.createComputePipelineAsync({layout:shadePipelineLayout,
          compute:{module:shadeShader,entryPoint:'terraWorldReceiverMaterial'}})) : undefined;
        const descriptions = materialBatches ?? [{ id: 0, material: firstMaterial, texture: firstTexture! }];
        const batches = descriptions.map((description, index) => {
          let materialGroup = binding!.state === 'ready' ? binding!.group : undefined;
          if (index > 0) {
            const textureIndex = description.material.textures.baseColor?.index;
            if (textureIndex === undefined) throw Error('Missing material base texture');
            const extra = createWorldGiSurfaceBindings(device, description.material, { uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
              textures:new Map([[textureIndex,description.texture]]),whiteFallback:{view:o.whiteView,sampler:o.whiteSampler},layout:binding!.state === 'ready' ? binding!.layout : undefined });
            if (extra.state !== 'ready') throw Error(extra.reason);
            extraBindings.push(extra); materialGroup = extra.group;
          }
          if (!materialGroup) throw Error('Missing world GI material binding');
          const params=make(32,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra world GI shade parameters');
          const group=device.createBindGroup({layout:shadeLayout,entries:[
            {binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:uv}},{binding:2,resource:{buffer:geometry}},
            {binding:3,resource:{buffer:o.bvh.indices}},{binding:4,resource:{buffer:params}},
          ]});
          return { id: description.id, group, params, materialGroup };
        });
        shade={pipeline:shadePipeline,...(receiverPipeline?{receiverPipeline}:{}),batches,geometryCount:o.textured.geometry.length/8};
      }
      const rasterGroup=device.createBindGroup({layout:o.rasterLayout,entries:[{binding:0,resource:{buffer:output}},{binding:1,resource:{buffer:direct}}]});
      setup={pipeline,groups,work,params,output,staging,direct,rasterGroup,...(hybrid?{hybrid}:{}),...(shade?{shade}:{})};
    } catch(error){failure=error;}
    if(shortScopes){try{await drainScreenScopes();}catch(error){failure??=error;}}
    else {
      const scopes=await o.raceDeviceLoss(Promise.allSettled([device.popErrorScope(),device.popErrorScope()]));
      for(const item of scopes){if(item.status==='rejected')failure??=item.reason;else if(item.value)failure??=item.value;}
    }
    if(failure||!setup)throw failure??Error('World GI GPU setup failed');
    if(!o.isCurrent())throw Error('World GI scene changed');
    const s=setup;
    if(o.temporal) temporal=await createStaticWorldGiTemporal(device,{records:s.work,output:s.output,count,stride:(stride / 4) as 5|7,maxFrames:o.temporal.maxFrames,isCurrent:o.isCurrent,raceDeviceLoss:o.raceDeviceLoss,waitForRetirement:o.waitForRetirement});
    if(!o.isCurrent())throw Error('World GI scene changed');
    return {
      get diagnostics():TerraWorldGiGpuDiagnostics { return Object.freeze({...diagnostics,...(o.screenFirst?{branchCounts}: {})}); },
      get rasterGroup(){return s.rasterGroup;},
      /** Borrowed buffers; consumers must retire before this owner. */
      get radianceBuffer(){return s.output;},
      get directLightBuffer(){return s.direct;},
      /** Encode into the same encoder later used for raster; call submitted only after queue.submit succeeds. */
      encode(encoder:GPUCommandEncoder,direction:readonly number[],irradiance:readonly number[],packet:Float32Array,
        screen?:{attachments:ScreenDiffuseAttachments;revision:object;frame:ScreenDiffuseFrame;stepLength:number;thickness:number;maxSteps:number}) {
        if(disposed||closing||fault||hybridPending||!o.isCurrent())throw Error(fault??'World GI GPU owner unavailable');
        if(!!s.hybrid!==!!screen)throw Error('Screen-first inputs unavailable');
        let hybridGroup:GPUBindGroup|undefined;
        if(s.hybrid&&screen){
          const frame=snapshotScreenDiffuseFrame(screen.frame);
          if(screen.attachments.revision!==screen.revision||frame.width!==screen.attachments.width||frame.height!==screen.attachments.height||
             !Number.isFinite(screen.stepLength)||screen.stepLength<=0||screen.stepLength>=1e20||
             !Number.isFinite(screen.thickness)||screen.thickness<=0||screen.thickness>=1e20||
             !Number.isSafeInteger(screen.maxSteps)||screen.maxSteps<1||screen.maxSteps>64)throw Error('Invalid screen-first frame');
          const data=new ArrayBuffer(208),f=new Float32Array(data),u=new Uint32Array(data);
          f.set(frame.view,0);f.set(frame.projection,16);f.set(frame.inverseProjection,32);f[48]=screen.stepLength;f[49]=screen.thickness;u[50]=screen.maxSteps;
          hybridGroup=device.createBindGroup({layout:s.hybrid.layout,entries:[
            {binding:0,resource:screen.attachments.depth},{binding:1,resource:screen.attachments.normal},
            {binding:2,resource:screen.attachments.visible},{binding:3,resource:{buffer:s.hybrid.params}},
          ]});
          submitted=true;device.queue.writeBuffer(s.hybrid.params,0,data);
        }
        const values=[...direction,...irradiance],len=Math.hypot(...direction);
        if(direction.length!==3||irradiance.length!==3||values.some(v=>!Number.isFinite(v)||!Number.isFinite(Math.fround(v)))||
          !(len>1e-8)||irradiance.some(v=>v<0)||packet.byteLength>o.directBytes)throw Error('Invalid world GI GPU frame');
        const p=new ArrayBuffer(64);new Uint32Array(p,0,4).set([o.bvh.tlasRoot,count,0,0]);const f=new Float32Array(p);
        f.set(direction.map(v=>v/len),4);f.set(irradiance,8);f.set([0.001,10000],12);
        const light=new Float32Array(packet.length);light.set(packet);
        submitted=true;device.queue.writeBuffer(s.params,0,p);device.queue.writeBuffer(s.direct,0,light);
        const signature=[...direction.map(v=>Math.fround(v/len)),...irradiance.map(Math.fround)];
        const reset=!priorLight||signature.some((value,index)=>!Object.is(value,priorLight![index]));
        const temporalIndex=reset?0:Math.min(temporalFrame,65535);
        temporal?.before(encoder,temporalIndex,reset);
        const pass=encoder.beginComputePass();pass.setPipeline(s.pipeline);s.groups.forEach((group,index)=>pass.setBindGroup(index,group));
        if(hybridGroup)pass.setBindGroup(3,hybridGroup);
        pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();
        if(s.shade){
          for (const batch of s.shade.batches) {
            const q=new ArrayBuffer(32);new Uint32Array(q,0,4).set([count,s.shade.geometryCount,batch.id,0]);
            new Float32Array(q).set(irradiance,4);device.queue.writeBuffer(batch.params,0,q);
          }
          const shade=(pipeline:GPUComputePipeline,batch:typeof s.shade.batches[number])=>{
            const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,batch.materialGroup);pass.setBindGroup(1,batch.group);
            pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();
          };
          for(const batch of s.shade.batches)shade(s.shade.pipeline,batch);
          if(s.shade.receiverPipeline)for(const batch of s.shade.batches)shade(s.shade.receiverPipeline,batch);
        }
        const sample=!busy;const id=++frameId;
        if(sample)busy=true;else dropped++;
        try {
          if(temporal) {
            temporal.after(encoder);
            if(sample)encoder.copyBufferToBuffer(s.output,0,s.staging,0,count*16);
          } else {
            for(let i=0;i<count;i++){encoder.copyBufferToBuffer(s.work,i*stride*4+64,s.output,i*16,16);
              if(sample)encoder.copyBufferToBuffer(s.work,i*stride*4+64,s.staging,i*16,16);}
          }
        } catch (error) {
          if(sample)busy=false;
          diagnostics={coverage:'incomplete',frameId:id,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:'GPU command encoding failed'};
          throw error;
        }
        branchCounts=null;
        diagnostics={coverage:'unknown',frameId:id,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:sample?'GPU status pending':'Diagnostic sample dropped'};
        let completed=false;
        if(s.hybrid)hybridPending=true;
        return {
          submitted(){
            if(completed)return;completed=true;hybridPending=false;
            if(temporal){priorLight=signature;temporalFrame=Math.min(temporalIndex+1,65535);}
            if(!sample)return;
            const task=(async()=>{
              try{
                await o.raceDeviceLoss(s.staging.mapAsync(GPUMapMode.READ));
                let invalid=0,screenCount=0,worldCount=0;
                try {const values=new Float32Array(s.staging.getMappedRange());
                  for(let i=0;i<count;i++){const state=values[i*4+3];if(state===0||state===1)worldCount++;else if(o.screenFirst&&state===3)screenCount++;else invalid++;}
                } finally {s.staging.unmap();}
                if(o.isCurrent()&&!disposed&&!fault) {
                  lastObservedFrameId=id;lastObservedInvalidSamples=invalid;
                  if(o.screenFirst&&frameId===id)branchCounts=Object.freeze({screen:screenCount,world:worldCount});
                  diagnostics={coverage:frameId===id?(invalid?'incomplete':'complete'):'unknown',frameId,
                    invalidSamples:frameId===id?invalid:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,
                    reason:frameId===id?(invalid?'Ambiguous or invalid world ray':null):'Latest frame has no diagnostic sample'};
                }
              }catch(error){if(o.isCurrent()&&!disposed&&frameId===id){branchCounts=null;diagnostics={coverage:'incomplete',frameId,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:error instanceof Error?error.message:String(error)};}}
              finally{busy=false;}
            })();
            pending=task;void task.then(()=>{if(pending===task)pending=undefined;},()=>{if(pending===task)pending=undefined;});
          },
          cancel(){if(completed)return;completed=true;hybridPending=false;if(sample)busy=false;},
        };
      },
      dispose:destroy,
    };
  } catch(error){await destroy();throw error;}
}
