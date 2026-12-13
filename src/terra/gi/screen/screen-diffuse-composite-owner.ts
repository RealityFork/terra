import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

export const SCREEN_DIFFUSE_COMPOSITE_WGSL=/* wgsl */ `
@group(0) @binding(0) var gi:texture_2d<f32>;
struct Out {@builtin(position) position:vec4f}
@vertex fn vs(@builtin(vertex_index) i:u32)->Out{
 var points=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
 var out:Out;out.position=vec4f(points[i],0,1);return out;
}
@fragment fn fs(@builtin(position) position:vec4f)->@location(0) vec4f{
 let size=textureDimensions(gi);let pixel=vec2u(position.xy);
 if(any(pixel>=size)){return vec4f(0);}
 let value=textureLoad(gi,vec2i(pixel),0);
 if(!(value.w>0.0&&value.w<=1.0)||any(!(abs(value.rgb)<vec3f(1e20)))||any(value.rgb<vec3f(0))){return vec4f(0);}
 return vec4f(value.rgb,0);
}`;

/** Coverage normalization is biased when sample availability depends on direction. */
export function screenDiffuseCompositeShader(normalizeCoverage:boolean){
 return normalizeCoverage?SCREEN_DIFFUSE_COMPOSITE_WGSL.replace('return vec4f(value.rgb,0);','return vec4f(value.rgb / max(value.w, 0.01),0);'):SCREEN_DIFFUSE_COMPOSITE_WGSL;
}

/**
 * Per-viewport attachments and linear composite for textured screen GI.
 * One long-lived owner per renderer; resize requires fenced disposal and
 * reprepare. No old/candidate overlap is hidden: caller's global ledger must
 * reserve 36*width*height bytes for this owner plus every live/retired owner.
 * draw() is valid only inside the same private encoder transaction as begin().
 */
export async function createScreenDiffuseCompositeOwner(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly format:GPUTextureFormat;
 /** Only for an independent world estimator with coverage in alpha. */
 readonly normalizeCoverage?:boolean;
 readonly maxBytes:number;readonly isCurrent:()=>boolean;
 readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const int=(v:number,min:number,max:number)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
 if(!device||!o||!int(o.width,1,device.limits.maxTextureDimension2D)||
    !int(o.height,1,device.limits.maxTextureDimension2D)||!int(o.maxBytes,1,0x7fffffff)||
    !['rgba16float','bgra8unorm-srgb','rgba8unorm-srgb'].includes(o.format)||
    typeof o.isCurrent!=='function'||!o.isCurrent()||typeof o.raceDeviceLoss!=='function'||
    typeof o.waitForRetirement!=='function')throw Error('screen diffuse composite unavailable');
 const bytes=o.width*o.height*36;
 if(!Number.isSafeInteger(bytes)||bytes>o.maxBytes||device.limits.maxColorAttachments<3||
    device.limits.maxColorAttachmentBytesPerSample<24)throw Error('screen diffuse attachment budget exceeded');
 const textures:GPUTexture[]=[];let closed=false,pending=false,submitted=false,disposal:Promise<void>|undefined;
 const dispose=()=>{
  if(pending)throw Error('screen diffuse frame pending');
  closed=true;return disposal??=(async()=>{if(submitted)await o.waitForRetirement();for(const t of textures)t.destroy();})();
 };
 try{
  const setup=await screenScopedSetup(device,()=>{
   const make=(label:string,format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{
    const texture=device.createTexture({label,size:[o.width,o.height],format,usage});textures.push(texture);return texture.createView();
   };
   const input=GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING;
   const depth=make('Terra screen depth','depth32float',input);
   const normal=make('Terra screen normal','rgba16float',input);
   const source=make('Terra screen direct source','rgba16float',input);
   const albedo=make('Terra screen receiver albedo','rgba16float',input);
   const indirect=make('Terra screen indirect','rgba16float',GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING);
   const layout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'unfilterable-float'}}]});
   const group=device.createBindGroup({layout,entries:[{binding:0,resource:indirect}]});
   const code=screenDiffuseCompositeShader(!!o.normalizeCoverage);
   const module=device.createShaderModule({label:'Terra screen indirect composite',code});
   const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
   return {depth,normal,source,albedo,indirect,group,layout,module,pipelineLayout};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),issues=info.messages.filter(m=>m.type==='error');
  if(issues.length)throw Error(issues.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createRenderPipelineAsync({layout:setup.pipelineLayout,
   vertex:{module:setup.module,entryPoint:'vs'},fragment:{module:setup.module,entryPoint:'fs',targets:[{
    format:o.format,blend:{color:{operation:'add',srcFactor:'one',dstFactor:'one'},
     alpha:{operation:'add',srcFactor:'zero',dstFactor:'one'}}}]},
   primitive:{topology:'triangle-list'},
   // Render pass has a depth attachment; no depth testing/writes for composite.
   depthStencil:{format:'depth24plus',depthWriteEnabled:false,depthCompare:'always'},
  }));
  if(!o.isCurrent())throw Error('screen diffuse composite stale');
  const groups=new Map<GPUTextureView,GPUBindGroup>([[setup.indirect,setup.group]]);
  return {
   bytes,width:o.width,height:o.height,indirect:setup.indirect,depth:setup.depth,normal:setup.normal,albedo:setup.albedo,
   begin(revision:object){
    if(closed||pending||!o.isCurrent()||!revision)throw Error('screen diffuse composite unavailable');
    pending=true;let settled=false;
    const current=()=>{if(settled||closed||!o.isCurrent())throw Error('screen diffuse frame unavailable');};
    return {
     attachments:Object.freeze({width:o.width,height:o.height,revision,normal:setup.normal,source:setup.source,albedo:setup.albedo,depth:setup.depth}),
     indirect:setup.indirect,
     draw(pass:GPURenderPassEncoder,view:GPUTextureView=setup.indirect){
      current();let group=groups.get(view);
      if(!group){if(groups.size>=3)throw Error('screen diffuse composite views exceeded');
       group=device.createBindGroup({layout:setup.layout,entries:[{binding:0,resource:view}]});groups.set(view,group);}
      pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.draw(3);
     },
     // Settlement must remain possible after scene invalidation/device loss.
     submitted(){if(settled)throw Error('screen diffuse frame already settled');settled=true;pending=false;submitted=true;},
     cancel(){if(settled)throw Error('screen diffuse frame already settled');settled=true;pending=false;},
    };
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
