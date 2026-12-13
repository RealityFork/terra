import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

/** Small bilateral filter in screen space. Missing rays retain zero weight in the
 * numerator but participate in the denominator, so a sparse hit is never
 * amplified as though all rays hit. Depth/normal rejection reduces, but cannot
 * eliminate, light leaking between nearby surfaces. */
export const SCREEN_DIFFUSE_SPATIAL_WGSL=/* wgsl */ `
@group(0) @binding(0) var inputGi:texture_2d<f32>;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var normal:texture_2d<f32>;
@group(0) @binding(3) var outputGi:texture_storage_2d<rgba16float,write>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u){
 let size=textureDimensions(outputGi);
 if(any(id.xy>=size)){return;}
 let p=vec2i(id.xy);let z=textureLoad(depth,p,0);let n=textureLoad(normal,p,0);
 let original=textureLoad(inputGi,p,0);
 if(!(z>=0.0&&z<1.0)||n.w<0.5||dot(n.xyz,n.xyz)<0.0001){
  textureStore(outputGi,p,original);return;
 }
 let center=normalize(n.xyz);var sum=vec4f(0);var total=0.0;
 for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
  let q=p+vec2i(x,y);
  if(any(q<vec2i(0))||any(q>=vec2i(size))){continue;}
  let nz=textureLoad(depth,q,0);let nn=textureLoad(normal,q,0);
  if(!(nz>=0.0&&nz<1.0)||nn.w<0.5||dot(nn.xyz,nn.xyz)<0.0001){continue;}
  let alignment=dot(center,normalize(nn.xyz));
  if(alignment<0.9||abs(nz-z)>0.0015){continue;}
  let value=textureLoad(inputGi,q,0);
  if(any(!(abs(value)<vec4f(1e20)))||any(value<vec4f(0))||value.w>1.0){continue;}
  let spatial=select(select(1.0,2.0,x==0||y==0),4.0,x==0&&y==0);
  let weight=spatial*pow(max(alignment,0.0),8.0);
  sum+=value*weight;total+=weight;
 }}
 if(total<=0.0){textureStore(outputGi,p,original);return;}
 textureStore(outputGi,p,sum/total);
}`;

export async function createScreenDiffuseSpatialOwner(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly input:GPUTextureView;readonly depth:GPUTextureView;
 /** Experimental sparse filter stride in pixels; may blur indirect lighting. */
 readonly step?:number;
 readonly normal:GPUTextureView;readonly maxBytes:number;readonly isCurrent:()=>boolean;
 readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const bytes=o.width*o.height*8;
 if(!Number.isSafeInteger(o.step??1)||(o.step??1)<1||(o.step??1)>16||!Number.isSafeInteger(o.width)||!Number.isSafeInteger(o.height)||o.width<1||o.height<1||
    o.width>device.limits.maxTextureDimension2D||o.height>device.limits.maxTextureDimension2D||
    !Number.isSafeInteger(bytes)||!Number.isSafeInteger(o.maxBytes)||bytes>o.maxBytes||
    !o.input||!o.depth||!o.normal||!o.isCurrent())throw Error('screen spatial filter unavailable');
 let texture:GPUTexture|undefined,closing=false,pending=false,wrote=false,disposal:Promise<void>|undefined;
 const dispose=()=>{
  if(pending)throw Error('screen spatial frame pending');
  closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();texture?.destroy();})();
 };
 try{
  const setup=await screenScopedSetup(device,()=>{
   texture=device.createTexture({label:'Terra spatial GI',size:[o.width,o.height],format:'rgba16float',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING});
   const output=texture.createView();
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
   ]});
   const group=device.createBindGroup({layout,entries:[
    {binding:0,resource:o.input},{binding:1,resource:o.depth},{binding:2,resource:o.normal},{binding:3,resource:output}]});
   const code=(o.step??1)===1?SCREEN_DIFFUSE_SPATIAL_WGSL:SCREEN_DIFFUSE_SPATIAL_WGSL.replace('let q=p+vec2i(x,y);',`let q=p+vec2i(x,y)*${o.step};`);
   const module=device.createShaderModule({label:'Terra spatial GI filter',code});
   return {output,group,module,layout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.module,entryPoint:'main'}}));
  if(!o.isCurrent())throw Error('screen spatial filter stale');
  return {
   bytes,output:setup.output,
   encode(encoder:GPUCommandEncoder){
    if(closing||pending||!o.isCurrent())throw Error('screen spatial frame unavailable');
    pending=true;
    try{
     const pass=encoder.beginComputePass({label:'Terra spatial GI denoise'});
     pass.setPipeline(pipeline);pass.setBindGroup(0,setup.group);
     pass.dispatchWorkgroups(Math.ceil(o.width/8),Math.ceil(o.height/8));pass.end();
     let settled=false;return {
      submitted(){if(settled)throw Error('screen spatial frame settled');settled=true;pending=false;wrote=true;},
      cancel(){if(settled)throw Error('screen spatial frame settled');settled=true;pending=false;},
     };
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
