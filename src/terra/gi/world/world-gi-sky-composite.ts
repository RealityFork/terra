import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../screen/screen-diffuse-frame.ts';

/** Reconstruct sparse world-sky samples onto the screen. Normal, distance and
 * a bounded plane test reject some unrelated surfaces; sparse interpolation is
 * approximate and can still leak at sub-cell geometry. Samples marked unknown never add light.
 * The direct sky term is independent of the screen-space surface-bounce term.
 */
export const WORLD_SKY_COMPOSITE_WGSL=/* wgsl */ `
struct Record {position:vec4f,normal:vec4f,receiverUv:vec4f,direction:vec4f,output:vec4f,
 hitIds:vec4u,baryCos:vec4f,receiverColor:vec4f,sourceDirect:vec4f}
struct Params {inverseProjection:mat4x4f,inverseView:mat4x4f,info:vec4u}
@group(0) @binding(0) var depth:texture_depth_2d;
@group(0) @binding(1) var normals:texture_2d<f32>;
@group(0) @binding(2) var screen:texture_2d<f32>;
@group(0) @binding(3) var<storage,read> records:array<Record>;
@group(0) @binding(4) var<uniform> params:Params;
@group(0) @binding(5) var output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(6) var albedo:texture_2d<f32>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u){
 let size=textureDimensions(output);if(any(id.xy>=size)){return;}
 let pixel=vec2i(id.xy);let base=select(textureLoad(screen,pixel,0),vec4f(0),params.info.z==1u);
 // In hybrid mode the world sample replaces only a missing screen ray.
 if((params.info.w&1u)!=0u&&base.w>0.0){textureStore(output,pixel,base);return;}
 let z=textureLoad(depth,pixel,0);let n=textureLoad(normals,pixel,0);
 if(!(z>=0.0&&z<1.0)||n.w<.5||dot(n.xyz,n.xyz)<1e-16){textureStore(output,pixel,base);return;}
 let ndc=vec2f((f32(id.x)+.5)/f32(size.x)*2.0-1.0,1.0-(f32(id.y)+.5)/f32(size.y)*2.0);
 let p=params.inverseProjection*vec4f(ndc,z,1);
 if(!(abs(p.w)>1e-8&&abs(p.w)<1e20)){textureStore(output,pixel,base);return;}
 let world=(params.inverseView*vec4f(p.xyz/p.w,1)).xyz;
 let normal=normalize((params.inverseView*vec4f(n.xyz,0)).xyz);
 if(any(!(abs(world)<vec3f(1e20)))||any(!(abs(normal)<vec3f(1e20)))){textureStore(output,pixel,base);return;}
 let grid=vec2i(params.info.xy);let g=(vec2f(id.xy)+vec2f(.5))/vec2f(size)*vec2f(grid)-vec2f(.5);
 let origin=vec2i(floor(g));let fraction=fract(g);var distanceLimit=max(.15,length(p.xyz/p.w)*.04);
 // A fixed world-space radius can be smaller than a projected grid cell,
 // leaving unsampled holes even on a flat uniformly lit surface. Bound the
 // expanded radius: this remains approximate and does not test occlusion.
 if((params.info.w&2u)!=0u){
  let px=params.inverseProjection*vec4f(ndc+vec2f(2.0/f32(size.x),0.0),z,1.0);
  let py=params.inverseProjection*vec4f(ndc+vec2f(0.0,2.0/f32(size.y)),z,1.0);
  if(abs(px.w)>1e-8&&abs(py.w)>1e-8&&abs(px.w)<1e20&&abs(py.w)<1e20){
   let dx=length(px.xyz/px.w-p.xyz/p.w)*f32(size.x)/f32(grid.x);
   let dy=length(py.xyz/py.w-p.xyz/p.w)*f32(size.y)/f32(grid.y);
   let footprint=length(vec2f(dx,dy));
   if(footprint>=0.0&&footprint<1e20){distanceLimit=max(distanceLimit,min(.75,footprint*.9));}
  }
 }
 var total=vec3f(0);var totalWeight=0.0;
 for(var y=0;y<2;y++){for(var x=0;x<2;x++){
  let cell=clamp(origin+vec2i(x,y),vec2i(0),grid-vec2i(1));let idx=u32(cell.y*grid.x+cell.x);
  if(idx>=arrayLength(&records)){continue;}
  let r=records[idx];
  if(r.output.w!=1.0||r.position.w!=1.0||any(!(abs(r.output.xyz)<vec3f(1e20)))||any(r.output.xyz<vec3f(0))||
     any(!(abs(r.position.xyz)<vec3f(1e20)))||any(!(abs(r.normal.xyz)<vec3f(1e20)))){continue;}
  let separation=r.position.xyz-world;let dist=length(separation);let align=dot(normal,r.normal.xyz);
  // Reject nearby parallel layers, which a distance-and-normal test confuses.
  // The bounded tolerance is heuristic and cannot replace visibility rays.
  let planeLimit=clamp(length(p.xyz/p.w)*.002,.015,.05);
  let planeDistance=max(abs(dot(separation,normal)),abs(dot(separation,r.normal.xyz)));
  if(dist>distanceLimit||align<.9||planeDistance>planeLimit){continue;}
  let wx=select(1.0-fraction.x,fraction.x,x==1);let wy=select(1.0-fraction.y,fraction.y,y==1);
  let weight=wx*wy*max(0.0,1.0-dist/distanceLimit)*pow(max(align,0.0),8.0);
  total+=r.output.rgb*weight;totalWeight+=weight;
 }}
 let receiver=textureLoad(albedo,pixel,0);
 if(totalWeight>1e-6&&receiver.w>=.5&&all(receiver.rgb>=vec3f(0))&&all(receiver.rgb<=vec3f(1))){
  textureStore(output,pixel,vec4f(min(base.rgb+receiver.rgb*total/totalWeight,vec3f(65504)),1));}
 else{textureStore(output,pixel,base);}
}
`;

export async function createWorldSkyComposite(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly gridWidth:number;readonly gridHeight:number;
 readonly depth:GPUTextureView;readonly normal:GPUTextureView;readonly screen:GPUTextureView;readonly albedo:GPUTextureView;readonly records:GPUBuffer;
 readonly replaceScreenBounce?:boolean;readonly hybridMissOnly?:boolean;readonly adaptiveCoverage?:boolean;readonly maxBytes:number;readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
 readonly waitForRetirement:()=>Promise<void>;
}){
 const bytes=o.width*o.height*8+144;
 if(o.replaceScreenBounce&&o.hybridMissOnly)throw Error('world sky hybrid cannot replace screen bounce');
 if(!Number.isSafeInteger(o.width)||!Number.isSafeInteger(o.height)||!Number.isSafeInteger(o.gridWidth)||!Number.isSafeInteger(o.gridHeight)||
    o.width<1||o.height<1||o.gridWidth<1||o.gridHeight<1||o.gridWidth>o.width||o.gridHeight>o.height||
    !Number.isSafeInteger(o.maxBytes)||bytes>o.maxBytes||!o.isCurrent()||o.records.size<o.gridWidth*o.gridHeight*144)
  throw Error('world sky composite unavailable');
 let texture:GPUTexture|undefined,params:GPUBuffer|undefined,closing=false,pending=false,wrote=false,disposal:Promise<void>|undefined;
 const dispose=()=>{if(pending)throw Error('world sky composite frame pending');closing=true;return disposal??=(async()=>{
  if(wrote)await o.waitForRetirement();texture?.destroy();params?.destroy();})();};
 try{
  const setup=await screenScopedSetup(device,()=>{
   texture=device.createTexture({size:[o.width,o.height],format:'rgba16float',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING,label:'Terra world sky composite'});
   params=device.createBuffer({size:144,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
   const output=texture.createView(),layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
    ...[1,2].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float' as const}})),
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:144}},
    {binding:5,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
    {binding:6,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}}]});
   const group=device.createBindGroup({layout,entries:[{binding:0,resource:o.depth},{binding:1,resource:o.normal},
    {binding:2,resource:o.screen},{binding:3,resource:{buffer:o.records}},{binding:4,resource:{buffer:params}},{binding:5,resource:output},{binding:6,resource:o.albedo}]});
   const module=device.createShaderModule({label:'Terra world sky composite',code:WORLD_SKY_COMPOSITE_WGSL});
   return {output,group,module,layout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.module,entryPoint:'main'}}));
  if(!o.isCurrent())throw Error('world sky composite stale');
  return {
   bytes,output:setup.output,
   encode(encoder:GPUCommandEncoder,frame:ScreenDiffuseFrame){
    if(closing||pending||!o.isCurrent())throw Error('world sky composite frame unavailable');
    const f=snapshotScreenDiffuseFrame(frame);if(f.width!==o.width||f.height!==o.height)throw Error('world sky camera size changed');
    const data=new ArrayBuffer(144),floats=new Float32Array(data),ints=new Uint32Array(data);
    floats.set(f.inverseProjection,0);floats.set(f.inverseView,16);ints.set([o.gridWidth,o.gridHeight,o.replaceScreenBounce?1:0,(o.hybridMissOnly?1:0)|(o.adaptiveCoverage?2:0)],32);
    pending=true;
    try{
     // queue.writeBuffer is submitted independently of the command encoder;
     // even a cancelled frame must wait before its buffer is destroyed.
     wrote=true;device.queue.writeBuffer(params!,0,data);
     const pass=encoder.beginComputePass({label:'Terra world sky reconstruction'});pass.setPipeline(pipeline);pass.setBindGroup(0,setup.group);
     pass.dispatchWorkgroups(Math.ceil(o.width/8),Math.ceil(o.height/8));pass.end();
     let settled=false;return {submitted(){if(!settled){settled=true;pending=false;wrote=true;}},cancel(){if(!settled){settled=true;pending=false;}}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
