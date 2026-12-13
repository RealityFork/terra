/**
 * Prepare bounded world-ray records from current screen attachments. Records
 * use WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL's 36-float ABI, so the existing
 * complete multi-range primary and shadow traversal and donor material batches
 * can consume them. Resolve the receiver using receiverColor, not fake UV.
 *
 * In screen-misses mode, only pixels for which all screen rays missed are
 * eligible and the world ray reuses the first screen direction. All-surfaces
 * mode independently estimates sky visibility for every eligible receiver.
 * A coarse cell samples one representative pixel: this is NOT full coverage.
 * Same-frame depth, normals, albedo, unfiltered screen result, camera and scene lease are
 * required; any missing input stays invalid. The owner must reserve records,
 * both 112-byte states, original UV/index/color snapshots, material batches,
 * all output textures, active/retired BVHs and per-range dispatches up front.
 */
export const WORLD_GI_SCREEN_GRID_WGSL=/* wgsl */ `
struct GridRecord {
 position:vec4f,normal:vec4f,receiverUv:vec4f,direction:vec4f,output:vec4f,
 hitIds:vec4u,baryCos:vec4f,receiverColor:vec4f,sourceDirect:vec4f,
}
struct GridParams {
 inverseProjection:mat4x4f,inverseView:mat4x4f,
 // grid width, grid height, sample seed, flags: bit 0 all surfaces, bit 1 jitter
 info:vec4u,
}
@group(0) @binding(0) var gridDepth:texture_depth_2d;
@group(0) @binding(1) var gridNormal:texture_2d<f32>;
@group(0) @binding(2) var gridAlbedo:texture_2d<f32>;
@group(0) @binding(3) var gridScreen:texture_2d<f32>;
@group(0) @binding(4) var<storage,read_write> gridRecords:array<GridRecord>;
@group(0) @binding(5) var<uniform> grid:GridParams;
fn gridHash(x0:u32)->u32{
 var x=x0;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn gridRandom(x:u32)->f32{return f32(gridHash(x)>>8u)*(1.0/16777216.0);}
fn gridFinite(v:vec3f)->bool{return all(abs(v)<vec3f(1e20));}
@compute @workgroup_size(8,8) fn terraWorldGridPrepare(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=grid.info.x||id.y>=grid.info.y||grid.info.x==0u||grid.info.y==0u){return;}
 let index=id.y*grid.info.x+id.x;if(index>=arrayLength(&gridRecords)){return;}
 var r:GridRecord;r.output=vec4f(0,0,0,2);gridRecords[index]=r;
 let size=textureDimensions(gridDepth);
 if(any(size!=textureDimensions(gridNormal))||any(size!=textureDimensions(gridAlbedo))||
    any(size!=textureDimensions(gridScreen))||any(size==vec2u(0))){return;}
 var offset=vec2f(.5);
 if((grid.info.w&2u)!=0u){
  let phase=(grid.info.z+gridHash(index))&15u;
  offset=(vec2f(f32(phase&3u),f32(phase>>2u))+vec2f(.5))*.25;
 }
 let samplePos=(vec2f(id.xy)+offset)/vec2f(grid.info.xy);
 let pixel=vec2i(min(vec2u(samplePos*vec2f(size)),size-vec2u(1)));
 let screen=textureLoad(gridScreen,pixel,0);
 // Screen hit already contributes; mixed/partial hits need a different estimator.
 if((grid.info.w&1u)==0u && !(screen.w==0.0)){return;}
 let z=textureLoad(gridDepth,pixel,0);let n=textureLoad(gridNormal,pixel,0);
 let a=textureLoad(gridAlbedo,pixel,0);
 if(!(z>=0.0&&z<1.0)||n.w<0.5||a.w<0.5||!gridFinite(n.xyz)||
    !gridFinite(a.rgb)||any(a.rgb<vec3f(0))||any(a.rgb>vec3f(1))||dot(n.xyz,n.xyz)<1e-16){return;}
 let ndc=vec2f((f32(pixel.x)+0.5)/f32(size.x)*2.0-1.0,1.0-(f32(pixel.y)+0.5)/f32(size.y)*2.0);
 let p=grid.inverseProjection*vec4f(ndc,z,1.0);
 if(!gridFinite(p.xyz)||!(abs(p.w)>1e-8&&abs(p.w)<1e20)){return;}
 let world=grid.inverseView*vec4f(p.xyz/p.w,1.0);
 let normal=normalize((grid.inverseView*vec4f(n.xyz,0)).xyz);
 if(!gridFinite(world.xyz)||!gridFinite(normal)||abs(length(normal)-1.0)>0.0001){return;}
 // Match the first screen direction, including view-space basis and seed.
 // An independent world direction conditioned on a screen miss is biased.
 let seed=u32(pixel.x)+u32(pixel.y)*size.x+gridHash(grid.info.z);
 let u=gridRandom(seed);let v=gridRandom(seed^0x9e3779b9u);
 let radius=sqrt(u);let phi=6.28318530718*v;let viewNormal=normalize(n.xyz);
 let axis=select(vec3f(0,0,1),vec3f(0,1,0),abs(viewNormal.z)>0.999);
 let tangent=normalize(cross(axis,viewNormal));let bitangent=cross(viewNormal,tangent);
 let viewDirection=normalize(tangent*(radius*cos(phi))+bitangent*(radius*sin(phi))+viewNormal*sqrt(1.0-u));
 let direction=normalize((grid.inverseView*vec4f(viewDirection,0)).xyz);
 if(!gridFinite(direction)||dot(normal,direction)<=0.0){return;}
 r.position=vec4f(world.xyz,1);r.normal=vec4f(normal,0);r.receiverUv=vec4f(0);
 r.direction=vec4f(direction,0);r.receiverColor=vec4f(a.rgb,1);r.output=vec4f(0,0,0,2);
 gridRecords[index]=r;
}
`;

/** Logical budget excludes scene/BVH/material buffers and other live owners. */
export function validateWorldGiScreenGrid(o:{width:number;height:number;rangeCount:number;materialCount:number;maxBytes:number;maxWork:number;maxDispatches:number}){
 const safe=(x:number,min:number,max:number)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
 if(!o||!safe(o.width,1,1024)||!safe(o.height,1,1024)||!safe(o.rangeCount,1,1024)||!safe(o.materialCount,1,32)||
    !safe(o.maxBytes,1,0x7fffffff)||!safe(o.maxWork,1,Number.MAX_SAFE_INTEGER)||!safe(o.maxDispatches,1,0x7fffffff))
  throw Error('invalid world GI grid limits');
 const count=o.width*o.height,bytes=count*(144+112*2+16)+144;
 // Two full traversals with bounded per-range operations. Shader/material work
 // and output reconstruction have explicit additional linear allowances.
 const work=count*(2*o.rangeCount*131072+o.materialCount*4096+16);
 const dispatches=2*(o.rangeCount+1)+o.materialCount+6;
 if(!Number.isSafeInteger(bytes)||!Number.isSafeInteger(work)||bytes>o.maxBytes||work>o.maxWork||dispatches>o.maxDispatches)
  throw Error('world GI grid budget exceeded');
 return Object.freeze({count,bytes,work,dispatches});
}
