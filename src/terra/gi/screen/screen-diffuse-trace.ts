/**
 * Bounded screen-space first-hit traversal for a future opaque HDR G-buffer.
 * This does not see off-screen or depth-hidden surfaces and cannot establish
 * world-space visibility behind the nearest depth layer. Depth discontinuities,
 * undersampling and thin geometry can still produce misses or light leaks.
 */
export interface ScreenTraceInput {
 readonly width:number; readonly height:number;
 /** WebGPU NDC depth in [0,1], one float per pixel; 1 is background. */
 readonly depth:Float32Array;
 /** View-space unit normal XYZ and validity in W, four floats per pixel. */
 readonly normal:Float32Array;
 /** First-hit direct-diffuse/emissive radiance in linear RGB, four floats per pixel. */
 readonly radiance:Float32Array;
 readonly projection:Float32Array; readonly inverseProjection:Float32Array;
 readonly origin:readonly [number,number,number]; readonly direction:readonly [number,number,number];
 readonly stepLength:number; readonly thickness:number; readonly maxSteps:number;
}
export type ScreenTraceResult =
 | { readonly state:'hit'; readonly pixel:readonly [number,number]; readonly radiance:readonly [number,number,number] }
 | { readonly state:'miss'; readonly reason:'offscreen'|'background'|'occluded'|'backface'|'invalid'|'no-hit' };
export const SCREEN_TRACE_MAX_STEPS=64;
export const SCREEN_TRACE_MAX_PIXELS=4_194_304;
const miss=(reason:Extract<ScreenTraceResult,{state:'miss'}>['reason']):ScreenTraceResult=>({state:'miss',reason});
const finite=(values:ArrayLike<number>)=>Array.from(values).every(value=>Number.isFinite(value)&&Math.abs(value)<1e20);
function mul(matrix:Float32Array,x:number,y:number,z:number,w:number):[number,number,number,number]{
 return [0,1,2,3].map(row=>matrix[row]!*x+matrix[4+row]!*y+matrix[8+row]!*z+matrix[12+row]!*w) as [number,number,number,number];
}
/** CPU oracle for testing traversal decisions; invalid visited samples fail closed. */
export function traceScreenDiffuseRay(input:ScreenTraceInput):ScreenTraceResult {
 const {width,height,depth,normal,radiance,projection,inverseProjection,origin,direction,stepLength,thickness,maxSteps}=input;
 if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width*height>SCREEN_TRACE_MAX_PIXELS||
    !(depth instanceof Float32Array)||depth.length!==width*height||
    !(normal instanceof Float32Array)||normal.length!==width*height*4||
    !(radiance instanceof Float32Array)||radiance.length!==width*height*4||
    !(projection instanceof Float32Array)||projection.length!==16||!finite(projection)||
    !(inverseProjection instanceof Float32Array)||inverseProjection.length!==16||!finite(inverseProjection)||
    !Array.isArray(origin)||origin.length!==3||!finite(origin)||origin[2]>=0||
    !Array.isArray(direction)||direction.length!==3||!finite(direction)||
    !Number.isFinite(stepLength)||stepLength<=0||stepLength>=1e20||!Number.isFinite(thickness)||thickness<=0||thickness>=1e20||
    !Number.isSafeInteger(maxSteps)||maxSteps<1||maxSteps>SCREEN_TRACE_MAX_STEPS) throw new RangeError('Invalid screen trace inputs');
 // Verify supplied matrices are inverse before trusting reconstructed depth.
 for(let col=0;col<4;col++)for(let row=0;row<4;row++){
  let value=0;for(let k=0;k<4;k++)value+=projection[k*4+row]!*inverseProjection[col*4+k]!;
  if(!Number.isFinite(value)||Math.abs(value-(row===col?1:0))>1e-3)throw new RangeError('Projection inverse mismatch');
 }
 const length=Math.hypot(...direction);if(!Number.isFinite(length)||length<1e-8)throw new RangeError('Invalid ray direction');
 const d=direction.map(value=>value/length);
 let background=false, frontSeen=false;
 for(let step=1;step<=maxSteps;step++){
  const distance=step*stepLength;
  const point=[origin[0]+distance*d[0]!,origin[1]+distance*d[1]!,origin[2]+distance*d[2]!] as const;
  const clip=mul(projection,...point,1);
  if(!finite(clip)||clip[3]<=1e-8)return miss('offscreen');
  const ndc=clip.slice(0,3).map(value=>value/clip[3]),u=ndc[0]!*0.5+0.5,v=0.5-ndc[1]!*0.5;
  if(u<0||u>=1||v<0||v>=1||ndc[2]!<0||ndc[2]!>1)return miss('offscreen');
  const x=Math.floor(u*width),y=Math.floor(v*height),index=y*width+x,z=depth[index]!;
  if(!Number.isFinite(z)||z<0||z>1)return miss('invalid');
  if(z>=1){background=true;frontSeen=false;continue;}
  const reconstructed=mul(inverseProjection,(x+.5)/width*2-1,1-(y+.5)/height*2,z,1);
  if(!finite(reconstructed)||Math.abs(reconstructed[3])<1e-8)return miss('invalid');
  const sceneZ=reconstructed[2]/reconstructed[3];
  if(!Number.isFinite(sceneZ)||sceneZ>=0)return miss('invalid');
  const delta=sceneZ-point[2];
  if(delta<0){frontSeen=true;continue;}
  if(!frontSeen||delta>thickness)return miss('occluded');
  const i=index*4,nx=normal[i]!,ny=normal[i+1]!,nz=normal[i+2]!,valid=normal[i+3]!;
  const nlen=Math.hypot(nx,ny,nz);
  if(!Number.isFinite(valid)||valid<.5||!finite([nx,ny,nz])||!Number.isFinite(nlen)||nlen<1e-8)return miss('invalid');
  if((nx*d[0]!+ny*d[1]!+nz*d[2]!)/nlen>=-1e-4)return miss('backface');
  const rgb=[radiance[i]!,radiance[i+1]!,radiance[i+2]!] as const;
  if(!Number.isFinite(radiance[i+3]!)||radiance[i+3]!<.5||rgb.some(value=>!Number.isFinite(value)||value<0||value>65504))return miss('invalid');
  return {state:'hit',pixel:[x,y],radiance:rgb};
 }
 return miss(background?'background':'no-hit');
}

/**
 * GPU twin: texture inputs must have the same dimensions; host validates inverse
 * projection and trace limits. Normal/ray direction are view-space, and the
 * normal attachment W marks valid opaque pixels. vec4.w=1 means accepted hit.
 */
export const SCREEN_DIFFUSE_TRACE_WGSL=/* wgsl */ `
struct TerraScreenTraceParams {
 projection: mat4x4<f32>, inverseProjection: mat4x4<f32>,
 stepLength: f32, thickness: f32, maxSteps: u32, _padding: u32,
}
fn terraScreenFinite3(v: vec3<f32>) -> bool { return all(abs(v) < vec3<f32>(1e20)); }
fn terraTraceScreenDiffuse(depthTex: texture_depth_2d, normalTex: texture_2d<f32>, sourceTex: texture_2d<f32>,
 params: TerraScreenTraceParams, origin: vec3<f32>, ray: vec3<f32>) -> vec4<f32> {
 if (!terraScreenFinite3(origin) || !terraScreenFinite3(ray) || origin.z >= 0.0 ||
     dot(ray,ray) < 1e-16 || !(params.stepLength > 0.0 && params.stepLength < 1e20) ||
     !(params.thickness > 0.0 && params.thickness < 1e20) ||
     params.maxSteps == 0u || params.maxSteps > 64u) { return vec4<f32>(0.0); }
 let direction=normalize(ray);
 let dims=textureDimensions(depthTex);
 if (any(dims != textureDimensions(normalTex)) || any(dims != textureDimensions(sourceTex))) { return vec4<f32>(0.0); }
 var frontSeen=false;
 for (var step=1u; step<=params.maxSteps; step=step+1u) {
  let point=origin+direction*(f32(step)*params.stepLength);
  let clip=params.projection*vec4<f32>(point,1.0);
  if (!terraScreenFinite3(clip.xyz) || !(clip.w>1e-8 && clip.w<1e20)) { return vec4<f32>(0.0); }
  let ndc=clip.xyz/clip.w;
  let uv=vec2<f32>(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  if (any(uv<vec2<f32>(0.0)) || any(uv>=vec2<f32>(1.0)) || ndc.z<0.0 || ndc.z>1.0) { return vec4<f32>(0.0); }
  let pixel=vec2<i32>(uv*vec2<f32>(dims));
  let z=textureLoad(depthTex,pixel,0);
  if (!(z>=0.0 && z<=1.0)) { return vec4<f32>(0.0); }
  if (z>=1.0) { frontSeen=false; continue; }
  let pixelNdc=vec2<f32>((f32(pixel.x)+0.5)/f32(dims.x)*2.0-1.0,1.0-(f32(pixel.y)+0.5)/f32(dims.y)*2.0);
  let reconstructed=params.inverseProjection*vec4<f32>(pixelNdc,z,1.0);
  if (!terraScreenFinite3(reconstructed.xyz) || !(abs(reconstructed.w)>1e-8 && abs(reconstructed.w)<1e20)) { return vec4<f32>(0.0); }
  let sceneZ=reconstructed.z/reconstructed.w;
  if (!(sceneZ<0.0 && sceneZ> -1e20)) { return vec4<f32>(0.0); }
  let delta=sceneZ-point.z;
  if (delta<0.0) { frontSeen=true; continue; }
  if (!frontSeen || delta>params.thickness) { return vec4<f32>(0.0); }
  let sourceNormal=textureLoad(normalTex,pixel,0);
  if (!(sourceNormal.w>=0.5) || !terraScreenFinite3(sourceNormal.xyz) || dot(sourceNormal.xyz,sourceNormal.xyz)<1e-16 ||
      dot(normalize(sourceNormal.xyz),direction)>= -0.0001) { return vec4<f32>(0.0); }
  let source=textureLoad(sourceTex,pixel,0);
  if (!(source.w>=0.5 && source.w<1e20) || !terraScreenFinite3(source.rgb) || any(source.rgb<vec3<f32>(0.0)) || any(source.rgb>vec3<f32>(65504.0))) { return vec4<f32>(0.0); }
  return vec4<f32>(source.rgb,1.0);
 }
 return vec4<f32>(0.0);
}
`;
