/**
 * Bounded standalone depth-cubemap shadows for one imported KHR_lights_punctual point.
 *
 * Six square faces use an explicit +X,-X,+Y,-Y,+Z,-Z basis shared with WGSL.
 * The selected source is keyed by node binding, scene generation and frame version;
 * stale state disables shadows and leaves all direct lights visible. Point shadows
 * apply to one selected point light only. This is not viewer integration and carries
 * no performance claim.
 *
 * Depth is WebGPU forward-Z (near=0, far=1), right-handed view with camera forward
 * along the selected face's world direction. One map is bounded to 24 MiB at 1024²
 * per face; transactional resize may temporarily hold old+candidate (48 MiB).
 */
import { parseGltfPunctualLights } from './gltf-punctual-lights.ts';
import {
  evaluateGltfPunctualPbrDirectSum,
  type TerraGltfPunctualPbrMaterial,
  type TerraGltfPunctualPbrRgb,
} from './gltf-punctual-pbr.ts';
import { composeTerraGltfPunctualPbrViewerShader } from './gltf-punctual-pbr-renderer.ts';
import type { LightingVec3, PunctualLighting } from '../../lighting/punctual-lighting.ts';

export const TERRA_PUNCTUAL_POINT_SHADOW_FACE_COUNT = 6;
export const TERRA_PUNCTUAL_POINT_SHADOW_MAX_FACE_DIMENSION = 1024;
export const TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES = 24 * 1024 * 1024;
export const TERRA_PUNCTUAL_POINT_SHADOW_MAX_PCF_RADIUS = 2;
export const TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES = 432;
const DEPTH_FORMAT: GPUTextureFormat = 'depth32float';
const TEXTURE_USAGE = 0x10 | 0x04;

export type TerraPointShadowVec3 = readonly [number, number, number];
export type TerraPointShadowFace = 0 | 1 | 2 | 3 | 4 | 5;
const FACE_FORWARD: readonly TerraPointShadowVec3[] = [
  [1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
];
const FACE_UP: readonly TerraPointShadowVec3[] = [
  [0,1,0],[0,1,0],[0,0,-1],[0,0,1],[0,1,0],[0,1,0],
];

export interface TerraPointShadowIdentity {
  readonly sceneGeneration:number;
  readonly frameVersion:number;
  /** Index into parseGltfPunctualLights(document).nodeBindings and the ordered packed light buffer. */
  readonly lightIndex:number;
  readonly nodeIndex:number;
}
export interface TerraPointShadowFrame {
  readonly enabled:boolean;
  /** True only after resolveTerraPunctualPointShadowFrame checked the current source and frame key. */
  readonly validatedForCurrentFrame:boolean;
  readonly identity:TerraPointShadowIdentity;
  readonly position:TerraPointShadowVec3;
  readonly nearPlane:number;
  readonly farPlane:number;
  /** Face order: +X,-X,+Y,-Y,+Z,-Z. Frozen Float32-rounded column-major matrices. */
  readonly faceViewProjections:readonly (readonly number[])[];
  readonly reason?:string;
}
export interface TerraPointShadowFrameInput extends TerraPointShadowIdentity {
  readonly document:unknown;
  readonly worldMatrices:ReadonlyMap<number,ArrayLike<number>>|readonly (ArrayLike<number>|undefined)[];
  readonly nearPlane?:number;
  /** Used only if the selected point light has no glTF range. Defaults to 100 metres. */
  readonly farPlane?:number;
}
export interface TerraPointShadowProjection {
  readonly face:TerraPointShadowFace;
  readonly uv:readonly [number,number];
  readonly depth:number;
  readonly distance:number;
}
export class TerraPunctualPointShadowError extends Error {
  constructor(message:string){super(message);this.name='TerraPunctualPointShadowError';}
}
function checkedU32(value:number,label:string):number {
  if(!Number.isSafeInteger(value)||value<0||value>0xffff_ffff)throw new RangeError(label+' must be a u32');
  return value;
}
function f32(value:number,label:string):number {
  const out=Math.fround(value);
  if(!Number.isFinite(value)||!Number.isFinite(out))throw new RangeError(label+' must be finite Float32');
  return out;
}
function finiteMatrix(matrix:ArrayLike<number>):void {
  if(matrix===null||typeof matrix!=='object'||matrix.length!==16)throw new TerraPunctualPointShadowError('world matrix must contain exactly 16 values');
  for(let i=0;i<16;i++)if(!Number.isFinite(matrix[i]))throw new TerraPunctualPointShadowError('world matrix must be finite');
  if(matrix[3]!==0||matrix[7]!==0||matrix[11]!==0||matrix[15]!==1)throw new TerraPunctualPointShadowError('world matrix must be affine');
}
function matrixFor(input:TerraPointShadowFrameInput):ArrayLike<number>|undefined {
  return Array.isArray(input.worldMatrices)
    ? input.worldMatrices[input.nodeIndex]
    : (input.worldMatrices as ReadonlyMap<number,ArrayLike<number>>).get(input.nodeIndex);
}
function dot(a:ArrayLike<number>,b:ArrayLike<number>):number{return a[0]!*b[0]!+a[1]!*b[1]!+a[2]!*b[2]!;}
function cross(a:ArrayLike<number>,b:ArrayLike<number>):[number,number,number]{
  return [a[1]!*b[2]!-a[2]!*b[1]!,a[2]!*b[0]!-a[0]!*b[2]!,a[0]!*b[1]!-a[1]!*b[0]!];
}
function normalize(v:ArrayLike<number>,label:string):TerraPointShadowVec3{
  const scale=Math.max(Math.abs(v[0]!),Math.abs(v[1]!),Math.abs(v[2]!));
  if(!(scale>0)||!Number.isFinite(scale))throw new TerraPunctualPointShadowError(label+' must be nonzero and finite');
  const x=v[0]!/scale,y=v[1]!/scale,z=v[2]!/scale,len=Math.hypot(x,y,z);
  return [f32(x/len,label),f32(y/len,label),f32(z/len,label)];
}
function lookAt(position:TerraPointShadowVec3,face:TerraPointShadowFace):Float32Array {
  const forward=FACE_FORWARD[face]!,up=FACE_UP[face]!,right=normalize(cross(forward,up),'face right');
  const cameraUp=normalize(cross(right,forward),'face up');
  return new Float32Array([
    right[0],cameraUp[0],-forward[0],0,
    right[1],cameraUp[1],-forward[1],0,
    right[2],cameraUp[2],-forward[2],0,
    -dot(right,position),-dot(cameraUp,position),dot(forward,position),1,
  ]);
}
function multiply4(a:ArrayLike<number>,b:ArrayLike<number>):Float32Array {
  const out=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++){
    let sum=0;for(let k=0;k<4;k++)sum+=a[k*4+r]!*b[c*4+k]!;
    out[c*4+r]=f32(sum,'point shadow matrix');
  }
  return out;
}
function perspective90(near:number,far:number):Float32Array {
  const a=far/(near-far),b=near*far/(near-far);
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,a,-1, 0,0,b,0]);
}
function transformPoint(m:ArrayLike<number>,p:ArrayLike<number>):[number,number,number,number]{
  return [
    m[0]!*p[0]!+m[4]!*p[1]!+m[8]!*p[2]!+m[12]!,
    m[1]!*p[0]!+m[5]!*p[1]!+m[9]!*p[2]!+m[13]!,
    m[2]!*p[0]!+m[6]!*p[1]!+m[10]!*p[2]!+m[14]!,
    m[3]!*p[0]!+m[7]!*p[1]!+m[11]!*p[2]!+m[15]!,
  ];
}

/** Deterministic major-axis selection. Ties resolve X before Y before Z. */
export function selectTerraPointShadowFace(direction:ArrayLike<number>):TerraPointShadowFace {
  if(direction===null||typeof direction!=='object'||direction.length!==3||
     !Number.isFinite(direction[0])||!Number.isFinite(direction[1])||!Number.isFinite(direction[2])) {
    throw new RangeError('point shadow direction must be a finite vec3');
  }
  const x=direction[0]!,y=direction[1]!,z=direction[2]!,ax=Math.abs(x),ay=Math.abs(y),az=Math.abs(z);
  if(Math.max(ax,ay,az)===0)throw new RangeError('point shadow direction must be nonzero');
  if(ax>=ay&&ax>=az)return x>=0?0:1;
  if(ay>=az)return y>=0?2:3;
  return z>=0?4:5;
}
function faceUv(direction:ArrayLike<number>,face:TerraPointShadowFace):readonly [number,number] {
  const ax=Math.abs(direction[0]!),ay=Math.abs(direction[1]!),az=Math.abs(direction[2]!);
  let nx:number,ny:number,major:number;
  switch(face){
    case 0: major=ax;nx=direction[2]!/major;ny=direction[1]!/major;break;
    case 1: major=ax;nx=-direction[2]!/major;ny=direction[1]!/major;break;
    case 2: major=ay;nx=-direction[0]!/major;ny=-direction[2]!/major;break;
    case 3: major=ay;nx=-direction[0]!/major;ny=direction[2]!/major;break;
    case 4: major=az;nx=-direction[0]!/major;ny=direction[1]!/major;break;
    default: major=az;nx=direction[0]!/major;ny=direction[1]!/major;break;
  }
  return [nx*0.5+0.5,0.5-ny*0.5];
}
function directionForFaceUv(face:TerraPointShadowFace,u:number,v:number):TerraPointShadowVec3 {
  const forward=FACE_FORWARD[face]!,up=FACE_UP[face]!,right=normalize(cross(forward,up),'face basis');
  return [
    forward[0]+right[0]*(2*u-1)+up[0]*(1-2*v),
    forward[1]+right[1]*(2*u-1)+up[1]*(1-2*v),
    forward[2]+right[2]*(2*u-1)+up[2]*(1-2*v),
  ];
}

/** Validate selected point-node association and build six 90-degree forward-Z view projections. */
export function prepareTerraPunctualPointShadowFrame(input:TerraPointShadowFrameInput):TerraPointShadowFrame {
  const sceneGeneration=checkedU32(input.sceneGeneration,'sceneGeneration'),frameVersion=checkedU32(input.frameVersion,'frameVersion');
  checkedU32(input.lightIndex,'lightIndex');checkedU32(input.nodeIndex,'nodeIndex');
  const binding=parseGltfPunctualLights(input.document).nodeBindings[input.lightIndex];
  if(!binding||binding.nodeIndex!==input.nodeIndex||binding.light.type!=='point')
    throw new TerraPunctualPointShadowError('selected scene binding is not the requested point light node');
  const matrix=matrixFor(input);if(!matrix)throw new TerraPunctualPointShadowError('missing point light world matrix');
  finiteMatrix(matrix);
  const position:[number,number,number]=[
    f32(matrix[12]!,'point light position x'),f32(matrix[13]!,'point light position y'),f32(matrix[14]!,'point light position z'),
  ];
  const far=f32(binding.light.range??input.farPlane??100,'farPlane');
  const near=f32(input.nearPlane??Math.min(0.01,far*0.001),'nearPlane');
  if(!(near>0&&far>near)||far>1e6)throw new TerraPunctualPointShadowError('point shadow requires bounded 0 < near < far <= 1e6');
  const projection=perspective90(near,far);
  const faceViewProjections=FACE_FORWARD.map((_,index)=>Object.freeze(Array.from(
    multiply4(projection,lookAt(position,index as TerraPointShadowFace)),
  )));
  return Object.freeze({
    enabled:true,validatedForCurrentFrame:false,
    identity:Object.freeze({sceneGeneration,frameVersion,lightIndex:input.lightIndex,nodeIndex:input.nodeIndex}),
    position:Object.freeze(position) as TerraPointShadowVec3,nearPlane:near,farPlane:far,
    faceViewProjections:Object.freeze(faceViewProjections),
  });
}

/** Stale scene/frame/source or moved point transforms fail open without shadows. */
export function resolveTerraPunctualPointShadowFrame(frame:TerraPointShadowFrame,current:TerraPointShadowFrameInput):TerraPointShadowFrame {
  const disabled=(reason:string)=>Object.freeze({...frame,enabled:false,reason});
  if(!frame.enabled)return frame;
  if(frame.identity.sceneGeneration!==current.sceneGeneration||frame.identity.frameVersion!==current.frameVersion||
     frame.identity.lightIndex!==current.lightIndex||frame.identity.nodeIndex!==current.nodeIndex)
    return disabled('point shadow scene/frame/source key mismatch; render direct lighting without shadows');
  let latest:TerraPointShadowFrame;
  try{latest=prepareTerraPunctualPointShadowFrame(current);}catch(error){return disabled('point shadow source invalid: '+String(error));}
  if(frame.position.some((v,i)=>f32(v,'point position')!==latest.position[i])||
     frame.nearPlane!==latest.nearPlane||frame.farPlane!==latest.farPlane)
    return disabled('point shadow source moved or range changed; render direct lighting without shadows');
  return Object.freeze({...frame,validatedForCurrentFrame:true});
}

/** Project a world point through the deterministic major-axis face selection; strict clip bounds fail open. */
export function projectTerraPunctualPointShadow(frame:TerraPointShadowFrame,point:ArrayLike<number>):TerraPointShadowProjection|null {
  if(!frame.enabled||!frame.validatedForCurrentFrame||point===null||typeof point!=='object'||point.length!==3||
     !Number.isFinite(point[0])||!Number.isFinite(point[1])||!Number.isFinite(point[2]))return null;
  const delta=[point[0]!-frame.position[0],point[1]!-frame.position[1],point[2]!-frame.position[2]];
  const distance=Math.hypot(delta[0]!,delta[1]!,delta[2]!);
  if(!(distance>=frame.nearPlane&&distance<=frame.farPlane)||!Number.isFinite(distance))return null;
  const face=selectTerraPointShadowFace(delta),clip=transformPoint(frame.faceViewProjections[face]!,point);
  if(!(clip[3]>0)||!clip.every(Number.isFinite))return null;
  const ndc=[clip[0]/clip[3],clip[1]/clip[3],clip[2]/clip[3]];
  const uv:readonly [number,number]=[ndc[0]!*0.5+0.5,0.5-ndc[1]!*0.5];
  if(!uv.every(Number.isFinite)||uv[0]<0||uv[0]>1||uv[1]<0||uv[1]>1||ndc[2]!<0||ndc[2]!>1)return null;
  return Object.freeze({face,uv,depth:ndc[2]!,distance});
}

/** CPU direct-light oracle: only the validated selected point source receives the caller's visibility. */
export function evaluateTerraGltfPunctualPbrPointShadowDirectSum(
  lights:readonly PunctualLighting[],point:LightingVec3,normal:LightingVec3,viewDirection:LightingVec3,
  material:TerraGltfPunctualPbrMaterial,frame:TerraPointShadowFrame,
  visibilityForSelectedPoint:(lightIndex:number,point:LightingVec3)=>number,
):TerraGltfPunctualPbrRgb {
  if(frame.enabled&&frame.validatedForCurrentFrame&&(!Number.isSafeInteger(frame.identity.lightIndex)||
     frame.identity.lightIndex<0||frame.identity.lightIndex>=lights.length||lights[frame.identity.lightIndex]?.type!=='point'))
    throw new RangeError('enabled point shadow must reference one point in the ordered light list');
  const result:[number,number,number]=[0,0,0];
  for(let index=0;index<lights.length;index++){
    const contribution=evaluateGltfPunctualPbrDirectSum([lights[index]!],point,normal,viewDirection,material);
    const visible=frame.enabled&&frame.validatedForCurrentFrame&&index===frame.identity.lightIndex
      ?f32(visibilityForSelectedPoint(index,point),'point visibility'):1;
    if(visible<0||visible>1)throw new RangeError('point shadow visibility must be in [0,1]');
    for(let channel=0;channel<3;channel++)result[channel]=f32(result[channel]!+f32(contribution[channel]!*visible,'visible point contribution'),'point direct sum');
  }
  return result;
}

/** CPU oracle for bounded seamless face-remapped PCF. The sample callback returns one stored forward-Z depth. */
export function evaluateTerraPunctualPointShadowPcf(
  frame:TerraPointShadowFrame,point:ArrayLike<number>,width:number,height:number,radius:number,bias:number,
  sampleDepth:(face:TerraPointShadowFace,x:number,y:number)=>number,
):number {
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1)throw new RangeError('shadow face dimensions must be positive');
  if(!Number.isSafeInteger(radius)||radius<0||radius>TERRA_PUNCTUAL_POINT_SHADOW_MAX_PCF_RADIUS)throw new RangeError('point PCF radius must be in [0,2]');
  bias=f32(bias,'bias');if(bias<0||bias>0.1)throw new RangeError('point shadow bias must be in [0,0.1]');
  const projected=projectTerraPunctualPointShadow(frame,point);if(!projected)return 1;
  const baseX=Math.min(width-1,Math.floor(projected.uv[0]*width)),baseY=Math.min(height-1,Math.floor(projected.uv[1]*height));
  const count=(radius*2+1)**2;let sum=0;
  for(let dy=-radius;dy<=radius;dy++)for(let dx=-radius;dx<=radius;dx++){
    const u=(baseX+dx+0.5)/width,v=(baseY+dy+0.5)/height;
    const sampleDirection=directionForFaceUv(projected.face,u,v);
    const sampleFace=selectTerraPointShadowFace(sampleDirection),sampleUv=faceUv(sampleDirection,sampleFace);
    const q=normalize(sampleDirection,'PCF direction'),samplePoint=[
      frame.position[0]+q[0]*projected.distance,frame.position[1]+q[1]*projected.distance,frame.position[2]+q[2]*projected.distance,
    ];
    const tapProjection=projectTerraPunctualPointShadow(frame,samplePoint);
    if(!tapProjection){sum+=1;continue;}
    const x=Math.min(width-1,Math.max(0,Math.floor(sampleUv[0]*width)));
    const y=Math.min(height-1,Math.max(0,Math.floor(sampleUv[1]*height)));
    const stored=f32(sampleDepth(sampleFace,x,y),'stored depth');
    if(stored<0||stored>1)throw new RangeError('stored depth must be in [0,1]');
    sum+=tapProjection.depth-bias<=stored?1:0;
  }
  return sum/count;
}

export function prepareTerraPunctualPointShadowUniform(
  frame:TerraPointShadowFrame,width:number,height:number,options:{readonly radius?:number;readonly receiverBias?:number}={},
):Uint8Array<ArrayBuffer>{
  if(!frame.enabled||!frame.validatedForCurrentFrame)throw new TerraPunctualPointShadowError('point shadow must be validated for the current frame before uniform packing');
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width!==height||width>TERRA_PUNCTUAL_POINT_SHADOW_MAX_FACE_DIMENSION)
    throw new RangeError('point shadow requires a square face dimension in [1,1024]');
  const radius=options.radius??1;
  if(!Number.isSafeInteger(radius)||radius<0||radius>TERRA_PUNCTUAL_POINT_SHADOW_MAX_PCF_RADIUS)throw new RangeError('point PCF radius must be an integer in [0,2]');
  const bias=f32(options.receiverBias??0.001,'receiverBias');if(bias<0||bias>0.1)throw new RangeError('receiverBias must be in [0,0.1]');
  const data=new ArrayBuffer(TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES),floats=new Float32Array(data),words=new Uint32Array(data);
  for(let face=0;face<6;face++)floats.set(frame.faceViewProjections[face]!,face*16);
  words[96]=frame.identity.lightIndex;words[97]=radius;words[98]=frame.identity.sceneGeneration;words[99]=frame.identity.frameVersion;
  floats[100]=frame.position[0];floats[101]=frame.position[1];floats[102]=frame.position[2];floats[103]=frame.nearPlane;
  floats[104]=bias;floats[105]=1/width;floats[106]=1/height;floats[107]=frame.farPlane;
  return new Uint8Array(data);
}

export const TERRA_PUNCTUAL_POINT_SHADOW_WGSL=String.raw`
struct TerraPunctualPointShadowUniforms {
  faceViewProjections: array<mat4x4<f32>,6>,
  sourceKey: vec4<u32>,
  lightOriginAndNear: vec4<f32>,
  parameters: vec4<f32>,
}
@group(0) @binding(6) var<uniform> terraPointShadow: TerraPunctualPointShadowUniforms;
@group(3) @binding(0) var terraPointShadowDepth: texture_depth_2d_array;

fn terraPointFaceForward(face:u32)->vec3<f32>{
 switch face { case 0u:{return vec3<f32>(1,0,0);} case 1u:{return vec3<f32>(-1,0,0);}
 case 2u:{return vec3<f32>(0,1,0);} case 3u:{return vec3<f32>(0,-1,0);}
 case 4u:{return vec3<f32>(0,0,1);} default:{return vec3<f32>(0,0,-1);} }
}
fn terraPointFaceUp(face:u32)->vec3<f32>{
 switch face { case 2u:{return vec3<f32>(0,0,-1);} case 3u:{return vec3<f32>(0,0,1);}
 default:{return vec3<f32>(0,1,0);} }
}
fn terraPointFaceRight(face:u32)->vec3<f32>{return cross(terraPointFaceForward(face),terraPointFaceUp(face));}
fn terraPointSelectFace(d:vec3<f32>)->u32{
 let a=abs(d);
 if(a.x>=a.y&&a.x>=a.z){return select(1u,0u,d.x>=0.0);}
 if(a.y>=a.z){return select(3u,2u,d.y>=0.0);}
 return select(5u,4u,d.z>=0.0);
}
fn terraPointFaceUv(d:vec3<f32>,face:u32)->vec2<f32>{
 let f=terraPointFaceForward(face);let r=terraPointFaceRight(face);let u=terraPointFaceUp(face);
 let major=dot(d,f);let ndc=vec2<f32>(dot(d,r),dot(d,u))/major;
 return vec2<f32>(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
}
fn terraPointShadowDepth(face:u32,point:vec3<f32>)->f32{
 let clip=terraPointShadow.faceViewProjections[face]*vec4<f32>(point,1.0);
 if(!all(isFinite(clip))||clip.w<=0.0){return -1.0;}
 let depth=clip.z/clip.w;
 if(!isFinite(depth)||depth<0.0||depth>1.0){return -1.0;}
 return depth;
}
fn terraPointShadowVisibility(point:vec3<f32>,radius:u32,bias:f32)->f32{
 if(!all(isFinite(point))||!isFinite(bias)||bias<0.0||bias>0.1||radius>2u){return 1.0;}
 let delta=point-terraPointShadow.lightOriginAndNear.xyz;let distance=length(delta);
 if(!isFinite(distance)||distance<terraPointShadow.lightOriginAndNear.w||distance>terraPointShadow.parameters.w){return 1.0;}
 let face=terraPointSelectFace(delta);let uv=terraPointFaceUv(delta,face);
 if(!all(isFinite(uv))||any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return 1.0;}
 let dims=textureDimensions(terraPointShadowDepth);
 if(any(dims==vec2<u32>(0u))){return 1.0;}
 if(any(abs(vec2<f32>(1.0)/vec2<f32>(dims)-terraPointShadow.parameters.yz)>vec2<f32>(0.5)/vec2<f32>(dims))){return 1.0;}
 let base=vec2<i32>(min(floor(uv*vec2<f32>(dims)),vec2<f32>(dims-vec2<u32>(1u))));
 var sum=0.0;var taps=0.0;
 for(var y=-2;y<=2;y+=1){for(var x=-2;x<=2;x+=1){
  if(abs(x)>i32(radius)||abs(y)>i32(radius)){continue;}
  let tapUv=(vec2<f32>(base+vec2<i32>(x,y))+vec2<f32>(0.5))/vec2<f32>(dims);
  let tapDir=terraPointFaceForward(face)+terraPointFaceRight(face)*(2.0*tapUv.x-1.0)+terraPointFaceUp(face)*(1.0-2.0*tapUv.y);
  let tapFace=terraPointSelectFace(tapDir);let remapped=terraPointFaceUv(tapDir,tapFace);
  let tapPoint=terraPointShadow.lightOriginAndNear.xyz+normalize(tapDir)*distance;
  let reference=terraPointShadowDepth(tapFace,tapPoint);
  if(reference<0.0||!all(isFinite(remapped))||any(remapped<vec2<f32>(0.0))||any(remapped>vec2<f32>(1.0))){sum+=1.0;}
  else{
   let pixel=vec2<i32>(min(floor(remapped*vec2<f32>(dims)),vec2<f32>(dims-vec2<u32>(1u))));
   let stored=textureLoad(terraPointShadowDepth,pixel,i32(tapFace),0);
   sum+=select(0.0,1.0,reference-bias<=stored);
  }
  taps+=1.0;
 }}
 return sum/max(taps,1.0);
}
`;

export const TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL=[
  'fn terraGltfPunctualPbrDirectSumPointShadow(lightBuffer: ptr<storage, TerraGltfPunctualLightBufferData, read>,',
  ' point:vec3<f32>,normal:vec3<f32>,viewDirection:vec3<f32>,baseColor:vec3<f32>,metallic:f32,roughness:f32)->vec3<f32>{',
  ' var sum=vec3<f32>(0.0);',
  ' let bound=min(min((*lightBuffer).header.x,(*lightBuffer).header.y),min(arrayLength(&(*lightBuffer).lights),256u));',
  ' for(var lightIndex=0u;lightIndex<bound;lightIndex+=1u){',
  '  let light=(*lightBuffer).lights[lightIndex];',
  '  let contribution=terraGltfPunctualPbrOneLight(light,point,normal,viewDirection,baseColor,metallic,roughness);',
  '  if(terraPointShadow.sourceKey.x==lightIndex&&light.mode.x==1u){sum+=contribution*terraPointShadowVisibility(point,terraPointShadow.sourceKey.y,terraPointShadow.parameters.x);}',
  '  else{sum+=contribution;}',
  ' } return sum;',
  '}',
].join(String.fromCharCode(10));

/** Compose shared direct PBR with exactly one source-indexed point shadow. */
export function composeTerraGltfPunctualPbrPointShadowShader(sourceShader?:string):string {
 const nl=String.fromCharCode(10);
 let shader=composeTerraGltfPunctualPbrViewerShader(sourceShader);
 const lightBinding='@group(0) @binding(2) var<storage, read> punctualLights: TerraGltfPunctualLightBufferData;';
 if(shader.indexOf(lightBinding)<0||shader.indexOf(lightBinding,shader.indexOf(lightBinding)+lightBinding.length)>=0)throw new TerraPunctualPointShadowError('punctual-light shader binding seam is missing or ambiguous');
 shader=shader.replace(lightBinding,lightBinding+nl+'@group(0) @binding(6) var<uniform> terraPointShadow: TerraPunctualPointShadowUniforms;');
 const directStart='  let direct = terraGltfPunctualPbrDirectSum(';const at=shader.indexOf(directStart);
 if(at<0||shader.indexOf(directStart,at+directStart.length)>=0)throw new TerraPunctualPointShadowError('punctual direct-sum shader seam is missing or ambiguous');
 const close=shader.indexOf(nl+'  );',at);if(close<0)throw new TerraPunctualPointShadowError('punctual direct-sum call is incomplete');
 const end=close+(nl+'  );').length;
 const call=['  let direct = terraGltfPunctualPbrDirectSumPointShadow(','    &punctualLights, input.worldPosition, normal, viewDirection,','    baseColorLinear, metallic, roughness,','  );'].join(nl);
 shader=shader.slice(0,at)+call+shader.slice(end);
 const marker='struct ModelUniforms {';const markerAt=shader.indexOf(marker);
 if(markerAt<0||shader.indexOf(marker,markerAt+marker.length)>=0)throw new TerraPunctualPointShadowError('viewer model shader seam is missing or ambiguous');
 return shader.slice(0,markerAt)+TERRA_PUNCTUAL_POINT_SHADOW_WGSL+nl+TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL+nl+shader.slice(markerAt);
}

export function terraPunctualPointShadowAdditionalBindingEntries():{readonly sceneGroup:readonly GPUBindGroupLayoutEntry[];readonly receiverGroup:readonly GPUBindGroupLayoutEntry[]} {
 const sceneGroup:readonly GPUBindGroupLayoutEntry[]=Object.freeze([{binding:6,visibility:0x2,buffer:{type:'uniform',minBindingSize:TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES}}]);
 const receiverGroup:readonly GPUBindGroupLayoutEntry[]=Object.freeze([{binding:0,visibility:0x2,texture:{sampleType:'depth',viewDimension:'2d-array',multisampled:false}}]);
 return Object.freeze({sceneGroup,receiverGroup});
}

export interface TerraPunctualPointShadowLimits{readonly maxTextureDimension2D:number;readonly maxTextureArrayLayers:number;}
export interface TerraPunctualPointShadowTarget{
 readonly texture:GPUTexture;readonly arrayView:GPUTextureView;readonly faceViews:readonly GPUTextureView[];
 readonly faceSize:number;readonly byteLength:number;
}
export interface TerraPunctualPointShadowMap{
 readonly status:'ready'|'device-lost'|'disposed';readonly target:TerraPunctualPointShadowTarget|undefined;readonly error:unknown;
 resize(faceSize:number):Promise<void>;dispose():Promise<void>;
}
export class TerraPunctualPointShadowGpuError extends Error{constructor(message:string){super(message);this.name='TerraPunctualPointShadowGpuError';}}
function validateSize(faceSize:number,limits:TerraPunctualPointShadowLimits):number{
 if(!Number.isSafeInteger(limits.maxTextureDimension2D)||limits.maxTextureDimension2D<1||
    !Number.isSafeInteger(limits.maxTextureArrayLayers)||limits.maxTextureArrayLayers<1)
  throw new RangeError('point shadow device texture limits must be positive safe integers');
 if(!Number.isSafeInteger(faceSize)||faceSize<1||faceSize>TERRA_PUNCTUAL_POINT_SHADOW_MAX_FACE_DIMENSION||faceSize>limits.maxTextureDimension2D)
  throw new RangeError('point shadow face size must be within [1,1024] and device 2D limit');
 if(limits.maxTextureArrayLayers<TERRA_PUNCTUAL_POINT_SHADOW_FACE_COUNT)throw new RangeError('point shadow requires six texture array layers');
 const bytes=faceSize*faceSize*6*4;
 if(!Number.isSafeInteger(bytes)||bytes>TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES)throw new RangeError('point shadow cubemap exceeds the 24 MiB bound');
 return bytes;
}
interface LossCell{lost:boolean;disposed:boolean;}
function observeLoss(promise:Promise<GPUDeviceLostInfo>,cell:LossCell):void{void promise.then(()=>{cell.lost=true;},()=>{cell.lost=true;});}
export function validateTerraPunctualPointShadowFaceSize(faceSize:number,limits:TerraPunctualPointShadowLimits):number{
 return validateSize(faceSize,limits);
}

/** Own one 6-layer depth32float cubemap. Resize is transactional; returned views are borrowed. */
export async function createTerraPunctualPointShadowMap(device:GPUDevice,faceSize:number):Promise<TerraPunctualPointShadowMap>{
 if(!device?.queue||!device?.limits||!device?.lost)throw new TerraPunctualPointShadowGpuError('live GPUDevice required');
 const limits={maxTextureDimension2D:device.limits.maxTextureDimension2D,maxTextureArrayLayers:device.limits.maxTextureArrayLayers};
 validateSize(faceSize,limits);const cell:LossCell={lost:false,disposed:false};observeLoss(device.lost,cell);
 let target:TerraPunctualPointShadowTarget|undefined,pending:Promise<void>|undefined,disposePromise:Promise<void>|undefined;
 const allocate=async(size:number):Promise<TerraPunctualPointShadowTarget>=>{
  const byteLength=validateSize(size,limits);let texture:GPUTexture|undefined,operationError:unknown,pushed=0;
  try{
   device.pushErrorScope('validation');pushed++;device.pushErrorScope('out-of-memory');pushed++;
   texture=device.createTexture({label:'Terra punctual point shadow depth cube',size:{width:size,height:size,depthOrArrayLayers:6},dimension:'2d',format:DEPTH_FORMAT,usage:TEXTURE_USAGE});
  }catch(error){operationError=error;}
  const pops:Promise<GPUError|null>[]=[];
  while(pushed>0){pushed--;try{pops.push(device.popErrorScope());}catch(error){pops.push(Promise.reject(error));}}
  const settled=await Promise.allSettled(pops),errors=settled.flatMap(s=>s.status==='rejected'?[s.reason]:s.value?[s.value]:[]);
  if(operationError||errors.length||!texture||cell.lost||cell.disposed){try{texture?.destroy();}catch{};throw new TerraPunctualPointShadowGpuError('point depth-cube allocation failed'+(cell.lost?': device lost':cell.disposed?': disposed':': '+[operationError,...errors].filter(Boolean).map(String).join('; ')));}
  try{
   const arrayView=texture.createView({dimension:'2d-array',baseArrayLayer:0,arrayLayerCount:6});
   const faceViews=FACE_FORWARD.map((_,face)=>texture!.createView({dimension:'2d',baseArrayLayer:face,arrayLayerCount:1}));
   return Object.freeze({texture,arrayView,faceViews:Object.freeze(faceViews),faceSize:size,byteLength});
  }catch(error){texture.destroy();throw new TerraPunctualPointShadowGpuError('point depth cube view creation failed: '+String(error));}
 };
 target=await allocate(faceSize);
 return {
  get status(){return cell.disposed?'disposed':cell.lost?'device-lost':'ready';},
  get target(){return cell.disposed||cell.lost?undefined:target;},
  get error(){return cell.lost?new Error('device lost'):undefined;},
  resize(size:number){
   if(cell.disposed||cell.lost)return Promise.reject(new TerraPunctualPointShadowGpuError('cannot resize a lost/disposed point shadow map'));
   if(pending)return Promise.reject(new TerraPunctualPointShadowGpuError('point shadow resize already in flight'));
   pending=(async()=>{
    const candidate=await allocate(size);
    try{await device.queue.onSubmittedWorkDone();}catch(error){candidate.texture.destroy();throw new TerraPunctualPointShadowGpuError('point shadow resize fence failed: '+String(error));}
    if(cell.disposed||cell.lost){candidate.texture.destroy();throw new TerraPunctualPointShadowGpuError('point shadow target retired during resize');}
    const previous=target;target=candidate;try{previous?.texture.destroy();}catch{}
   })();
   return pending.finally(()=>{pending=undefined;});
  },
  dispose(){
   if(disposePromise)return disposePromise;
   if(cell.disposed)return Promise.resolve();
   cell.disposed=true;
   disposePromise=(async()=>{try{await pending;}catch{}try{await device.queue.onSubmittedWorkDone();}catch{}try{target?.texture.destroy();}catch{}target=undefined;})();
   return disposePromise;
  },
 };
}

/** Shared CSM-style direct shader entry when combining point and spot lighting is not desired. */
