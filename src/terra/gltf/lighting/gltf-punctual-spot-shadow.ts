/**
 * Bounded standalone shadow map support for one imported KHR_lights_punctual spot.
 *
 * The selected source is keyed by selected-scene node binding, scene generation and
 * frame version. A stale/mismatched map must be disabled by
 * resolveTerraPunctualSpotShadowFrame; callers then render all punctual contributions
 * unshadowed. Point-light shadows are not supported. This is not viewer integration
 * and has no performance claim.
 *
 * Perspective camera convention: right-handed, local -Z forward, WebGPU forward-Z
 * depth (near=0, far=1). The full glTF outer-cone angle is preserved for any map
 * aspect ratio by widening the frustum along the longer map axis. An omitted glTF
 * range uses caller farPlane (default 100). Each depth map is capped at 16 MiB; a
 * transactional resize may temporarily hold old and candidate maps (up to 32 MiB).
 */
import { parseGltfPunctualLights } from './gltf-punctual-lights.ts';
import { transformPunctualLightNode } from '../../lighting/punctual-light-transform.ts';
import { evaluateGltfPunctualPbrDirectSum, type TerraGltfPunctualPbrMaterial, type TerraGltfPunctualPbrRgb } from './gltf-punctual-pbr.ts';
import { composeTerraGltfPunctualPbrViewerShader } from './gltf-punctual-pbr-renderer.ts';
import type { LightingVec3, PunctualLighting } from '../../lighting/punctual-lighting.ts';

export const TERRA_PUNCTUAL_SPOT_SHADOW_MAX_DIMENSION = 2048;
export const TERRA_PUNCTUAL_SPOT_SHADOW_MAX_BYTES = 16 * 1024 * 1024;
export const TERRA_PUNCTUAL_SPOT_SHADOW_MAX_PCF_RADIUS = 2;
export const TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES = 96;
const DEPTH_FORMAT: GPUTextureFormat = 'depth32float';
const TEXTURE_USAGE = 0x10 | 0x04; // RENDER_ATTACHMENT | TEXTURE_BINDING; avoid browser-global evaluation in Node.

export type TerraSpotShadowVec3 = readonly [number, number, number];
export interface TerraSpotShadowIdentity {
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  /** Index into parseGltfPunctualLights(document).nodeBindings / packed light list. */
  readonly lightIndex: number;
  readonly nodeIndex: number;
}
export interface TerraSpotShadowFrame {
  readonly enabled: boolean;
  /** True only after resolveTerraPunctualSpotShadowFrame matched this frame to current scene/source data. */
  readonly validatedForCurrentFrame: boolean;
  readonly identity: TerraSpotShadowIdentity;
  readonly position: TerraSpotShadowVec3;
  readonly emissionDirection: TerraSpotShadowVec3;
  readonly outerConeAngle: number;
  readonly nearPlane: number;
  readonly farPlane: number;
  readonly aspectRatio: number;
  /** Column-major light clip transform; local -Z is forward and depth is [0,1]. */
  readonly lightViewProjection: Float32Array;
  readonly reason?: string;
}
export interface TerraSpotShadowFrameInput extends TerraSpotShadowIdentity {
  readonly document: unknown;
  readonly worldMatrices: ReadonlyMap<number, ArrayLike<number>> | readonly (ArrayLike<number> | undefined)[];
  readonly nearPlane?: number;
  /** Used only when the glTF spot has no range. Defaults to 100 metres. */
  readonly farPlane?: number;
  /** Shadow-map width / height; defaults to 1. */
  readonly aspectRatio?: number;
}
export class TerraPunctualSpotShadowError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraPunctualSpotShadowError'; }
}
function checkedU32(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) throw new RangeError(label + ' must be a u32');
  return value;
}
function f32(value: number, label: string): number {
  const result = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(result)) throw new RangeError(label + ' must be finite Float32');
  return result;
}
function nodeMatrix(input: TerraSpotShadowFrameInput, nodeIndex: number): ArrayLike<number> | undefined {
  const matrices = input.worldMatrices;
  if (Array.isArray(matrices)) return matrices[nodeIndex];
  return (matrices as ReadonlyMap<number, ArrayLike<number>>).get(nodeIndex);
}
function dot(a: TerraSpotShadowVec3, b: TerraSpotShadowVec3): number { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function normalize(value: TerraSpotShadowVec3, label: string): TerraSpotShadowVec3 {
  const scale = Math.max(Math.abs(value[0]), Math.abs(value[1]), Math.abs(value[2]));
  if (!(scale > 0) || !Number.isFinite(scale)) throw new TerraPunctualSpotShadowError(label + ' must be nonzero and finite');
  const sx=value[0]/scale, sy=value[1]/scale, sz=value[2]/scale, length=Math.hypot(sx,sy,sz);
  return [f32(sx/length,label+' x'),f32(sy/length,label+' y'),f32(sz/length,label+' z')];
}
function identity3(): TerraSpotShadowVec3 { return [0, 1, 0]; }
function multiply4(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const out = new Float32Array(16);
  for (let column=0; column<4; column++) for (let row=0; row<4; row++) {
    let sum=0;
    for (let k=0; k<4; k++) sum += a[k*4+row]! * b[column*4+k]!;
    out[column*4+row] = f32(sum, 'lightViewProjection');
  }
  return out;
}
function lookAt(position: TerraSpotShadowVec3, direction: TerraSpotShadowVec3): Float32Array {
  const up: TerraSpotShadowVec3 = Math.abs(direction[1]) > 0.98 ? [0,0,1] : identity3();
  const right = normalize([
    direction[1]*up[2]-direction[2]*up[1],
    direction[2]*up[0]-direction[0]*up[2],
    direction[0]*up[1]-direction[1]*up[0],
  ], 'spot camera right');
  const cameraUp = normalize([
    right[1]*direction[2]-right[2]*direction[1],
    right[2]*direction[0]-right[0]*direction[2],
    right[0]*direction[1]-right[1]*direction[0],
  ], 'spot camera up');
  return new Float32Array([
    right[0], cameraUp[0], -direction[0], 0,
    right[1], cameraUp[1], -direction[1], 0,
    right[2], cameraUp[2], -direction[2], 0,
    -dot(right,position), -dot(cameraUp,position), dot(direction,position), 1,
  ]);
}
function perspective(fovY: number, aspectRatio: number, near: number, far: number): Float32Array {
  // Expand the wider FOV on portrait maps so the circular glTF spot cone remains fully inside the frustum.
  const f=Math.min(1,aspectRatio)/Math.tan(fovY*0.5), a=far/(near-far), b=(near*far)/(near-far);
  if (!Number.isFinite(f) || f<=0 || !Number.isFinite(aspectRatio) || aspectRatio<=0) throw new TerraPunctualSpotShadowError('spot perspective is not finite');
  return new Float32Array([f/aspectRatio,0,0,0, 0,f,0,0, 0,0,a,-1, 0,0,b,0]);
}
function same3(a: TerraSpotShadowVec3, b: TerraSpotShadowVec3): boolean {
  return f32(a[0],'source position')===f32(b[0],'current position') &&
    f32(a[1],'source position')===f32(b[1],'current position') &&
    f32(a[2],'source position')===f32(b[2],'current position');
}

/** Build a light camera only from one spot node binding in the selected GLB scene. */
export function prepareTerraPunctualSpotShadowFrame(input: TerraSpotShadowFrameInput): TerraSpotShadowFrame {
  const sceneGeneration=checkedU32(input.sceneGeneration,'sceneGeneration');
  const frameVersion=checkedU32(input.frameVersion,'frameVersion');
  checkedU32(input.lightIndex,'lightIndex'); checkedU32(input.nodeIndex,'nodeIndex');
  const parsed=parseGltfPunctualLights(input.document);
  const binding=parsed.nodeBindings[input.lightIndex];
  if (!binding || binding.nodeIndex!==input.nodeIndex || binding.light.type!=='spot' || !binding.light.spot) {
    throw new TerraPunctualSpotShadowError('selected scene binding is not the requested spot light node');
  }
  const matrix=nodeMatrix(input,input.nodeIndex);
  if (!matrix) throw new TerraPunctualSpotShadowError('missing selected spot world matrix');
  let transformed;
  try { transformed=transformPunctualLightNode(matrix); }
  catch (error) { throw new TerraPunctualSpotShadowError('unsupported spot transform: '+String(error)); }
  const position=transformed.position.map((v,i)=>f32(v,'spot position '+i)) as unknown as TerraSpotShadowVec3;
  const emissionDirection=normalize(transformed.direction,'spot direction');
  const outerConeAngle=f32(binding.light.spot.outerConeAngle,'outerConeAngle');
  const far=f32(binding.light.range ?? input.farPlane ?? 100,'farPlane');
  const near=f32(input.nearPlane ?? Math.max(0.01,far*0.001),'nearPlane');
  if (!(outerConeAngle>0 && outerConeAngle<Math.PI/2) || !(near>0 && far>near) || far>1e6) {
    throw new TerraPunctualSpotShadowError('spot shadow requires 0 < outerCone < pi/2 and bounded 0 < near < far <= 1e6');
  }
  const view=lookAt(position,emissionDirection);
  const aspectRatio=f32(input.aspectRatio??1,'aspectRatio');
  if(aspectRatio<0.125||aspectRatio>8)throw new TerraPunctualSpotShadowError('spot shadow aspectRatio must be in [0.125, 8]');
  const projection=perspective(outerConeAngle*2,aspectRatio,near,far);
  return Object.freeze({
    enabled:true,
    validatedForCurrentFrame:false,
    identity:Object.freeze({sceneGeneration,frameVersion,lightIndex:input.lightIndex,nodeIndex:input.nodeIndex}),
    position:Object.freeze(position) as TerraSpotShadowVec3,
    emissionDirection:Object.freeze(emissionDirection) as TerraSpotShadowVec3,
    outerConeAngle,nearPlane:near,farPlane:far,aspectRatio,
    lightViewProjection:multiply4(projection,view),
  });
}

/**
 * Revalidate a prepared frame against the current selected-scene light list.
 * Any stale or unsupported state disables only shadowing; all direct lights stay visible.
 */
export function resolveTerraPunctualSpotShadowFrame(
  frame: TerraSpotShadowFrame,
  current: TerraSpotShadowFrameInput,
): TerraSpotShadowFrame {
  const disabled=(reason:string):TerraSpotShadowFrame=>Object.freeze({...frame,enabled:false,reason});
  if (!frame.enabled) return frame;
  if (frame.identity.sceneGeneration!==current.sceneGeneration || frame.identity.frameVersion!==current.frameVersion ||
      frame.identity.lightIndex!==current.lightIndex || frame.identity.nodeIndex!==current.nodeIndex) {
    return disabled('spot shadow scene/frame/source key mismatch; render direct lighting without shadows');
  }
  let latest: TerraSpotShadowFrame;
  try { latest=prepareTerraPunctualSpotShadowFrame(current); }
  catch (error) { return disabled('spot shadow source is no longer valid: '+String(error)); }
  if (!same3(frame.position,latest.position) || !same3(frame.emissionDirection,latest.emissionDirection) ||
      frame.outerConeAngle!==latest.outerConeAngle || frame.nearPlane!==latest.nearPlane || frame.farPlane!==latest.farPlane || frame.aspectRatio!==latest.aspectRatio) {
    return disabled('spot shadow transform or cone changed; render direct lighting without shadows');
  }
  return Object.freeze({...frame,validatedForCurrentFrame:true});
}

/** Project world-space position to WebGPU texture UV/depth; outside/behind returns null. */
export function projectTerraSpotShadowPoint(frame: TerraSpotShadowFrame, point: TerraSpotShadowVec3): readonly [number,number,number] | null {
  if (!frame.enabled || point.length!==3 || !point.every(Number.isFinite)) return null;
  const m=frame.lightViewProjection, x=point[0],y=point[1],z=point[2];
  const cx=m[0]!*x+m[4]!*y+m[8]!*z+m[12]!, cy=m[1]!*x+m[5]!*y+m[9]!*z+m[13]!;
  const cz=m[2]!*x+m[6]!*y+m[10]!*z+m[14]!, cw=m[3]!*x+m[7]!*y+m[11]!*z+m[15]!;
  if (!(cw>0) || ![cx,cy,cz,cw].every(Number.isFinite)) return null;
  const nx=cx/cw, ny=cy/cw, depth=cz/cw, u=nx*0.5+0.5, v=0.5-ny*0.5;
  if (![u,v,depth].every(Number.isFinite) || u<0 || u>1 || v<0 || v>1 || depth<0 || depth>1) return null;
  return [u,v,depth];
}

/** CPU comparison oracle for one depth tap; PCF aggregation stays in shader. */
export function evaluateTerraSpotShadowDepthTap(referenceDepth:number, storedDepth:number, bias:number):number {
  const ref=f32(referenceDepth,'referenceDepth'), stored=f32(storedDepth,'storedDepth'), safeBias=f32(bias,'bias');
  if (ref<0||ref>1||stored<0||stored>1||safeBias<0||safeBias>0.1) throw new RangeError('depth and bias must be in [0,1], bias <= 0.1');
  return ref-safeBias<=stored?1:0;
}

/** Bounded 3x3/5x5 manual depth-compare PCF; textureLoad permits use in compute and fragment stages. Radius is restricted to 0..2. */
export const TERRA_PUNCTUAL_SPOT_SHADOW_WGSL = String.raw`
struct TerraPunctualSpotShadowUniforms {
  lightViewProjection: mat4x4<f32>,
  sourceKey: vec4<u32>,
  receiverBias: f32,
  padding: f32,
  texelSize: vec2<f32>,
}
@group(0) @binding(5) var<uniform> terraSpotShadow: TerraPunctualSpotShadowUniforms;
@group(3) @binding(0) var terraSpotShadowDepth: texture_depth_2d;
fn terraSpotShadowVisibility(clip: vec4<f32>, texelSize: vec2<f32>, bias: f32, radius: u32) -> f32 {
  let finiteLimit = 3.4028234663852886e38;
  if (!all(abs(clip) <= vec4<f32>(finiteLimit)) || !all(abs(texelSize) <= vec2<f32>(finiteLimit)) ||
      !(bias >= 0.0 && bias <= 0.1) || clip.w <= 0.0 || radius > 2u || any(texelSize <= vec2<f32>(0.0))) { return 1.0; }
  let ndc=clip.xyz/clip.w;
  let uv=vec2<f32>(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  if (!all(uv >= vec2<f32>(0.0)) || !all(uv <= vec2<f32>(1.0)) || !(ndc.z >= 0.0 && ndc.z <= 1.0)) { return 1.0; }
  let dimensions=textureDimensions(terraSpotShadowDepth);
  if (any(dimensions==vec2<u32>(0u))) { return 1.0; }
  let actualTexel=vec2<f32>(1.0)/vec2<f32>(dimensions);
  if (any(abs(actualTexel-texelSize)>actualTexel*0.5)) { return 1.0; }
  let base=vec2<i32>(min(floor(uv*vec2<f32>(dimensions)),vec2<f32>(dimensions-vec2<u32>(1u))));
  var visible=0.0;
  var taps=0.0;
  for (var y=-2; y<=2; y+=1) {
    for (var x=-2; x<=2; x+=1) {
      if (abs(x)>i32(radius) || abs(y)>i32(radius)) { continue; }
      let samplePixel=base+vec2<i32>(x,y);
      if (any(samplePixel<vec2<i32>(0)) || any(samplePixel>=vec2<i32>(dimensions))) { visible+=1.0; }
      else { let stored=textureLoad(terraSpotShadowDepth,samplePixel,0); visible+=select(0.0,1.0,ndc.z-bias<=stored); }
      taps+=1.0;
    }
  }
  return visible/max(taps,1.0);
}
`;

export function evaluateTerraGltfPunctualPbrSpotShadowDirectSum(
  lights: readonly PunctualLighting[], point: LightingVec3, normal: LightingVec3, viewDirection: LightingVec3,
  material: TerraGltfPunctualPbrMaterial, frame: TerraSpotShadowFrame,
  visibilityForSelectedSpot: (lightIndex:number, point:LightingVec3)=>number,
): TerraGltfPunctualPbrRgb {
  if(frame.enabled && frame.validatedForCurrentFrame && (!Number.isSafeInteger(frame.identity.lightIndex) || frame.identity.lightIndex<0 ||
      frame.identity.lightIndex>=lights.length || lights[frame.identity.lightIndex]?.type!=='spot'))
    throw new RangeError('enabled spot shadow must reference one spot in the ordered light list');
  const result:[number,number,number]=[0,0,0];
  for(let index=0;index<lights.length;index++){
    const contribution=evaluateGltfPunctualPbrDirectSum([lights[index]!],point,normal,viewDirection,material);
    const visible=frame.enabled && frame.validatedForCurrentFrame && index===frame.identity.lightIndex ? f32(visibilityForSelectedSpot(index,point),'spot visibility') : 1;
    if(visible<0 || visible>1) throw new RangeError('spot visibility must be in [0,1]');
    for(let channel=0;channel<3;channel++) result[channel]=f32(result[channel]!+f32(contribution[channel]!*visible,'visible contribution'),'spot direct sum');
  }
  return result;
}

export function prepareTerraPunctualSpotShadowUniform(frame:TerraSpotShadowFrame,width:number,height:number,options:{readonly radius?:number;readonly receiverBias?:number}={}):Uint8Array<ArrayBuffer>{
  if(!frame.enabled||!frame.validatedForCurrentFrame)throw new TerraPunctualSpotShadowError('spot shadow must be valid for the current scene/frame before uniform packing');
  const radius=options.radius??1;
  if(!Number.isSafeInteger(radius)||radius<0||radius>TERRA_PUNCTUAL_SPOT_SHADOW_MAX_PCF_RADIUS)throw new RangeError('spot PCF radius must be an integer in [0, 2]');
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1)throw new RangeError('shadow dimensions must be positive integers');
  if(Math.abs(frame.aspectRatio-width/height)>1e-6*Math.max(1,frame.aspectRatio))throw new RangeError('spot camera aspect ratio must match depth map dimensions');
  const bias=f32(options.receiverBias??0.001,'receiverBias');
  if(bias<0||bias>0.1)throw new RangeError('receiverBias must be in [0, 0.1]');
  const buffer=new ArrayBuffer(TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES);
  const floats=new Float32Array(buffer),words=new Uint32Array(buffer);
  floats.set(frame.lightViewProjection,0); words[16]=frame.identity.lightIndex; words[17]=radius;
  words[18]=frame.identity.sceneGeneration; words[19]=frame.identity.frameVersion;
  floats[20]=bias; floats[22]=1/width; floats[23]=1/height;
  return new Uint8Array(buffer);
}

export const TERRA_PUNCTUAL_SPOT_SHADOW_PBR_WGSL = [
  'fn terraGltfPunctualPbrDirectSumSpotShadow(lightBuffer: ptr<storage, TerraGltfPunctualLightBufferData, read>,',
  '  point: vec3<f32>, normal: vec3<f32>, viewDirection: vec3<f32>, baseColor: vec3<f32>, metallic: f32, roughness: f32) -> vec3<f32> {',
  '  var sum=vec3<f32>(0.0);',
  '  let bound=min(min((*lightBuffer).header.x,(*lightBuffer).header.y),min(arrayLength(&(*lightBuffer).lights),256u));',
  '  for(var lightIndex=0u;lightIndex<bound;lightIndex+=1u) {',
  '    let light=(*lightBuffer).lights[lightIndex];',
  '    let contribution=terraGltfPunctualPbrOneLight(light,point,normal,viewDirection,baseColor,metallic,roughness);',
  '    if(terraSpotShadow.sourceKey.x!=0xffffffffu && terraSpotShadow.sourceKey.x==lightIndex && light.mode.x==2u) {',
  '      let clip=terraSpotShadow.lightViewProjection*vec4<f32>(point,1.0);',
  '      sum+=contribution*terraSpotShadowVisibility(clip,terraSpotShadow.texelSize,terraSpotShadow.receiverBias,terraSpotShadow.sourceKey.y);',
  '    } else { sum+=contribution; }',
  '  }',
  '  return sum;',
  '}',
].join(String.fromCharCode(10));

/** Compose production direct PBR with one source-indexed spot shadow; caller must CPU-validate scene/frame before binding. */
export function composeTerraGltfPunctualPbrSpotShadowShader(sourceShader?:string):string {
  const nl=String.fromCharCode(10);
  let shader=composeTerraGltfPunctualPbrViewerShader(sourceShader);
  const lightBinding='@group(0) @binding(2) var<storage, read> punctualLights: TerraGltfPunctualLightBufferData;';
  if(shader.indexOf(lightBinding)<0||shader.indexOf(lightBinding,shader.indexOf(lightBinding)+lightBinding.length)>=0)throw new TerraPunctualSpotShadowError('punctual-light shader binding seam is missing or ambiguous');
  shader=shader.replace(lightBinding,lightBinding+nl+'@group(0) @binding(5) var<uniform> terraSpotShadow: TerraPunctualSpotShadowUniforms;');
  const directStart='  let direct = terraGltfPunctualPbrDirectSum('; const at=shader.indexOf(directStart);
  if(at<0||shader.indexOf(directStart,at+directStart.length)>=0)throw new TerraPunctualSpotShadowError('punctual direct-sum shader seam is missing or ambiguous');
  const close=shader.indexOf(nl+'  );',at); if(close<0)throw new TerraPunctualSpotShadowError('punctual direct-sum shader call is incomplete');
  const end=close+(nl+'  );').length;
  const call=['  let direct = terraGltfPunctualPbrDirectSumSpotShadow(','    &punctualLights, input.worldPosition, normal, viewDirection,','    baseColorLinear, metallic, roughness,','  );'].join(nl);
  shader=shader.slice(0,at)+call+shader.slice(end);
  const marker='struct ModelUniforms {'; const markerAt=shader.indexOf(marker);
  if(markerAt<0||shader.indexOf(marker,markerAt+marker.length)>=0)throw new TerraPunctualSpotShadowError('viewer model shader seam is missing or ambiguous');
  shader=shader.slice(0,markerAt)+TERRA_PUNCTUAL_SPOT_SHADOW_WGSL+nl+TERRA_PUNCTUAL_SPOT_SHADOW_PBR_WGSL+nl+shader.slice(markerAt);
  return shader;
}

export function terraPunctualSpotShadowAdditionalBindingEntries():{readonly sceneGroup:readonly GPUBindGroupLayoutEntry[];readonly receiverGroup:readonly GPUBindGroupLayoutEntry[]}{
 const sceneGroup:readonly GPUBindGroupLayoutEntry[]=Object.freeze([
  {binding:5,visibility:0x2,buffer:{type:'uniform',minBindingSize:TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES}},
 ]);
 const receiverGroup:readonly GPUBindGroupLayoutEntry[]=Object.freeze([
  {binding:0,visibility:0x2,texture:{sampleType:'depth',viewDimension:'2d'}},
 ]);
 return Object.freeze({sceneGroup,receiverGroup});
}

export interface TerraPunctualSpotShadowLimits {
  readonly maxTextureDimension2D:number;
  readonly maxTextureArrayLayers:number;
}
export interface TerraPunctualSpotShadowTarget {
  readonly texture:GPUTexture;
  readonly view:GPUTextureView;
  readonly width:number;
  readonly height:number;
}
export interface TerraPunctualSpotShadowMap {
  readonly status:'ready'|'device-lost'|'disposed';
  readonly error:unknown;
  readonly target:TerraPunctualSpotShadowTarget|undefined;
  resize(width:number,height:number):Promise<void>;
  dispose():Promise<void>;
}
export class TerraPunctualSpotShadowGpuError extends Error {
  constructor(message:string){super(message);this.name='TerraPunctualSpotShadowGpuError';}
}
function validateSize(width:number,height:number,limits:TerraPunctualSpotShadowLimits):number {
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||
     width>TERRA_PUNCTUAL_SPOT_SHADOW_MAX_DIMENSION||height>TERRA_PUNCTUAL_SPOT_SHADOW_MAX_DIMENSION||
     width>limits.maxTextureDimension2D||height>limits.maxTextureDimension2D) {
    throw new RangeError('spot shadow dimensions exceed the 2048/device texture-dimension limit');
  }
  const bytes=width*height*4;
  if(!Number.isSafeInteger(bytes)||bytes>TERRA_PUNCTUAL_SPOT_SHADOW_MAX_BYTES) {
    throw new RangeError('spot shadow depth map exceeds the 16 MiB bound');
  }
  return bytes;
}
interface LossCell{lost:boolean;disposed:boolean;}
function observeLoss(promise:Promise<GPUDeviceLostInfo>,cell:LossCell):void {
  void promise.then(()=>{cell.lost=true;},()=>{cell.lost=true;});
}
export function validateTerraPunctualSpotShadowMapSize(width:number,height:number,limits:TerraPunctualSpotShadowLimits):number {
  return validateSize(width,height,limits);
}

/**
 * Own one bounded depth32float spot map. Resize is transactional, concurrent resize
 * is rejected, old targets are fenced before retirement, and dispose waits for pending
 * work. The returned target is borrowed; callers must enqueue draws before resize/dispose.
 */
export async function createTerraPunctualSpotShadowMap(
  device:GPUDevice,width:number,height:number,
):Promise<TerraPunctualSpotShadowMap>{
  if(!device?.queue||!device?.limits||!device?.lost) throw new TerraPunctualSpotShadowGpuError('live GPUDevice required');
  const limits={maxTextureDimension2D:device.limits.maxTextureDimension2D,maxTextureArrayLayers:device.limits.maxTextureArrayLayers};
  validateSize(width,height,limits);
  const cell:LossCell={lost:false,disposed:false}; observeLoss(device.lost,cell);
  let target:TerraPunctualSpotShadowTarget|undefined;
  let pending:Promise<void>|undefined, disposePromise:Promise<void>|undefined;
  const allocate=async(w:number,h:number):Promise<TerraPunctualSpotShadowTarget>=>{
    validateSize(w,h,limits);
    let texture:GPUTexture|undefined, operationError:unknown;
    let pushed=0;
    try{
      device.pushErrorScope('validation');pushed++;
      device.pushErrorScope('out-of-memory');pushed++;
      texture=device.createTexture({label:'Terra punctual spot depth map',size:{width:w,height:h,depthOrArrayLayers:1},
        format:DEPTH_FORMAT,usage:TEXTURE_USAGE});
    }catch(error){operationError=error;}
    const pops:Promise<GPUError|null>[]=[];
    while(pushed>0){pushed--;try{pops.push(device.popErrorScope());}catch(error){pops.push(Promise.reject(error));}}
    const settled=await Promise.allSettled(pops);
    const errors=settled.flatMap(s=>s.status==='rejected'?[s.reason]:s.value?[s.value]:[]);
    if(operationError||errors.length||!texture||cell.lost||cell.disposed){
      try{texture?.destroy();}catch{/* rollback */}
      throw new TerraPunctualSpotShadowGpuError('spot map allocation failed'+(cell.lost?': device lost':cell.disposed?': disposed':': '+[operationError,...errors].filter(Boolean).map(String).join('; ')));
    }
    let view:GPUTextureView|undefined;
    try{view=texture.createView({label:'Terra punctual spot depth view',dimension:'2d'});}
    catch(error){texture.destroy();throw new TerraPunctualSpotShadowGpuError('spot depth view creation failed: '+String(error));}
    return Object.freeze({texture,view,width:w,height:h});
  };
  try{target=await allocate(width,height);}
  catch(error){throw error;}
  return {
    get status(){return cell.disposed?'disposed':cell.lost?'device-lost':'ready';},
    get error(){return cell.lost?new Error('device lost'):undefined;},
    get target(){return cell.lost||cell.disposed?undefined:target;},
    resize(w:number,h:number){
      if(cell.disposed||cell.lost)return Promise.reject(new TerraPunctualSpotShadowGpuError('cannot resize a lost/disposed spot shadow map'));
      if(pending)return Promise.reject(new TerraPunctualSpotShadowGpuError('spot shadow resize already in flight'));
      pending=(async()=>{
        const candidate=await allocate(w,h);
        try{await device.queue.onSubmittedWorkDone();}catch(error){candidate.texture.destroy();throw new TerraPunctualSpotShadowGpuError('spot map resize fence failed: '+String(error));}
        if(cell.disposed||cell.lost){candidate.texture.destroy();throw new TerraPunctualSpotShadowGpuError('spot map retired during resize');}
        const previous=target;target=candidate;
        try{previous?.texture.destroy();}catch{/* cleanup */}
      })();
      return pending.finally(()=>{pending=undefined;});
    },
    dispose(){
      if(disposePromise)return disposePromise;
      if(cell.disposed)return Promise.resolve();
      cell.disposed=true;
      disposePromise=(async()=>{
        try{await pending;}catch{/* candidate rolled back */}
        try{await device.queue.onSubmittedWorkDone();}catch{/* release after loss */}
        try{target?.texture.destroy();}catch{/* cleanup */}
        target=undefined;
      })();
      return disposePromise;
    },
  };
}
