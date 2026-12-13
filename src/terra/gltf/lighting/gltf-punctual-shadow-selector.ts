/**
 * Shared fail-open selector for the standalone glTF point/spot shadow paths.
 *
 * Exactly one imported point or spot source can cast a punctual shadow in a frame.
 * The selected shader variant uses a type-specific depth binding (spot group 3,
 * binding 0; point group 3, binding 1) and matching scene uniform binding.
 * The other light contributions remain unshadowed. A stale, disabled, mismatched,
 * directional, or ambiguous selection resolves to direct lighting without shadows.
 *
 * Resource policy: one active shadow map at a time, at most 24 MiB active bytes.
 * A replacement may temporarily retain old + candidate maps, capped at 48 MiB.
 * This module selects and validates resources; it does not allocate them.
 */
import {
  evaluateGltfPunctualPbrDirectSum,
  type TerraGltfPunctualPbrMaterial,
  type TerraGltfPunctualPbrRgb,
} from './gltf-punctual-pbr.ts';
import type { LightingVec3, PunctualLighting } from '../../lighting/punctual-lighting.ts';
import {
  composeTerraGltfPunctualPbrPointShadowShader,
  TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES,
  TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL,
  TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES,
  terraPunctualPointShadowAdditionalBindingEntries,
  type TerraPointShadowFrame,
} from './gltf-punctual-point-shadow.ts';
import {
  composeTerraGltfPunctualPbrSpotShadowShader,
  TERRA_PUNCTUAL_SPOT_SHADOW_MAX_BYTES,
  TERRA_PUNCTUAL_SPOT_SHADOW_PBR_WGSL,
  TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES,
  terraPunctualSpotShadowAdditionalBindingEntries,
  type TerraSpotShadowFrame,
} from './gltf-punctual-spot-shadow.ts';

export const TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_MAPS = 1;
export const TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_BYTES = TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES;
export const TERRA_PUNCTUAL_SHADOW_MAX_REPLACEMENT_PEAK_BYTES = 2 * TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES;

export type TerraPunctualShadowKind = 'none' | 'point' | 'spot';
export interface TerraPunctualShadowSelectionInput {
  readonly lights: readonly PunctualLighting[];
  readonly selectedLightIndex?: number;
  readonly selectedNodeIndex?: number;
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  readonly pointFrame?: TerraPointShadowFrame;
  readonly spotFrame?: TerraSpotShadowFrame;
}
export interface TerraPunctualShadowSelection {
  readonly kind: TerraPunctualShadowKind;
  readonly lightIndex?: number;
  readonly nodeIndex?: number;
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  readonly pointFrame?: TerraPointShadowFrame;
  readonly spotFrame?: TerraSpotShadowFrame;
  readonly reason?: string;
}
export class TerraPunctualShadowSelectionError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraPunctualShadowSelectionError'; }
}
function keyMatches(
  identity: { readonly lightIndex:number; readonly nodeIndex:number; readonly sceneGeneration:number; readonly frameVersion:number },
  input: TerraPunctualShadowSelectionInput,
  index: number,
): boolean {
  return identity.lightIndex === index && identity.nodeIndex === input.selectedNodeIndex &&
    identity.sceneGeneration === input.sceneGeneration &&
    identity.frameVersion === input.frameVersion;
}
/** Select one selected-scene point/spot shadow. Every invalid case fails open to direct-only. */
export function selectTerraPunctualShadow(input: TerraPunctualShadowSelectionInput): TerraPunctualShadowSelection {
  if (!input || !Array.isArray(input.lights) || !Number.isSafeInteger(input.sceneGeneration) ||
      input.sceneGeneration < 0 || input.sceneGeneration > 0xffff_ffff ||
      !Number.isSafeInteger(input.frameVersion) || input.frameVersion < 0 || input.frameVersion > 0xffff_ffff) {
    throw new RangeError('punctual shadow selection requires lights and u32 scene/frame keys');
  }
  const index = input.selectedLightIndex;
  if (index === undefined) return Object.freeze({
    kind:'none', sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
    reason:'no punctual shadow source selected',
  });
  if (!Number.isSafeInteger(index) || index < 0 || index >= input.lights.length) return Object.freeze({
    kind:'none', sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
    reason:'selected light index is outside the current ordered light buffer',
  });
  const selected = input.lights[index]!;
  if (selected.type === 'point') {
    const frame = input.pointFrame;
    if (!frame?.enabled || !frame.validatedForCurrentFrame || !keyMatches(frame.identity,input,index)) return Object.freeze({
      kind:'none', sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
      reason:'point shadow frame is missing, stale, disabled, or mismatched',
    });
    return Object.freeze({
      kind:'point', lightIndex:index, nodeIndex:input.selectedNodeIndex, sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
      pointFrame:frame,
    });
  }
  if (selected.type === 'spot') {
    const frame = input.spotFrame;
    if (!frame?.enabled || !frame.validatedForCurrentFrame || !keyMatches(frame.identity,input,index)) return Object.freeze({
      kind:'none', sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
      reason:'spot shadow frame is missing, stale, disabled, or mismatched',
    });
    return Object.freeze({
      kind:'spot', lightIndex:index, nodeIndex:input.selectedNodeIndex, sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
      spotFrame:frame,
    });
  }
  return Object.freeze({
    kind:'none', sceneGeneration:input.sceneGeneration, frameVersion:input.frameVersion,
    reason:'only a selected point or spot light can use these shadow paths',
  });
}

export type TerraPunctualShadowVisibility = (kind:'point'|'spot',lightIndex:number,point:LightingVec3)=>number;
/** CPU oracle: only the one selected, current source receives the shadow visibility factor. */
export function evaluateTerraGltfPunctualPbrSelectedShadowDirectSum(
  lights:readonly PunctualLighting[],point:LightingVec3,normal:LightingVec3,viewDirection:LightingVec3,
  material:TerraGltfPunctualPbrMaterial,selection:TerraPunctualShadowSelection,
  visibilityForSelected:TerraPunctualShadowVisibility,
):TerraGltfPunctualPbrRgb {
  let selectedIndex:number|undefined;
  if(selection.kind==='point'){
    const frame=selection.pointFrame;
    if(frame?.enabled&&frame.validatedForCurrentFrame&&frame.identity.lightIndex===selection.lightIndex&&
       frame.identity.nodeIndex===selection.nodeIndex&&frame.identity.sceneGeneration===selection.sceneGeneration&&frame.identity.frameVersion===selection.frameVersion&&
       Number.isSafeInteger(selection.lightIndex)&&selection.lightIndex!>=0&&selection.lightIndex!<lights.length&&
       lights[selection.lightIndex!]!.type==='point')selectedIndex=selection.lightIndex;
  }else if(selection.kind==='spot'){
    const frame=selection.spotFrame;
    if(frame?.enabled&&frame.validatedForCurrentFrame&&frame.identity.lightIndex===selection.lightIndex&&
       frame.identity.nodeIndex===selection.nodeIndex&&frame.identity.sceneGeneration===selection.sceneGeneration&&frame.identity.frameVersion===selection.frameVersion&&
       Number.isSafeInteger(selection.lightIndex)&&selection.lightIndex!>=0&&selection.lightIndex!<lights.length&&
       lights[selection.lightIndex!]!.type==='spot')selectedIndex=selection.lightIndex;
  }
  const result:[number,number,number]=[0,0,0];
  for(let i=0;i<lights.length;i++){
    const contribution=evaluateGltfPunctualPbrDirectSum([lights[i]!],point,normal,viewDirection,material);
    const selected=selectedIndex!==undefined&&i===selectedIndex;
    const visibility=selected?visibilityForSelected(selection.kind as 'point'|'spot',i,point):1;
    if(!Number.isFinite(visibility)||visibility<0||visibility>1)throw new RangeError('selected shadow visibility must be in [0,1]');
    for(let c=0;c<3;c++)result[c]=Math.fround(result[c]!+Math.fround(contribution[c]!*visibility));
  }
  return result;
}

export interface TerraPunctualShadowShaderVariant {
  readonly kind:'point'|'spot';
  readonly shader:string;
  readonly sceneGroup:readonly GPUBindGroupLayoutEntry[];
  readonly receiverGroup:readonly GPUBindGroupLayoutEntry[];
  readonly uniformBytes:number;
}
/** Compose the type-selected PBR path; the depth maps keep distinct binding numbers. */
export function composeTerraGltfPunctualPbrSelectedShadowShader(
  kind:'point'|'spot',sourceShader?:string,
):TerraPunctualShadowShaderVariant {
  if(kind==='point'){
    const oldPointBinding='@group(3) @binding(0) var terraPointShadowDepth: texture_depth_2d_array;';
    let shader=composeTerraGltfPunctualPbrPointShadowShader(sourceShader);
    if(shader.indexOf(oldPointBinding)<0)
      throw new TerraPunctualShadowSelectionError('point depth binding seam is missing');
    shader=shader.replace(oldPointBinding,'@group(3) @binding(1) var terraPointShadowDepth: texture_depth_2d_array;');
    const entries=terraPunctualPointShadowAdditionalBindingEntries();
    const sceneGroup=Object.freeze(entries.sceneGroup.map(e=>Object.freeze({...e})));
    const receiverGroup=Object.freeze(entries.receiverGroup.map(e=>Object.freeze({...e,binding:1})));
    return Object.freeze({kind,shader,sceneGroup,receiverGroup,uniformBytes:TERRA_PUNCTUAL_POINT_SHADOW_UNIFORM_BYTES});
  }
  const shader=composeTerraGltfPunctualPbrSpotShadowShader(sourceShader);
  const entries=terraPunctualSpotShadowAdditionalBindingEntries();
  return Object.freeze({
    kind,shader,
    sceneGroup:Object.freeze(entries.sceneGroup.map(e=>Object.freeze({...e}))),
    receiverGroup:Object.freeze(entries.receiverGroup.map(e=>Object.freeze({...e}))),
    uniformBytes:TERRA_PUNCTUAL_SPOT_SHADOW_UNIFORM_BYTES,
  });
}
/** Complete descriptor view useful to callers constructing either selected layout. */
export function terraPunctualShadowSelectorBindingEntries():{
 readonly sceneGroup:readonly GPUBindGroupLayoutEntry[];
 readonly receiverGroup:readonly GPUBindGroupLayoutEntry[];
}{
 const point=terraPunctualPointShadowAdditionalBindingEntries(),spot=terraPunctualSpotShadowAdditionalBindingEntries();
 const sceneGroup=Object.freeze([...spot.sceneGroup,...point.sceneGroup].map(e=>Object.freeze({...e})));
 const receiverGroup=Object.freeze([
  ...spot.receiverGroup.map(e=>Object.freeze({...e,binding:0})),
  ...point.receiverGroup.map(e=>Object.freeze({...e,binding:1})),
 ]);
 return Object.freeze({sceneGroup,receiverGroup});
}

export interface TerraPunctualShadowMapReservation {
 readonly kind:'point'|'spot';
 readonly byteLength:number;
 readonly commit:()=>{readonly kind:'point'|'spot';readonly byteLength:number}|undefined;
 readonly cancel:()=>void;
}
/** Tracks one active source map and one transactional replacement candidate. It never owns GPU textures. */
export class TerraPunctualShadowResourceBudget {
 private activeValue:{readonly kind:'point'|'spot';readonly byteLength:number}|undefined;
 private pendingValue:{readonly token:symbol;readonly kind:'point'|'spot';readonly byteLength:number}|undefined;
 get active():{readonly kind:'point'|'spot';readonly byteLength:number}|undefined{return this.activeValue;}
 get residentMapCount():number{return Number(this.activeValue!==undefined)+Number(this.pendingValue!==undefined);}
 get residentBytes():number{return (this.activeValue?.byteLength??0)+(this.pendingValue?.byteLength??0);}
 reserveReplacement(kind:'point'|'spot',byteLength:number):TerraPunctualShadowMapReservation{
  if(this.pendingValue)throw new TerraPunctualShadowSelectionError('a shadow-map replacement is already reserved');
  validateTerraPunctualShadowMapBudget(
   this.activeValue?.kind,this.activeValue?.byteLength??0,kind,byteLength,
  );
  const token=Symbol('punctual shadow map candidate');
  const candidate=Object.freeze({token,kind,byteLength});
  this.pendingValue=candidate;
  let settled=false;
  const commit=()=>{
   if(settled||this.pendingValue?.token!==token)throw new TerraPunctualShadowSelectionError('shadow-map reservation is no longer current');
   settled=true;
   const previous=this.activeValue;
   this.activeValue=Object.freeze({kind,byteLength});
   this.pendingValue=undefined;
   return previous;
  };
  const cancel=()=>{
   if(settled)return;
   settled=true;
   if(this.pendingValue?.token===token)this.pendingValue=undefined;
  };
  return Object.freeze({kind,byteLength,commit,cancel});
 }
}

/** Validate one active map plus an optional replacement candidate; byte counts are owned map bytes. */
export function validateTerraPunctualShadowMapBudget(activeKind:'point'|'spot'|undefined,activeBytes:number,
  candidateKind:'point'|'spot'|undefined,candidateBytes:number):{readonly residentMaps:number;readonly peakBytes:number}{
 const activeLimit=activeKind==='spot'?TERRA_PUNCTUAL_SPOT_SHADOW_MAX_BYTES:TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES;
 const candidateLimit=candidateKind==='spot'?TERRA_PUNCTUAL_SPOT_SHADOW_MAX_BYTES:TERRA_PUNCTUAL_POINT_SHADOW_MAX_BYTES;
 if(activeKind===undefined?activeBytes!==0:(!Number.isSafeInteger(activeBytes)||activeBytes<1||activeBytes>activeLimit))
  throw new RangeError('active punctual shadow map byte size is invalid');
 if(candidateKind===undefined?candidateBytes!==0:(!Number.isSafeInteger(candidateBytes)||candidateBytes<1||candidateBytes>candidateLimit))
  throw new RangeError('candidate punctual shadow map byte size is invalid');
 const residentMaps=Number(activeKind!==undefined)+Number(candidateKind!==undefined);
 if(residentMaps>TERRA_PUNCTUAL_SHADOW_MAX_ACTIVE_MAPS+1)throw new RangeError('too many active/candidate punctual shadow maps');
 const peakBytes=activeBytes+candidateBytes;
 if(peakBytes>TERRA_PUNCTUAL_SHADOW_MAX_REPLACEMENT_PEAK_BYTES)
  throw new RangeError('punctual shadow replacement peak exceeds 48 MiB');
 return Object.freeze({residentMaps,peakBytes});
}

/** Shared layer snippets for integrations which build a common shader around the selected variant. */
export const TERRA_PUNCTUAL_SHADOW_SELECTOR_WGSL = Object.freeze({
 pointDirectSum:TERRA_PUNCTUAL_POINT_SHADOW_PBR_WGSL,
 spotDirectSum:TERRA_PUNCTUAL_SPOT_SHADOW_PBR_WGSL,
});
