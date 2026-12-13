/**
 * Standalone selected-scene bridge from an imported animated GLB to the bounded
 * point/spot shadow helpers. This is not wired into the viewer.
 *
 * The same ImportedGltfScene owns animation, mesh-instance transforms, and punctual
 * node transforms. Only OPAQUE triangle primitives are eligible; MASK/BLEND fail the
 * whole shadow path open to the direct-light baseline. Caster geometry remains
 * mesh-local with a per-instance Float32 world matrix. A single active depth map is
 * owned at a time, with one old+candidate replacement peak bounded by 48 MiB.
 */
import { parseGLB } from '../glb.ts';
import { parseGltfPunctualLights } from './gltf-punctual-lights.ts';
import { adaptGltfPunctualLights } from './gltf-punctual-light-adapter.ts';
import { createTerraPunctualLightSceneController, type TerraPunctualLightSceneController } from './gltf-punctual-light-scene-controller.ts';
import type { AnimatedSceneGLB } from '../gltf-static-scene.ts';
import type { StaticPrimitive } from '../gltf-static-mesh.ts';
import {
  createTerraPunctualPointShadowMap,
  prepareTerraPunctualPointShadowFrame,
  resolveTerraPunctualPointShadowFrame,
  type TerraPointShadowFrame,
  type TerraPunctualPointShadowMap,
  type TerraPunctualPointShadowTarget,
} from './gltf-punctual-point-shadow.ts';
import {
  createTerraPunctualSpotShadowMap,
  prepareTerraPunctualSpotShadowFrame,
  resolveTerraPunctualSpotShadowFrame,
  type TerraSpotShadowFrame,
  type TerraPunctualSpotShadowMap,
  type TerraPunctualSpotShadowTarget,
} from './gltf-punctual-spot-shadow.ts';
import {
  selectTerraPunctualShadow,
  TerraPunctualShadowResourceBudget,
  type TerraPunctualShadowKind,
  type TerraPunctualShadowSelection,
} from './gltf-punctual-shadow-selector.ts';
import type { TerraGltfPunctualLightGpuBuffer } from './gltf-punctual-light-gpu.ts';

export const TERRA_PUNCTUAL_SHADOW_MAX_CASTER_DRAWS = 512;
export const TERRA_PUNCTUAL_SHADOW_MAX_CASTER_VERTICES = 1_000_000;
export const TERRA_PUNCTUAL_SHADOW_MAX_CASTER_INDICES = 3_000_000;
export const TERRA_PUNCTUAL_SHADOW_MAX_CASTER_SOURCE_BYTES = 24 * 1024 * 1024;
export const TERRA_PUNCTUAL_SHADOW_DEFAULT_MAP_DIMENSION = 256;

export class TerraPunctualShadowSceneAdapterError extends Error {
  constructor(message:string){super(message);this.name='TerraPunctualShadowSceneAdapterError';}
}
export interface TerraPunctualShadowSceneAdapterOptions {
  readonly sceneIndex?:number;
  readonly maxLights?:number;
  /** One square face for point maps and one square spot map. Defaults to 256. */
  readonly mapDimension?:number;
}
export interface TerraPunctualShadowCasterDraw {
  readonly meshIndex:number;
  readonly primitiveIndex:number;
  readonly nodeIndex:number;
  /** Mesh-local source arrays are borrowed from importedScene.primitives. */
  readonly positions:Float32Array;
  readonly indices:Uint32Array;
  readonly worldMatrix:readonly number[];
  readonly materialIndex:number|null;
  /** Depth-only pipeline should use cullMode:'none' so mirrored/double-sided OPAQUE geometry agrees. */
  readonly cullMode:'none';
}
export interface TerraPunctualShadowSourceOption {
  readonly lightIndex:number;
  readonly nodeIndex:number;
  readonly kind:'point'|'spot';
  readonly name:string;
}
export type TerraPunctualShadowSceneMap =
  | {readonly kind:'point';readonly owner:TerraPunctualPointShadowMap;readonly target:TerraPunctualPointShadowTarget}
  | {readonly kind:'spot';readonly owner:TerraPunctualSpotShadowMap;readonly target:TerraPunctualSpotShadowTarget};
export interface TerraPunctualShadowSceneFrame {
  readonly mode:'shadow-ready'|'baseline';
  readonly reason?:string;
  readonly sceneGeneration:number;
  readonly frameVersion:number;
  readonly selectedLightIndex?:number;
  readonly selectedNodeIndex?:number;
  /** Exact Float32-rounded node transform used for both light camera and scene frame. */
  readonly selectedNodeWorldMatrix?:readonly number[];
  readonly selection:TerraPunctualShadowSelection;
  readonly pointFrame?:TerraPointShadowFrame;
  readonly spotFrame?:TerraSpotShadowFrame;
  readonly lights?:readonly import('../../lighting/punctual-lighting.ts').PunctualLighting[];
  readonly lightBuffer?:TerraGltfPunctualLightGpuBuffer;
  readonly casters:readonly TerraPunctualShadowCasterDraw[];
  /** Borrowed GPU target: enqueue all draws before the next async frame update or dispose. */
  readonly map?:TerraPunctualShadowSceneMap;
}
export interface TerraPunctualShadowSceneAdapter {
  readonly status:'ready'|'fallback'|'device-lost'|'disposed';
  readonly reason?:string;
  /** The single scene object shared by animation, casters and punctual-node transforms. */
  readonly importedScene?:AnimatedSceneGLB;
  /** Point/spot bindings from this selected scene only, in packed-light index order. */
  readonly sources:readonly TerraPunctualShadowSourceOption[];
  /** Current active map kind/bytes, for diagnostics only. */
  readonly activeMap:Readonly<{kind:'point'|'spot';byteLength:number}>|undefined;
  updateFrame(options:{
    readonly sceneGeneration:number;
    readonly frameVersion:number;
    readonly selectedLightIndex?:number;
    readonly selectedNodeIndex?:number;
    /** Optionally apply one core TRS clip at elapsed seconds before snapshotting both lights and casters. */
    readonly timeSeconds?:number;
    readonly animationIndex?:number;
    readonly loop?:boolean;
  }):Promise<TerraPunctualShadowSceneFrame>;
  dispose():Promise<void>;
}
type OwnedMap=
 | {readonly kind:'point';readonly owner:TerraPunctualPointShadowMap;readonly byteLength:number;readonly dimension:number}
 | {readonly kind:'spot';readonly owner:TerraPunctualSpotShadowMap;readonly byteLength:number;readonly dimension:number};

function selectedDocument(raw:unknown,scene:AnimatedSceneGLB):Record<string,unknown>{
 if(raw===null||typeof raw!=='object'||Array.isArray(raw))throw new TerraPunctualShadowSceneAdapterError('GLB JSON root must be an object');
 const doc=structuredClone(raw) as Record<string,unknown>,nodes=doc.nodes;
 if(!Array.isArray(nodes))throw new TerraPunctualShadowSceneAdapterError('GLB nodes must be an array');
 for(let index=0;index<nodes.length;index++){
  if(scene.scene.getNode(index)!==undefined)continue;
  const node=nodes[index];if(node===null||typeof node!=='object'||Array.isArray(node))continue;
  const extensions=(node as Record<string,unknown>).extensions;
  if(extensions===null||typeof extensions!=='object'||Array.isArray(extensions))continue;
  const record=extensions as Record<string,unknown>;delete record.KHR_lights_punctual;
  if(Object.keys(record).length===0)delete (node as Record<string,unknown>).extensions;
 }
 return doc;
}
function worldMatrices(scene:AnimatedSceneGLB,nodeCount:number):Array<ArrayLike<number>|undefined>{
 if(!Number.isSafeInteger(nodeCount)||nodeCount<0)throw new TerraPunctualShadowSceneAdapterError('GLB node count is invalid');
 return Array.from({length:nodeCount},(_,index)=>scene.scene.getNode(index)?.worldMatrix);
}
function checkedMatrix(value:ArrayLike<number>,nodeIndex:number):readonly number[]{
 if(value===null||typeof value!=='object'||value.length!==16)throw new TerraPunctualShadowSceneAdapterError('node '+nodeIndex+' world matrix must contain 16 components');
 const copy:number[]=[];
 for(let i=0;i<16;i++){const component=Math.fround(value[i]!);if(!Number.isFinite(value[i])||!Number.isFinite(component))throw new TerraPunctualShadowSceneAdapterError('node '+nodeIndex+' world matrix must be finite Float32');copy.push(component);}
 if(copy[3]!==0||copy[7]!==0||copy[11]!==0||copy[15]!==1)throw new TerraPunctualShadowSceneAdapterError('node '+nodeIndex+' world matrix must be affine');
 return Object.freeze(copy);
}
function prepareCasters(scene:AnimatedSceneGLB):readonly TerraPunctualShadowCasterDraw[]{
 const primitiveMap=new Map<number,StaticPrimitive[]>();
 for(const primitive of scene.primitives){
  const list=primitiveMap.get(primitive.meshIndex)??[];list.push(primitive);primitiveMap.set(primitive.meshIndex,list);
 }
 const unique=new Map<string,StaticPrimitive>();
 const draws:TerraPunctualShadowCasterDraw[]=[];
 let totalVertices=0,totalIndices=0,totalBytes=0;
 for(const instance of scene.scene.meshInstances){
  const primitives=primitiveMap.get(instance.meshIndex);
  if(!primitives?.length)throw new TerraPunctualShadowSceneAdapterError('selected mesh instance has no imported triangle primitives');
  for(const primitive of primitives){
   const material=primitive.materialIndex===undefined?undefined:scene.materials[primitive.materialIndex];
   if(primitive.materialIndex!==undefined&&!material)throw new TerraPunctualShadowSceneAdapterError('primitive material index is outside the imported material table');
   if(material&&material.alphaMode!=='OPAQUE')throw new TerraPunctualShadowSceneAdapterError('non-OPAQUE material prevents a complete shadow-caster subset');
   if(primitive.mode!==4||primitive.positions.length%3!==0||primitive.indices.length%3!==0)
    throw new TerraPunctualShadowSceneAdapterError('shadow caster must be an indexed or sequential triangle list');
   const key=primitive.meshIndex+':'+primitive.primitiveIndex;
   if(!unique.has(key)){
    unique.set(key,primitive);totalVertices+=primitive.positions.length/3;totalIndices+=primitive.indices.length;
    totalBytes+=primitive.positions.byteLength+primitive.indices.byteLength;
   }
   const matrix=checkedMatrix(instance.node.worldMatrix,instance.nodeIndex);
   draws.push(Object.freeze({
    meshIndex:primitive.meshIndex,primitiveIndex:primitive.primitiveIndex,nodeIndex:instance.nodeIndex,
    positions:primitive.positions,indices:primitive.indices,worldMatrix:matrix,
    materialIndex:primitive.materialIndex??null,cullMode:'none' as const,
   }));
   if(draws.length>TERRA_PUNCTUAL_SHADOW_MAX_CASTER_DRAWS)throw new TerraPunctualShadowSceneAdapterError('caster draw count exceeds 512');
  }
 }
 if(draws.length===0)throw new TerraPunctualShadowSceneAdapterError('selected scene has no shadow-caster geometry');
 if(totalVertices>TERRA_PUNCTUAL_SHADOW_MAX_CASTER_VERTICES||totalIndices>TERRA_PUNCTUAL_SHADOW_MAX_CASTER_INDICES||
    totalBytes>TERRA_PUNCTUAL_SHADOW_MAX_CASTER_SOURCE_BYTES)
  throw new TerraPunctualShadowSceneAdapterError('shadow-caster geometry exceeds configured vertex/index/byte caps');
 return Object.freeze(draws);
}
function baseline(
 sceneGeneration:number,frameVersion:number,reason:string,
 selection:TerraPunctualShadowSelection,
 lights?:readonly import('../../lighting/punctual-lighting.ts').PunctualLighting[],
 lightBuffer?:TerraGltfPunctualLightGpuBuffer,
):TerraPunctualShadowSceneFrame{
 return Object.freeze({mode:'baseline',reason,sceneGeneration,frameVersion,selectedLightIndex:selection.lightIndex,
  selectedNodeIndex:selection.nodeIndex,selection,lights,lightBuffer,casters:Object.freeze([])});
}
class TerraPunctualShadowSceneAdapterImpl implements TerraPunctualShadowSceneAdapter{
 private active:OwnedMap|undefined;
 private statusValue:'ready'|'fallback'|'device-lost'|'disposed';
 private reasonValue:string|undefined;
 private disposed=false;
 private updating:Promise<TerraPunctualShadowSceneFrame>|undefined;
 private disposePromise:Promise<void>|undefined;
 private lossCleanup:Promise<void>=Promise.resolve();
 private budget=new TerraPunctualShadowResourceBudget();
 private lossObserved=false;
 private readonly selectedDocument:Record<string,unknown>;
 readonly sources:readonly TerraPunctualShadowSourceOption[];
 constructor(private readonly device:GPUDevice,private readonly controller:TerraPunctualLightSceneController,
  private readonly rawDocument:unknown,private readonly options:TerraPunctualShadowSceneAdapterOptions){
  this.importedScene=controller.importedScene;
  this.selectedDocument=this.importedScene?selectedDocument(rawDocument,this.importedScene):{};
  this.sources=Object.freeze(parseGltfPunctualLights(this.selectedDocument).nodeBindings
   .map((binding,lightIndex):TerraPunctualShadowSourceOption|undefined=>{
    if(binding.light.type!=='point'&&binding.light.type!=='spot')return undefined;
    return Object.freeze({lightIndex,nodeIndex:binding.nodeIndex,kind:binding.light.type,name:binding.light.name});
   })
   .filter((source):source is TerraPunctualShadowSourceOption=>source!==undefined));
  this.statusValue=this.importedScene&&controller.status==='direct-ready'?'ready':'fallback';
  this.reasonValue=this.statusValue==='fallback'?controller.reason??'selected scene has no punctual lights':undefined;
  void device.lost.then(()=>{
   this.lossObserved=true;this.statusValue='device-lost';this.reasonValue='GPU device was lost';
   this.lossCleanup=(async()=>{try{await this.retireMap();}catch{}try{await this.controller.dispose();}catch{}})();
  },()=>{
   this.lossObserved=true;this.statusValue='device-lost';this.reasonValue='GPU device loss state is unavailable';
   this.lossCleanup=(async()=>{try{await this.retireMap();}catch{}try{await this.controller.dispose();}catch{}})();
  });
 }
 readonly importedScene?:AnimatedSceneGLB;
 get status():TerraPunctualShadowSceneAdapter['status']{
  if(this.disposed)return 'disposed';
  if(this.lossObserved||this.controller.status==='device-lost'||this.active?.owner.status==='device-lost')return 'device-lost';
  return this.statusValue;
 }
 get reason(){return this.reasonValue;}
 get activeMap():Readonly<{kind:'point'|'spot';byteLength:number}>|undefined{
  return this.active?Object.freeze({kind:this.active.kind,byteLength:this.active.byteLength}):undefined;
 }
 private async ensureMap(kind:'point'|'spot'):Promise<void>{
  const dimension=this.options.mapDimension??TERRA_PUNCTUAL_SHADOW_DEFAULT_MAP_DIMENSION;
  if(this.active?.kind===kind&&this.active.dimension===dimension&&this.active.owner.status==='ready')return;
  const bytes=kind==='point'?dimension*dimension*6*4:dimension*dimension*4;
  const reservation=this.budget.reserveReplacement(kind,bytes);
  let candidate:OwnedMap|undefined;
  try{
   if(kind==='point'){
    const owner=await createTerraPunctualPointShadowMap(this.device,dimension);
    candidate={kind,owner,byteLength:owner.target?.byteLength??bytes,dimension};
    if(!owner.target)throw new TerraPunctualShadowSceneAdapterError('point shadow target unavailable');
   }else{
    const owner=await createTerraPunctualSpotShadowMap(this.device,dimension,dimension);
    candidate={kind,owner,byteLength:dimension*dimension*4,dimension};
    if(!owner.target)throw new TerraPunctualShadowSceneAdapterError('spot shadow target unavailable');
   }
   if(this.disposed){await candidate.owner.dispose();reservation.cancel();throw new TerraPunctualShadowSceneAdapterError('scene adapter disposed during map creation');}
   const previous=this.active;
   reservation.commit();
   this.active=candidate;
   if(previous)await previous.owner.dispose();
  }catch(error){
   reservation.cancel();
   if(candidate&&candidate!==this.active)await candidate.owner.dispose();
   throw error;
  }
 }
 private async retireMap():Promise<void>{
  if(!this.active)return;
  const previous=this.active;this.active=undefined;
  // The budget helper models transactional replacement and has no retirement API.
  // Replacing the empty tracker releases the active-byte reservation after the GPU
  // owner itself has been detached from future frame results.
  this.budget=new TerraPunctualShadowResourceBudget();
  await previous.owner.dispose();
 }
 async updateFrame(options:{readonly sceneGeneration:number;readonly frameVersion:number;readonly selectedLightIndex?:number;readonly selectedNodeIndex?:number;
  readonly timeSeconds?:number;readonly animationIndex?:number;readonly loop?:boolean}):Promise<TerraPunctualShadowSceneFrame>{
  if(this.disposed)return baseline(options.sceneGeneration,options.frameVersion,'scene shadow adapter is disposed',Object.freeze({kind:'none',sceneGeneration:options.sceneGeneration,frameVersion:options.frameVersion}));
  if(this.updating)return baseline(options.sceneGeneration,options.frameVersion,'previous shadow frame update is still pending',Object.freeze({kind:'none',sceneGeneration:options.sceneGeneration,frameVersion:options.frameVersion}));
  const task=this.updateFrameInner(options);
  this.updating=task;
  try{return await task;}finally{this.updating=undefined;}
 }
 private async updateFrameInner(options:{readonly sceneGeneration:number;readonly frameVersion:number;readonly selectedLightIndex?:number;readonly selectedNodeIndex?:number;
  readonly timeSeconds?:number;readonly animationIndex?:number;readonly loop?:boolean}):Promise<TerraPunctualShadowSceneFrame>{
  if(!Number.isSafeInteger(options.sceneGeneration)||options.sceneGeneration<0||options.sceneGeneration>0xffff_ffff||
     !Number.isSafeInteger(options.frameVersion)||options.frameVersion<0||options.frameVersion>0xffff_ffff)
   return baseline(0,0,'scene/frame keys must be u32 values',Object.freeze({kind:'none',sceneGeneration:0,frameVersion:0}));
  const scene=this.importedScene;
  if(!scene||this.controller.status!=='direct-ready')return baseline(options.sceneGeneration,options.frameVersion,this.reasonValue??'imported scene unavailable',
   Object.freeze({kind:'none',sceneGeneration:options.sceneGeneration,frameVersion:options.frameVersion}));
  try{
   if(options.timeSeconds!==undefined){
    if(!Number.isFinite(options.timeSeconds)||options.timeSeconds<0)throw new TerraPunctualShadowSceneAdapterError('timeSeconds must be finite and non-negative');
    let index=options.animationIndex;
    if(index===undefined&&scene.animations.length>0)index=0;
    if(index!==undefined){
     const clip=scene.animations[index];if(!clip)throw new TerraPunctualShadowSceneAdapterError('animationIndex is outside imported scene clips');
     clip.update(options.timeSeconds,{loop:options.loop??false});
    }
   }
   const rawNodes=this.selectedDocument.nodes;
   if(!Array.isArray(rawNodes))throw new TerraPunctualShadowSceneAdapterError('GLB nodes must be an array');
   const matrices=worldMatrices(scene,rawNodes.length);
   const lights=adaptGltfPunctualLights(this.selectedDocument,matrices);
   const casterDraws=prepareCasters(scene);
   const bindingResult=parseGltfPunctualLights(this.selectedDocument);
   const binding=bindingResult.nodeBindings[options.selectedLightIndex??-1];
   let pointFrame:TerraPointShadowFrame|undefined,spotFrame:TerraSpotShadowFrame|undefined;
   if(binding?.light.type==='point'&&options.selectedNodeIndex!==undefined){
    const input={document:this.selectedDocument,worldMatrices:matrices,sceneGeneration:options.sceneGeneration,
     frameVersion:options.frameVersion,lightIndex:options.selectedLightIndex!,nodeIndex:options.selectedNodeIndex};
    pointFrame=resolveTerraPunctualPointShadowFrame(prepareTerraPunctualPointShadowFrame(input),input);
   }else if(binding?.light.type==='spot'&&options.selectedNodeIndex!==undefined){
    const input={document:this.selectedDocument,worldMatrices:matrices,sceneGeneration:options.sceneGeneration,
     frameVersion:options.frameVersion,lightIndex:options.selectedLightIndex!,nodeIndex:options.selectedNodeIndex};
    spotFrame=resolveTerraPunctualSpotShadowFrame(prepareTerraPunctualSpotShadowFrame(input),input);
   }
   const selection=selectTerraPunctualShadow({
    lights,selectedLightIndex:options.selectedLightIndex,selectedNodeIndex:options.selectedNodeIndex,
    sceneGeneration:options.sceneGeneration,frameVersion:options.frameVersion,pointFrame,spotFrame,
   });
   const lightFrame=this.controller.updateFrame({directLightingEligible:true});
   if(lightFrame.mode!=='punctual-direct'||!lightFrame.lights)
    throw new TerraPunctualShadowSceneAdapterError(lightFrame.reason??'current punctual light-buffer frame is unavailable');
   if(selection.kind==='none') {
    await this.retireMap();
    this.statusValue='fallback';
    this.reasonValue=selection.reason??'selected source is not shadow eligible';
    return baseline(options.sceneGeneration,options.frameVersion,this.reasonValue,
     selection,lights,lightFrame.lights);
   }
   await this.ensureMap(selection.kind);
   if(this.disposed||this.active?.owner.status!=='ready')throw new TerraPunctualShadowSceneAdapterError('shadow map became unavailable before frame publication');
   const map=this.active.kind==='point'
    ?Object.freeze({kind:'point' as const,owner:this.active.owner,target:this.active.owner.target!})
    :Object.freeze({kind:'spot' as const,owner:this.active.owner,target:this.active.owner.target!});
   this.statusValue='ready';
   this.reasonValue=undefined;
   const selectedNodeWorldMatrix=checkedMatrix(matrices[selection.nodeIndex!]!,selection.nodeIndex!);
   return Object.freeze({
    mode:'shadow-ready',sceneGeneration:options.sceneGeneration,frameVersion:options.frameVersion,
    selectedLightIndex:selection.lightIndex,selectedNodeIndex:selection.nodeIndex,selectedNodeWorldMatrix,
    selection,pointFrame,spotFrame,lights,lightBuffer:lightFrame.lights,casters:casterDraws,map,
   });
  }catch(error){
   const reason=error instanceof Error?error.message:String(error);
   this.statusValue=this.lossObserved?'device-lost':'fallback';
   this.reasonValue=reason;
   try{await this.retireMap();}catch{}
   return baseline(options.sceneGeneration,options.frameVersion,reason,
    Object.freeze({kind:'none',sceneGeneration:options.sceneGeneration,frameVersion:options.frameVersion,reason}),
    undefined,undefined);
  }
 }
 dispose():Promise<void>{
  if(this.disposePromise)return this.disposePromise;
  this.disposed=true;
  this.disposePromise=(async()=>{try{await this.updating;}catch{}try{await this.lossCleanup;}catch{}try{await this.retireMap();}catch{}await this.controller.dispose();})();
  return this.disposePromise;
 }
}

const TERRA_PUNCTUAL_SHADOW_MAX_INPUT_BYTES = 32 * 1024 * 1024;
const TERRA_PUNCTUAL_SHADOW_MAX_DECODED_ACCESSOR_BYTES = 24 * 1024 * 1024;

function snapshotShadowGlbInput(input: ArrayBuffer | Uint8Array): Uint8Array<ArrayBuffer> {
 const typedArrayPrototype = Object.getPrototypeOf(Uint8Array.prototype) as object;
 const typedBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;
 const typedOffset = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'byteOffset')?.get;
 const typedLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'byteLength')?.get;
 let sourceBuffer: ArrayBuffer;
 let sourceOffset = 0;
 let sourceLength: number;
 try {
  if (input instanceof ArrayBuffer) {
   sourceBuffer = input;
   sourceLength = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength')!.get!.call(input) as number;
  } else if (input instanceof Uint8Array && typedBuffer && typedOffset && typedLength) {
   sourceBuffer = typedBuffer.call(input) as ArrayBuffer;
   sourceOffset = typedOffset.call(input) as number;
   sourceLength = typedLength.call(input) as number;
  } else {
   throw new TerraPunctualShadowSceneAdapterError('GLB input must be an ArrayBuffer or Uint8Array');
  }
 } catch {
  throw new TerraPunctualShadowSceneAdapterError('GLB input must use a non-shared, attached ArrayBuffer');
 }
 if (!(sourceBuffer instanceof ArrayBuffer) || !Number.isSafeInteger(sourceLength) || sourceLength < 20 ||
     sourceLength > TERRA_PUNCTUAL_SHADOW_MAX_INPUT_BYTES) {
  throw new TerraPunctualShadowSceneAdapterError('GLB input exceeds the 32 MiB preflight limit or is invalid');
 }
 const copy = new Uint8Array(new ArrayBuffer(sourceLength));
 copy.set(new Uint8Array(sourceBuffer, sourceOffset, sourceLength));
 return copy;
}

function preflightDecodedAccessorBytes(document: unknown): number {
 if (document === null || typeof document !== 'object' || Array.isArray(document)) {
  throw new TerraPunctualShadowSceneAdapterError('GLB JSON root must be an object');
 }
 const root = document as Record<string, unknown>;
 const bufferViews = root.bufferViews;
 let binaryViewBytes = 0;
 if (bufferViews !== undefined) {
  if (!Array.isArray(bufferViews)) throw new TerraPunctualShadowSceneAdapterError('GLB bufferViews must be an array');
  for (const rawView of bufferViews) {
   if (rawView === null || typeof rawView !== 'object' || Array.isArray(rawView)) {
    throw new TerraPunctualShadowSceneAdapterError('GLB bufferView descriptor is invalid');
   }
   const length = (rawView as Record<string, unknown>).byteLength;
   if (!Number.isSafeInteger(length) || (length as number) < 0) {
    throw new TerraPunctualShadowSceneAdapterError('GLB bufferView byteLength is invalid');
   }
   binaryViewBytes += length as number;
   if (!Number.isSafeInteger(binaryViewBytes) || binaryViewBytes > TERRA_PUNCTUAL_SHADOW_MAX_DECODED_ACCESSOR_BYTES) {
    throw new TerraPunctualShadowSceneAdapterError('GLB bufferView aggregate exceeds the 24 MiB shadow import preflight limit');
   }
  }
 }
 const accessors = root.accessors;
 if (accessors === undefined) return binaryViewBytes;
 if (!Array.isArray(accessors)) throw new TerraPunctualShadowSceneAdapterError('GLB accessors must be an array');
 const componentBytes = new Map<number, number>([[5120,1],[5121,1],[5122,2],[5123,2],[5125,4],[5126,4]]);
 const rowsByType = new Map<string, readonly [number, number]>([
  ['SCALAR',[1,1]],['VEC2',[2,1]],['VEC3',[3,1]],['VEC4',[4,1]],
  ['MAT2',[2,2]],['MAT3',[3,3]],['MAT4',[4,4]],
 ]);
 let decodedBytes = 0;
 const add = (value: number) => {
  decodedBytes += value;
  if (!Number.isSafeInteger(decodedBytes) || decodedBytes + binaryViewBytes > TERRA_PUNCTUAL_SHADOW_MAX_DECODED_ACCESSOR_BYTES) {
   throw new TerraPunctualShadowSceneAdapterError('GLB decoded accessor aggregate exceeds the 24 MiB shadow import preflight limit');
  }
 };
 for (const rawAccessor of accessors) {
  if (rawAccessor === null || typeof rawAccessor !== 'object' || Array.isArray(rawAccessor)) {
   throw new TerraPunctualShadowSceneAdapterError('GLB accessor descriptor is invalid');
  }
  const accessor = rawAccessor as Record<string, unknown>;
  const count = accessor.count;
  const type = accessor.type;
  const componentType = accessor.componentType;
  const shape = typeof type === 'string' ? rowsByType.get(type) : undefined;
  const scalarBytes = typeof componentType === 'number' ? componentBytes.get(componentType) : undefined;
  if (!Number.isSafeInteger(count) || (count as number) < 0 || !shape || scalarBytes === undefined) {
   throw new TerraPunctualShadowSceneAdapterError('GLB accessor count/type/componentType is invalid for bounded preflight');
  }
  const [columns, rows] = shape;
  const elementBytes = columns === 1
   ? rows * scalarBytes
   : columns * Math.ceil(rows * scalarBytes / 4) * 4;
  add((count as number) * elementBytes);
  const sparse = accessor.sparse;
  if (sparse !== undefined) {
   if (sparse === null || typeof sparse !== 'object' || Array.isArray(sparse)) {
    throw new TerraPunctualShadowSceneAdapterError('GLB sparse accessor descriptor is invalid');
   }
   const sparseCount = (sparse as Record<string, unknown>).count;
   if (!Number.isSafeInteger(sparseCount) || (sparseCount as number) < 0 || (sparseCount as number) > (count as number)) {
    throw new TerraPunctualShadowSceneAdapterError('GLB sparse accessor count is invalid');
   }
   add((sparseCount as number) * elementBytes);
  }
 }
 return binaryViewBytes + decodedBytes;
}

/** Parse one GLB and bind one same-scene animation/light/mesh owner plus bounded point/spot map ownership. */
export async function createTerraPunctualShadowSceneAdapter(device:GPUDevice,bytes:ArrayBuffer|Uint8Array,
 options:TerraPunctualShadowSceneAdapterOptions={}):Promise<TerraPunctualShadowSceneAdapter>{
 const dimension=options.mapDimension??TERRA_PUNCTUAL_SHADOW_DEFAULT_MAP_DIMENSION;
 if(!Number.isSafeInteger(dimension)||dimension<1||dimension>1024)throw new RangeError('mapDimension must be in [1,1024]');
 if(!device?.lost||!device.queue||!device.limits)throw new RangeError('a live GPUDevice is required');
 const ownedBytes=snapshotShadowGlbInput(bytes);
 const parsed=parseGLB(ownedBytes);
 preflightDecodedAccessorBytes(parsed.json);
 const controller=await createTerraPunctualLightSceneController(device,ownedBytes,{sceneIndex:options.sceneIndex,maxLights:options.maxLights});
 return new TerraPunctualShadowSceneAdapterImpl(device,controller,parsed.json,{...options,mapDimension:dimension});
}
