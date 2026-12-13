import type {StaticSceneGLB} from '../../gltf/gltf-static-scene.ts';
import type {StaticAttribute} from '../../gltf/gltf-static-mesh.ts';
import {Node} from '../../scene/scene-graph.ts';

/** Inventory only the known typed payload in a trusted, immutable static parser
 * result. This is NOT a complete scene CPU bound: raw GLB/BIN, JSON and strings,
 * JS objects, material descriptor/extension state, decoded images, staging and
 * any renderer-owned extras require independent conservative reservations.
 * Node owns two distinct Float32 4x4 arrays (../../scene/scene-graph.ts / math.ts); getters
 * return copies and are deliberately not called here. */
export function collectWorldGiStaticTypedInventory(scene:StaticSceneGLB,options:{
 readonly maxPrimitives:number;readonly maxNodes:number;readonly maxMaterials:number;readonly maxAttributes:number;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;
}):Readonly<{sourceIdentity:StaticSceneGLB;buffers:readonly ArrayBuffer[];typedBytes:number;nodeMatrixBytes:number;logicalBytes:number}>{
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!scene||!options||!Array.isArray(scene.primitives)||!Array.isArray(scene.materials)||!scene.scene||
    !Array.isArray(scene.scene.nodes)||!Array.isArray(scene.scene.meshInstances)||!Array.isArray(scene.scene.roots)||
    !safe(options.maxPrimitives,65536)||!safe(options.maxNodes,65536)||!safe(options.maxMaterials,65536)||
    !safe(options.maxAttributes,262144)||!safe(options.maxBytes,0x7fffffff)||typeof options.isCurrent!=='function'||
    scene.primitives.length>options.maxPrimitives||scene.scene.nodes.length>options.maxNodes||scene.materials.length>options.maxMaterials)
  throw Error('invalid static typed inventory limits');
 const keys=(value:object,allowed:readonly string[])=>Object.keys(value).every(key=>allowed.includes(key));
 if(!keys(scene,['scene','primitives','materials']))throw Error('unsupported static scene payload');
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 const buffers:ArrayBuffer[]=[],seen=new Set<ArrayBuffer>();let typedBytes=0,attributes=0;
 const add=(view:ArrayBufferView)=>{
  const buffer=view.buffer;
  if(!(buffer instanceof ArrayBuffer)||(buffer as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('typed inventory requires fixed unshared buffers');
  try{new Uint8Array(buffer,0,0);}catch{throw Error('typed inventory buffer detached');}
  if(!seen.has(buffer)){typedBytes+=buffer.byteLength;if(!safe(typedBytes,options.maxBytes))throw Error('static typed inventory budget exceeded');seen.add(buffer);buffers.push(buffer);}
 };
 for(const primitive of scene.primitives){
  if(!primitive||!keys(primitive,['meshIndex','primitiveIndex','name','mode','positions','normals','indices','attributes','materialIndex'])||
     !(primitive.positions instanceof Float32Array)||!(primitive.indices instanceof Uint32Array)||
     (primitive.normals!==null&&!(primitive.normals instanceof Float32Array))||!primitive.attributes||typeof primitive.attributes!=='object'||Array.isArray(primitive.attributes))
   throw Error('unsupported static primitive payload');
  add(primitive.positions);add(primitive.indices);if(primitive.normals)add(primitive.normals);
  for(const value of Object.values(primitive.attributes)){
   const attribute=value as StaticAttribute;
   if(++attributes>options.maxAttributes||!attribute||!keys(attribute,['values','count','componentsPerElement','componentType','normalized'])||
      !(attribute.values instanceof Float64Array))throw Error('unsupported static attribute payload');
   add(attribute.values);
  }
 }
 for(const material of scene.materials){
  if(!material||!keys(material,['name','textureInfos','baseColorFactor','metallicFactor','roughnessFactor','emissiveFactor','emissiveStrength','alphaMode','alphaCutoff','doubleSided'])||
     !(material.baseColorFactor instanceof Float32Array)||!(material.emissiveFactor instanceof Float32Array))
   throw Error('unsupported static material payload');
  add(material.baseColorFactor);add(material.emissiveFactor);
 }
 const nodes=new Set<Node>();
 for(const node of scene.scene.nodes){if(!node||Object.getPrototypeOf(node)!==Node.prototype||nodes.has(node))throw Error('unsupported static scene node');nodes.add(node);}
 for(const root of scene.scene.roots)if(!nodes.has(root))throw Error('static scene root outside node inventory');
 for(const instance of scene.scene.meshInstances)if(!instance||!nodes.has(instance.node))throw Error('static mesh instance outside node inventory');
 const nodeMatrixBytes=nodes.size*2*16*4,logicalBytes=typedBytes+nodeMatrixBytes;
 if(!safe(logicalBytes,options.maxBytes))throw Error('static typed inventory budget exceeded');
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 return Object.freeze({sourceIdentity:scene,buffers:Object.freeze(buffers),typedBytes,nodeMatrixBytes,logicalBytes});
}
