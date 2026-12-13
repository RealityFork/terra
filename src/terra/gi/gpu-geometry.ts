import {buildBVH} from './geometry.ts';
import type {Vec2,Vec3,WorldTriangle} from './types.ts';

export interface GpuAlphaMask {
 layer:number;uv0:Vec2;uv1:Vec2;uv2:Vec2;cutoff:number;factor:number;vertexAlpha:Vec3;
}
export interface GpuGiTriangle extends WorldTriangle {materialId:number;gpuAlpha?:GpuAlphaMask;gpuUv?:readonly [Vec2,Vec2,Vec2];}
export interface PackedGiBvh {nodes:ArrayBuffer;triangles:ArrayBuffer;nodeCount:number;triangleCount:number;maxDepth:number;}
const f32=(v:number)=>{const n=Math.fround(v);if(!Number.isFinite(n)||Math.abs(n)>1e20)throw new RangeError('GPU geometry exceeds finite f32 bounds');return n;};
/** Flatten SAH BVH into 32-byte nodes and 112-byte triangle records. A
 * CPU-only alpha callback is not silently lost: a GPU mask must accompany it.
 * Mask textures are supplied separately as a same-sized texture array. */
export function packGiBvh(input:readonly GpuGiTriangle[]):PackedGiBvh {
 if(!input.length)throw new RangeError('GPU BVH requires geometry');
 const triangles=input.map(t=>{
  if(!Number.isSafeInteger(t.materialId)||t.materialId<0||t.materialId>0xffffffff||t.id>0xffffffff)
   throw new RangeError('invalid GPU material or triangle ID');
  if(t.alphaMask&&!t.gpuAlpha)throw new Error('alpha callback has no GPU mask representation');
  const a=t.gpuAlpha;
  if(t.gpuUv&&(t.gpuUv.length!==3||t.gpuUv.some(uv=>uv.length!==2||!uv.every(Number.isFinite))))throw new RangeError('invalid GPU material UV');
  if(a&&t.gpuUv&&[a.uv0,a.uv1,a.uv2].some((uv,i)=>uv.some((v,k)=>v!==t.gpuUv![i]![k])))
   throw new Error('alpha and material UV sets must match');
  if(a&&(!Number.isSafeInteger(a.layer)||a.layer<0||a.layer>0x7fffffff||
   ![...a.uv0,...a.uv1,...a.uv2,a.cutoff,a.factor,...a.vertexAlpha].every(Number.isFinite)||
   a.cutoff<0||a.cutoff>1||a.factor<0||a.factor>1||a.vertexAlpha.some(x=>x<0||x>1)))
   throw new RangeError('invalid GPU alpha mask');
  return {...t,p0:t.p0.map(f32) as unknown as Vec3,p1:t.p1.map(f32) as unknown as Vec3,p2:t.p2.map(f32) as unknown as Vec3};
 });
 const bvh=buildBVH(triangles,{bins:16,maxLeafTriangles:4});
 type Node=NonNullable<typeof bvh.root>;
 const nodes:Node[]=[],ordered:GpuGiTriangle[]=[];let maxDepth=0;
 const ids=new Map<GpuGiTriangle,{start:number;count:number}>();
 function flatten(n:Node,depth:number):number {
  maxDepth=Math.max(maxDepth,depth);if(depth>62)throw RangeError('GPU BVH exceeds traversal stack depth');
  const index=nodes.length;nodes.push(n);
  if(n.triangles){
   const start=ordered.length;for(const t of n.triangles)ordered.push(t as GpuGiTriangle);
   ids.set(n.triangles[0] as GpuGiTriangle,{start,count:n.triangles.length});
  }else{
   if(!n.left||!n.right)throw Error('invalid BVH node');flatten(n.left,depth+1);flatten(n.right,depth+1);
  }
  return index;
 }
 if(!bvh.root)throw Error('empty BVH');flatten(bvh.root,0);
 if(nodes.length>=0x80000000||ordered.length>=0x80000000)throw RangeError('GPU BVH too large');
 const nodeIndex=new Map(nodes.map((n,i)=>[n,i])),nodeData=new ArrayBuffer(nodes.length*32),nv=new DataView(nodeData);
 for(let i=0;i<nodes.length;i++){
  const n=nodes[i]!,o=i*32;for(let k=0;k<3;k++){nv.setFloat32(o+4*k,n.box.min[k]!,true);nv.setFloat32(o+16+4*k,n.box.max[k]!,true);}
  if(n.triangles){const item=ids.get(n.triangles[0] as GpuGiTriangle)!;nv.setUint32(o+12,(item.start|0x80000000)>>>0,true);nv.setUint32(o+28,item.count,true);}
  else{nv.setUint32(o+12,nodeIndex.get(n.left!)!,true);nv.setUint32(o+28,nodeIndex.get(n.right!)!,true);}
 }
 const data=new ArrayBuffer(ordered.length*112),view=new DataView(data);
 for(let i=0;i<ordered.length;i++){
  const t=ordered[i]!,offset=i*112,mask=t.gpuAlpha,uv=t.gpuUv;
  const values=[...t.p0,0,...t.p1,0,...t.p2,0,...(uv?.[0]??mask?.uv0??[0,0]),...(uv?.[1]??mask?.uv1??[0,0]),
   ...(uv?.[2]??mask?.uv2??[0,0]),mask?.cutoff??0,mask?.factor??1,...(mask?.vertexAlpha??[1,1,1]),0];
  for(let j=0;j<values.length;j++)view.setFloat32(offset+j*4,f32(values[j]!),true);
  view.setUint32(offset+96,t.id,true);view.setUint32(offset+100,t.materialId,true);
  view.setUint32(offset+104,mask?1:0,true);view.setUint32(offset+108,mask?.layer??0,true);
 }
 return {nodes:nodeData,triangles:data,nodeCount:nodes.length,triangleCount:ordered.length,maxDepth};
}
