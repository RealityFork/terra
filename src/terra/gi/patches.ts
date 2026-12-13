import type {Patch,QuadNode,Vec2,Vec3} from './types.ts';

function activeDepths(node:QuadNode):number[]{
 if(!node.active)return [];
 return node.children?node.children.flatMap(activeDepths):[node.depth];
}
/** Group quadtree subtrees whose leaf depth spread is at most one. baseLevel
 * is global to the domain; each patch retains the full domain mip chain. */
export function buildPatches(domainId:number,root:QuadNode,atlasSize=1024):Patch[]{
 if(!Number.isSafeInteger(domainId)||domainId<0||!Number.isSafeInteger(atlasSize)||atlasSize<5)throw new RangeError('invalid patch configuration');
 const patches:Patch[]=[];let firstMip=0;
 function visit(node:QuadNode){
  if(!node.active)return;
  const depths=activeDepths(node);if(!depths.length)return;
  const minDepth=Math.min(...depths),maxDepth=Math.max(...depths),baseLevel=maxDepth+1;
  if(!Number.isInteger(node.depth)||node.depth<0||baseLevel>24||node.minUV[0]<0||node.minUV[1]<0||
   node.maxUV[0]>1||node.maxUV[1]>1||node.minUV[0]>=node.maxUV[0]||node.minUV[1]>=node.maxUV[1])
   throw new RangeError('invalid quadtree bounds/depth');
  const r=2**baseLevel,w=Math.ceil(node.maxUV[0]*r)-Math.floor(node.minUV[0]*r),h=Math.ceil(node.maxUV[1]*r)-Math.floor(node.minUV[1]*r);
  if(maxDepth-minDepth<=1&&w+4<=atlasSize&&h+4<=atlasSize){
   const mipCount=baseLevel+1;
   patches.push({domainId,minUV:node.minUV,maxUV:node.maxUV,baseLevel,firstMip,mipCount});firstMip+=mipCount;return;
  }
  if(!node.children)throw new RangeError('quadtree leaf patch does not fit atlas');
  for(const child of node.children)visit(child);
 }
 visit(root);return patches;
}
export type Vec4=readonly [number,number,number,number];
export interface RenderVertex {position:Vec3;normal:Vec3;tangent:Vec4;materialUV:Vec2;domainUV:Vec2;}
export interface PatchVertex extends RenderVertex {patchId:number;barycentric:Vec3;}
type ClipVertex={uv:Vec2;bary:Vec3};
function clip(poly:ClipVertex[],axis:0|1,bound:number,greater:boolean):ClipVertex[]{
 const result:ClipVertex[]=[];if(!poly.length)return result;
 const inside=(p:ClipVertex)=>greater?p.uv[axis]>=bound:p.uv[axis]<=bound;
 let a=poly[poly.length-1]!,aIn=inside(a);
 for(const b of poly){
  const bIn=inside(b);
  if(aIn!==bIn){
   const t=(bound-a.uv[axis])/(b.uv[axis]-a.uv[axis]);
   result.push({uv:[a.uv[0]+(b.uv[0]-a.uv[0])*t,a.uv[1]+(b.uv[1]-a.uv[1])*t],
    bary:[a.bary[0]+(b.bary[0]-a.bary[0])*t,a.bary[1]+(b.bary[1]-a.bary[1])*t,a.bary[2]+(b.bary[2]-a.bary[2])*t]});
  }
  if(bIn)result.push(b);a=b;aIn=bIn;
 }return result;
}
const area=(a:Vec2,b:Vec2,c:Vec2)=>Math.abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/2;
/** Clip one original triangle into patch-local triangles. Attributes are
 * interpolated from source barycentrics, not independently reconstructed. */
export function splitTriangleByPatches(vertices:readonly [RenderVertex,RenderVertex,RenderVertex],
 domainId:number,patches:readonly Patch[]):PatchVertex[]{
 for(const v of vertices)if(![...v.position,...v.normal,...v.tangent,...v.materialUV,...v.domainUV].every(Number.isFinite))throw new TypeError('invalid render vertex');
 const selected=patches.filter(p=>p.domainId===domainId);
 for(let i=0;i<selected.length;i++){
  const a=selected[i]!;
  if(![...a.minUV,...a.maxUV].every(Number.isFinite)||a.minUV[0]>=a.maxUV[0]||a.minUV[1]>=a.maxUV[1])throw new RangeError('invalid patch bounds');
  for(const b of selected.slice(i+1))if(Math.min(a.maxUV[0],b.maxUV[0])>Math.max(a.minUV[0],b.minUV[0])&&
   Math.min(a.maxUV[1],b.maxUV[1])>Math.max(a.minUV[1],b.minUV[1]))throw new Error('overlapping patches');
 }
 const originalArea=area(vertices[0].domainUV,vertices[1].domainUV,vertices[2].domainUV);
 if(originalArea<1e-16)throw new RangeError('degenerate render UV triangle');
 const out:PatchVertex[]=[];let covered=0;
 function interpolate(v:ClipVertex,patchId:number):PatchVertex{
  const b=v.bary,component=(select:(vertex:RenderVertex)=>readonly number[],k:number)=>
   b[0]*select(vertices[0])[k]!+b[1]*select(vertices[1])[k]!+b[2]*select(vertices[2])[k]!;
  return {patchId,barycentric:b,domainUV:v.uv,
   position:[component(x=>x.position,0),component(x=>x.position,1),component(x=>x.position,2)],
   normal:[component(x=>x.normal,0),component(x=>x.normal,1),component(x=>x.normal,2)],
   tangent:[component(x=>x.tangent,0),component(x=>x.tangent,1),component(x=>x.tangent,2),component(x=>x.tangent,3)],
   materialUV:[component(x=>x.materialUV,0),component(x=>x.materialUV,1)]};
 }
 for(let patchId=0;patchId<patches.length;patchId++){
  const p=patches[patchId]!;if(p.domainId!==domainId)continue;
  let polygon:ClipVertex[]=[{uv:vertices[0].domainUV,bary:[1,0,0]},{uv:vertices[1].domainUV,bary:[0,1,0]},{uv:vertices[2].domainUV,bary:[0,0,1]}];
  for(const [axis,bound,greater] of [[0,p.minUV[0],true],[0,p.maxUV[0],false],[1,p.minUV[1],true],[1,p.maxUV[1],false]] as const)
   polygon=clip(polygon,axis,bound,greater);
  for(let i=1;i+1<polygon.length;i++){
   const a=polygon[0]!,b=polygon[i]!,c=polygon[i+1]!,piece=area(a.uv,b.uv,c.uv);if(piece<1e-16)continue;
   covered+=piece;out.push(interpolate(a,patchId),interpolate(b,patchId),interpolate(c,patchId));
  }
 }
 if(Math.abs(covered-originalArea)>Math.max(1e-10,originalArea*1e-6))throw Error('patches do not cover triangle exactly once');
 return out;
}
