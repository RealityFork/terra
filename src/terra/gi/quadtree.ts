import {intersectTriangleCell} from './bake.ts';
import {resolveSurface} from './geometry.ts';
import type {QuadNode,SurfaceDomain,SurfaceSample,Vec2,Vec3,WorldTriangle} from './types.ts';

const distance=(a:Vec3,b:Vec3)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
const diff=(a:Vec3,b:Vec3):Vec3=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
interface Overlap {triangleId:number;interior:Vec2;worldSpan:number;}
function overlap(node:QuadNode,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>):Overlap[]{
 const result:Overlap[]=[];
 for(let i=0;i<domain.triangles.length;i++){
  const uv=domain.uvTriangles,o=i*6,a:Vec2=[uv[o]!,uv[o+1]!],b:Vec2=[uv[o+2]!,uv[o+3]!],c:Vec2=[uv[o+4]!,uv[o+5]!];
  const clipped=intersectTriangleCell([a,b,c],node.minUV,node.maxUV);if(!clipped)continue;
  const id=domain.triangles[i]!,t=triangles.get(id);if(!t)throw Error('domain triangle missing');
  const e1=diff(t.p1,t.p0),e2=diff(t.p2,t.p0),du1=b[0]-a[0],du2=c[0]-a[0],dv1=b[1]-a[1],dv2=c[1]-a[1],det=du1*dv2-du2*dv1;
  if(Math.abs(det)<1e-14)throw Error('degenerate domain UV');
  const u:Vec3=[(e1[0]*dv2-e2[0]*dv1)/det,(e1[1]*dv2-e2[1]*dv1)/det,(e1[2]*dv2-e2[2]*dv1)/det];
  const v:Vec3=[(e2[0]*du1-e1[0]*du2)/det,(e2[1]*du1-e1[1]*du2)/det,(e2[2]*du1-e1[2]*du2)/det];
  const w=node.maxUV[0]-node.minUV[0],h=node.maxUV[1]-node.minUV[1],origin:Vec3=[0,0,0];
  const plus:Vec3=[u[0]*w+v[0]*h,u[1]*w+v[1]*h,u[2]*w+v[2]*h],minus:Vec3=[u[0]*w-v[0]*h,u[1]*w-v[1]*h,u[2]*w-v[2]*h];
  result.push({triangleId:id,interior:clipped.interior,worldSpan:Math.max(distance(origin,plus),distance(origin,minus))});
 }return result;
}
function collect(node:QuadNode):QuadNode[]{return !node.active?[]:node.children?node.children.flatMap(collect):[node];}
function split(node:QuadNode,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>):QuadNode[]{
 if(node.children||!node.active)throw Error('only active leaves may be split');
 const [x0,y0]=node.minUV,[x1,y1]=node.maxUV,x=(x0+x1)/2,y=(y0+y1)/2,depth=node.depth+1;
 const children:[QuadNode,QuadNode,QuadNode,QuadNode]=[
  {minUV:[x0,y0],maxUV:[x,y],depth,active:false},{minUV:[x,y0],maxUV:[x1,y],depth,active:false},
  {minUV:[x0,y],maxUV:[x,y1],depth,active:false},{minUV:[x,y],maxUV:[x1,y1],depth,active:false}];
 for(const child of children)child.active=overlap(child,domain,triangles).length>0;
 node.children=children;return children.filter(x=>x.active);
}
function sampleAt(domainId:number,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>,uv:Vec2,radius:number):SurfaceSample {
 const resolved=resolveSurface(domain,uv,triangles);if(!resolved)throw Error('candidate sample is outside its domain');
 return {domainId,uv,position:resolved.position,geometricNormal:resolved.geometricNormal,supportRadius:radius,
  coefficients:new Float32Array(27),gradientU:new Float32Array(27),gradientV:new Float32Array(27),sampleCount:0};
}
/** Samples are placed inside each non-empty triangle/cell intersection.
 * Existing samples are retained; new samples are explicitly unbaked. */
const sampleKey=(uv:Vec2)=>Math.round(uv[0]*1e10)+':'+Math.round(uv[1]*1e10);
function seedLeaf(node:QuadNode,domainId:number,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>,keys:Set<string>){
 const radius=2*Math.max(node.maxUV[0]-node.minUV[0],node.maxUV[1]-node.minUV[1]);
 for(const hit of overlap(node,domain,triangles)){
  const key=sampleKey(hit.interior);if(keys.has(key))continue;
  domain.samples.push(sampleAt(domainId,domain,triangles,hit.interior,radius));keys.add(key);
 }
}
function updateSupport(domainId:number,domain:SurfaceDomain){
 for(const sample of domain.samples){if(sample.domainId!==domainId)continue;
  let smallest=Infinity;const stack=[domain.quadtree];
  while(stack.length){const n=stack.pop()!;
   if(!n.active||sample.uv[0]<n.minUV[0]-1e-12||sample.uv[0]>n.maxUV[0]+1e-12||
    sample.uv[1]<n.minUV[1]-1e-12||sample.uv[1]>n.maxUV[1]+1e-12)continue;
   if(n.children)stack.push(...n.children);else smallest=Math.min(smallest,Math.max(n.maxUV[0]-n.minUV[0],n.maxUV[1]-n.minUV[1]));
  }
  if(Number.isFinite(smallest))sample.supportRadius=2*smallest;
 }
}
function findUnbalanced(nodes:readonly QuadNode[]):QuadNode|undefined {
 type Edge={node:QuadNode;start:number;end:number};
 const vertical=new Map<number,{low:Edge[];high:Edge[]}>(),horizontal=new Map<number,{low:Edge[];high:Edge[]}>();
 function add(map:Map<number,{low:Edge[];high:Edge[]}>,key:number,side:'low'|'high',edge:Edge){
  const group=map.get(key)??{low:[],high:[]};group[side].push(edge);map.set(key,group);
 }
 for(const n of nodes){
  const x={node:n,start:n.minUV[1],end:n.maxUV[1]},y={node:n,start:n.minUV[0],end:n.maxUV[0]};
  add(vertical,n.minUV[0],'low',x);add(vertical,n.maxUV[0],'high',x);
  add(horizontal,n.minUV[1],'low',y);add(horizontal,n.maxUV[1],'high',y);
 }
 for(const map of [vertical,horizontal])for(const group of map.values()){
  group.low.sort((a,b)=>a.start-b.start);group.high.sort((a,b)=>a.start-b.start);
  let i=0,j=0;while(i<group.low.length&&j<group.high.length){
   const a=group.low[i]!,b=group.high[j]!;
   if(Math.min(a.end,b.end)>Math.max(a.start,b.start)&&Math.abs(a.node.depth-b.node.depth)>1)
    return a.node.depth<b.node.depth?a.node:b.node;
   if(a.end<=b.end)i++;if(b.end<=a.end)j++;
  }
 }
 return undefined;
}
/** Refines coarser neighboring active leaves until their depths differ by <=1.
 * Also creates unbaked samples for new leaf/triangle intersections. */
export function balanceQuadtree(domainId:number,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>,maxCells=1_000_000):void{
 const keys=new Set(domain.samples.filter(s=>s.domainId===domainId).map(s=>sampleKey(s.uv)));
 for(;;){
  const nodes=collect(domain.quadtree);if(nodes.length>maxCells)throw RangeError('GI quadtree cell budget exceeded');
  const coarse=findUnbalanced(nodes);
  if(!coarse)break;
  for(const child of split(coarse,domain,triangles))seedLeaf(child,domainId,domain,triangles,keys);
 }
 updateSupport(domainId,domain);
}
/** Initial subdivision is measured against a conservative world-space span
 * from each intersecting triangle's UV Jacobian. No radiance is fabricated. */
export function createInitialQuadtree(domainId:number,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>,
 options:{initialSpacing?:number;maxDepth?:number;maxCells?:number}={}):QuadNode {
 const spacing=options.initialSpacing??.5,maxDepth=options.maxDepth??24,maxCells=options.maxCells??1_000_000;
 if(!Number.isFinite(spacing)||spacing<=0||!Number.isSafeInteger(maxDepth)||maxDepth<0||maxDepth>24||
  !Number.isSafeInteger(maxCells)||maxCells<1||!Number.isSafeInteger(domainId)||domainId<0||
  domain.uvTriangles.length!==domain.triangles.length*6||domain.samples.length)throw new RangeError('invalid initial GI quadtree');
 const root:QuadNode={minUV:[0,0],maxUV:[1,1],depth:0,active:true},queue=[root];let cursor=0;
 const staged:SurfaceDomain={...domain,quadtree:root,samples:[]},keys=new Set<string>();
 while(cursor<queue.length){
  if(queue.length>maxCells)throw RangeError('GI quadtree cell budget exceeded');
  const node=queue[cursor++]!,hits=overlap(node,staged,triangles);node.active=hits.length>0;if(!node.active)continue;
  if(hits.reduce((span,h)=>Math.max(span,h.worldSpan),0)<=spacing){seedLeaf(node,domainId,staged,triangles,keys);continue;}
  if(node.depth>=maxDepth)throw RangeError('initial surface spacing exceeds maximum quadtree depth');
  queue.push(...split(node,staged,triangles));
 }
 balanceQuadtree(domainId,staged,triangles,maxCells);
 domain.quadtree=root;for(const sample of staged.samples)domain.samples.push(sample);return root;
}
export function activeLeaves(root:QuadNode):readonly QuadNode[]{return collect(root);}
