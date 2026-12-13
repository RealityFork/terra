import type {Hit,Ray,ResolvedSurface,SurfaceDomain,Vec2,Vec3,WorldTriangle} from './types.ts';

type Box={min:[number,number,number];max:[number,number,number]};
type Node={box:Box;left?:Node;right?:Node;triangles?:WorldTriangle[]};
const box=():Box=>({min:[Infinity,Infinity,Infinity],max:[-Infinity,-Infinity,-Infinity]});
function include(b:Box,p:Vec3){for(let k=0;k<3;k++){b.min[k]=Math.min(b.min[k]!,p[k]!);b.max[k]=Math.max(b.max[k]!,p[k]!);}}
function merge(a:Box,b:Box){for(let k=0;k<3;k++){a.min[k]=Math.min(a.min[k]!,b.min[k]!);a.max[k]=Math.max(a.max[k]!,b.max[k]!);}}
function area(b:Box){const x=Math.max(0,b.max[0]-b.min[0]),y=Math.max(0,b.max[1]-b.min[1]),z=Math.max(0,b.max[2]-b.min[2]);return 2*(x*y+y*z+z*x);}
const bounds=(t:WorldTriangle)=>{const b=box();include(b,t.p0);include(b,t.p1);include(b,t.p2);return b;};
const sub=(a:Vec3,b:Vec3):Vec3=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const dot=(a:Vec3,b:Vec3)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a:Vec3,b:Vec3):Vec3=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const centroid=(t:WorldTriangle,k:number)=>(t.p0[k]!+t.p1[k]!+t.p2[k]!)/3;
function intersectBox(b:Box,r:Ray,max:number):boolean {
 let lo=r.minDistance??0,hi=max;
 for(let k=0;k<3;k++){const o=r.origin[k]!,d=r.direction[k]!;
  if(d===0){if(o<b.min[k]!||o>b.max[k]!)return false;continue;}
  const a=(b.min[k]!-o)/d,c=(b.max[k]!-o)/d;lo=Math.max(lo,Math.min(a,c));hi=Math.min(hi,Math.max(a,c));
  if(lo>hi)return false;
 }return true;
}
function intersectTriangle(t:WorldTriangle,r:Ray,max:number):Hit|null {
 const e1=sub(t.p1,t.p0),e2=sub(t.p2,t.p0),p=cross(r.direction,e2),det=dot(e1,p);
 if(Math.abs(det)<1e-12)return null;
 const inv=1/det,delta=sub(r.origin,t.p0),u=dot(delta,p)*inv;if(u<0||u>1)return null;
 const q=cross(delta,e1),v=dot(r.direction,q)*inv;if(v<0||u+v>1)return null;
 const distance=dot(e2,q)*inv;if(distance<(r.minDistance??0)||distance>max)return null;
 const barycentric:Vec3=[1-u-v,u,v];if(t.alphaMask&&!t.alphaMask(barycentric))return null;
 return {triangleId:t.id,distance,barycentric};
}
function checkRay(r:Ray){
 if(!r.origin.every(Number.isFinite)||!r.direction.every(Number.isFinite)||Math.abs(Math.hypot(...r.direction)-1)>1e-5||
  !Number.isFinite(r.minDistance??0)||(r.minDistance??0)<0||Number.isNaN(r.maxDistance??Infinity)||
  (r.maxDistance??Infinity)<(r.minDistance??0))throw new RangeError('ray must have finite origin and unit direction with valid distance interval');
}
/** CPU binned SAH world-space BVH. Alpha-masked triangles require the caller's
 * alphaMask callback; it must perform the actual material sampling. */
export function buildBVH(triangles:readonly WorldTriangle[],options:{bins?:number;maxLeafTriangles?:number}={}){
 const bins=options.bins??16,limit=options.maxLeafTriangles??4,ids=new Set<number>();
 if(!Number.isSafeInteger(bins)||bins<2||bins>256||!Number.isSafeInteger(limit)||limit<1)throw new RangeError('invalid BVH options');
 for(const t of triangles){
  if(!Number.isSafeInteger(t.id)||t.id<0||ids.has(t.id)||![...t.p0,...t.p1,...t.p2].every(Number.isFinite)||
    (t.alphaMask!==undefined&&typeof t.alphaMask!=='function'))throw new TypeError('invalid BVH triangle');
  ids.add(t.id);
 }
 function build(items:WorldTriangle[]):Node {
  const b=box();for(const t of items)merge(b,bounds(t));
  if(items.length<=limit)return {box:b,triangles:items};
  let best=Infinity,bestAxis=-1,bestSplit=0,bestMin=0,bestRange=0;
  const parentArea=area(b);
  for(let axis=0;axis<3;axis++){
   let min=Infinity,max=-Infinity;for(const t of items){const c=centroid(t,axis);min=Math.min(min,c);max=Math.max(max,c);}
   const extent=max-min;if(!(extent>0))continue;
   const buckets=Array.from({length:bins},()=>({box:box(),count:0}));
   for(const t of items){const i=Math.min(bins-1,Math.floor((centroid(t,axis)-min)/extent*bins));buckets[i]!.count++;merge(buckets[i]!.box,bounds(t));}
   const lCount:number[]=[],rCount:number[]=[],lArea:number[]=[],rArea:number[]=[];
   let l=box(),n=0;for(let i=0;i<bins;i++){if(buckets[i]!.count)merge(l,buckets[i]!.box);n+=buckets[i]!.count;lCount[i]=n;lArea[i]=n?area(l):0;}
   l=box();n=0;for(let i=bins-1;i>=0;i--){if(buckets[i]!.count)merge(l,buckets[i]!.box);n+=buckets[i]!.count;rCount[i]=n;rArea[i]=n?area(l):0;}
   for(let i=0;i<bins-1;i++){
    if(!lCount[i]||!rCount[i+1])continue;
    const cost=parentArea>0?1+(lArea[i]!*lCount[i]!+rArea[i+1]!*rCount[i+1]!)/parentArea:Infinity;
    if(cost<best){best=cost;bestAxis=axis;bestSplit=i;bestMin=min;bestRange=extent;}
   }
  }
  let left:WorldTriangle[]=[],right:WorldTriangle[]=[];
  if(bestAxis>=0)for(const t of items){
   const i=Math.min(bins-1,Math.floor((centroid(t,bestAxis)-bestMin)/bestRange*bins));
   (i<=bestSplit?left:right).push(t);
  }
  // Degenerate centroids or zero-area geometry still obey the leaf limit.
  if(!left.length||!right.length){const sorted=items.slice().sort((a,b)=>a.id-b.id),middle=Math.floor(sorted.length/2);left=sorted.slice(0,middle);right=sorted.slice(middle);}
  return {box:b,left:build(left),right:build(right)};
 }
 const root=triangles.length?build([...triangles]):null;
 function trace(ray:Ray,any:boolean):Hit|null {
  checkRay(ray);if(!root)return null;let closest:Hit|null=null;const stack=[root];
  while(stack.length){const node=stack.pop()!,max=closest?.distance??ray.maxDistance??Infinity;
   if(!intersectBox(node.box,ray,max))continue;
   if(node.triangles)for(const triangle of node.triangles){
    const hit=intersectTriangle(triangle,ray,closest?.distance??ray.maxDistance??Infinity);
    if(hit&&(!closest||hit.distance<closest.distance)){closest=hit;if(any)return hit;}
   }else{if(node.left)stack.push(node.left);if(node.right)stack.push(node.right);}
  }return closest;
 }
 return {traceClosest:(ray:Ray)=>trace(ray,false),traceAny:(ray:Ray,maxDistance:number)=>trace({...ray,maxDistance},true)!==null,root};
}

function uvBary(p:Vec2,a:Vec2,b:Vec2,c:Vec2):Vec3|null {
 const x=b[0]-a[0],y=c[0]-a[0],z=b[1]-a[1],w=c[1]-a[1],det=x*w-y*z;
 if(Math.abs(det)<1e-14)return null;
 const u=((p[0]-a[0])*w-y*(p[1]-a[1]))/det,v=(x*(p[1]-a[1])-(p[0]-a[0])*z)/det;
 return u>=-1e-8&&v>=-1e-8&&u+v<=1+1e-8?[1-u-v,u,v]:null;
}
/** Resolve a domain UV using its corresponding original world-space triangles. */
export function resolveSurface(domain:SurfaceDomain,uv:Vec2,triangles:ReadonlyMap<number,WorldTriangle>):ResolvedSurface|null {
 if(domain.uvTriangles.length!==domain.triangles.length*6||!uv.every(Number.isFinite))throw new TypeError('invalid domain or UV');
 for(let i=0;i<domain.triangles.length;i++){
  const v=domain.uvTriangles,o=i*6,b=uvBary(uv,[v[o]!,v[o+1]!],[v[o+2]!,v[o+3]!],[v[o+4]!,v[o+5]!]);if(!b)continue;
  const id=domain.triangles[i]!,t=triangles.get(id);if(!t)throw new Error('domain references missing triangle');
  const n=cross(sub(t.p1,t.p0),sub(t.p2,t.p0)),length=Math.hypot(...n);if(length<1e-12)throw new Error('degenerate surface triangle');
  return {triangleId:id,barycentric:b,position:[b[0]*t.p0[0]+b[1]*t.p1[0]+b[2]*t.p2[0],b[0]*t.p0[1]+b[1]*t.p1[1]+b[2]*t.p2[1],b[0]*t.p0[2]+b[1]*t.p1[2]+b[2]*t.p2[2]],geometricNormal:[(domain.side??1)*n[0]/length,(domain.side??1)*n[1]/length,(domain.side??1)*n[2]/length]};
 }return null;
}
/** World area per unit UV area (sqrt(det(J^T J))). */
export function worldAreaJacobian(t:WorldTriangle,a:Vec2,b:Vec2,c:Vec2):number {
 const det=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]);
 if(Math.abs(det)<1e-14)throw new RangeError('degenerate UV triangle');
 return Math.hypot(...cross(sub(t.p1,t.p0),sub(t.p2,t.p0)))/Math.abs(det);
}
