import test from 'node:test';
import assert from 'node:assert/strict';
import {buildBVH,resolveSurface,worldAreaJacobian} from '../src/terra/gi/geometry.ts';
import {convolveCosine,evaluateIrradiance,packSH9Vec4,sh9} from '../src/terra/gi/sh.ts';
import {fitGradients,reconstructSH,UncoveredSurfaceError} from '../src/terra/gi/reconstruct.ts';
import {createFilteredDomain,patchMipRect,coefficientScale,floatToHalf,encodeSH9Layers} from '../src/terra/gi/atlas.ts';
import {unwrapWithXatlas} from '../src/terra/gi/unwrap-xatlas.ts';
import {packAtlasRects} from '../src/terra/gi/pack.ts';
import {packAndEncodeAtlas} from '../src/terra/gi/atlas-upload.ts';
import {controlNormals,calculateBakeEnergyScale,assessBatchNoise,assessSpatialError,intersectTriangleCell} from '../src/terra/gi/bake.ts';
import {serializeGI,deserializeGI,hashSceneAndBakeParameters} from '../src/terra/gi/cache.ts';
import {buildPatches,splitTriangleByPatches,type RenderVertex} from '../src/terra/gi/patches.ts';
import {createInitialQuadtree,activeLeaves,balanceQuadtree} from '../src/terra/gi/quadtree.ts';
import type {QuadNode,SurfaceDomain,SurfaceSample,WorldTriangle} from '../src/terra/gi/types.ts';

const near=(a:number,b:number,tolerance=1e-5)=>assert.ok(Math.abs(a-b)<tolerance,`${a} != ${b}`);
test('constant environment gives pi times radiance and preserves signed SH coefficients',()=>{
 const a=new Float32Array(27);a.set([Math.sqrt(4*Math.PI)*2,Math.sqrt(4*Math.PI),Math.sqrt(4*Math.PI)*.5]);
 const c=convolveCosine(a);
 for(const n of [[1,0,0],[0,1,0],[0,0,-1]] as const){
  const e=evaluateIrradiance(c,n);near(e[0],2*Math.PI);near(e[1],Math.PI);near(e[2],.5*Math.PI);
 }
 a[3]=-2;const signed=convolveCosine(a);assert.ok(signed[3]!<0);const packed=packSH9Vec4(signed);
 assert.equal(packed.length,36);assert.equal(packed[4],signed[3]);assert.equal(packed[3],0);
 near(sh9([0,0,1])[2]!,0.4886025119);
});
test('BVH finds closest alpha-valid intersection and shadow ray respects distance',()=>{
 const front:WorldTriangle={id:10,p0:[-1,-1,1],p1:[1,-1,1],p2:[0,1,1],alphaMask:()=>false};
 const back:WorldTriangle={id:11,p0:[-1,-1,2],p1:[1,-1,2],p2:[0,1,2]};
 const b=buildBVH([front,back],{bins:16,maxLeafTriangles:1}),ray={origin:[0,0,0] as const,direction:[0,0,1] as const};
 assert.equal(b.traceClosest(ray)?.triangleId,11);near(b.traceClosest(ray)!.distance,2);
 assert.equal(b.traceAny(ray,1.5),false);assert.equal(b.traceAny(ray,2),true);
 const hit=b.traceClosest(ray)!;near(hit.barycentric.reduce((a,x)=>a+x,0),1);
 assert.throws(()=>b.traceClosest({...ray,direction:[0,0,2]}),/unit direction/);
});
test('SAH BVH agrees with individual triangle intersections over a ray grid',()=>{
 const triangles:WorldTriangle[]=Array.from({length:25},(_,i)=>{const x=(i%5)*2,y=Math.floor(i/5)*2,z=1+i*.1;
  return {id:i,p0:[x,y,z],p1:[x+1,y,z],p2:[x,y+1,z]};});
 const b=buildBVH(triangles,{maxLeafTriangles:2});
 for(let y=-1;y<11;y+=.37)for(let x=-1;x<11;x+=.41){
  const ray={origin:[x,y,0] as const,direction:[0,0,1] as const};
  const expected=triangles.map(t=>buildBVH([t]).traceClosest(ray)).filter(x=>x!==null).sort((a,b)=>a!.distance-b!.distance)[0]??null;
  assert.equal(b.traceClosest(ray)?.triangleId??null,expected?.triangleId??null);
 }
});
test('domain resolves barycentric position and UV Jacobian',()=>{
 const t:WorldTriangle={id:4,p0:[0,0,0],p1:[2,0,0],p2:[0,3,0]},domain:SurfaceDomain={
  triangles:new Uint32Array([4]),uvTriangles:new Float32Array([0,0,1,0,0,1]),
  quadtree:{minUV:[0,0],maxUV:[1,1],depth:0,active:true},samples:[]};
 const r=resolveSurface(domain,[.25,.5],new Map([[4,t]]))!;
 near(r.position[0],.5);near(r.position[1],1.5);near(r.geometricNormal[2],1);near(worldAreaJacobian(t,[0,0],[1,0],[0,1]),6);
 assert.equal(resolveSurface(domain,[.8,.8],new Map([[4,t]])),null);
 assert.throws(()=>worldAreaJacobian(t,[0,0],[1,1],[2,2]),/degenerate/);
});
function sample(u:number,v:number):SurfaceSample {
 const c=new Float32Array(27);for(let k=0;k<27;k++)c[k]=k*.1+2*u-3*v;
 return {domainId:2,uv:[u,v],position:[u,v,0],geometricNormal:[0,0,1],supportRadius:2,coefficients:c,gradientU:new Float32Array(27),gradientV:new Float32Array(27),sampleCount:256};
}
test('gradient fit reconstructs signed linear SH field and isolates domains',()=>{
 const samples=[sample(.5,.5),sample(.2,.5),sample(.8,.5),sample(.5,.2),sample(.5,.8)];
 const d:SurfaceDomain={triangles:new Uint32Array(),uvTriangles:new Float32Array(),quadtree:{minUV:[0,0],maxUV:[1,1],depth:0,active:true},samples};
 fitGradients(d);near(samples[0]!.gradientU[0]!,2);near(samples[0]!.gradientV[0]!,-3);
 const result=reconstructSH(d,2,[.4,.6]);near(result[0]!,-1,1e-4);
 assert.throws(()=>reconstructSH(d,3,[.4,.6]),UncoveredSurfaceError);
});
test('singular gradient neighborhoods do not create infinities',()=>{
 const d:SurfaceDomain={triangles:new Uint32Array(),uvTriangles:new Float32Array(),quadtree:{minUV:[0,0],maxUV:[1,1],depth:0,active:true},samples:[sample(.2,.5),sample(.4,.5),sample(.6,.5)]};
 fitGradients(d);assert.ok(d.samples.every(s=>s.gradientU.every(v=>v===0)&&s.gradientV.every(v=>v===0)));
});
test('filtered domain integrates linear coefficients over a clipped UV triangle',()=>{
 const t:WorldTriangle={id:4,p0:[0,0,0],p1:[2,0,0],p2:[0,3,0]};
 const samples=[sample(.5,.5),sample(.2,.5),sample(.8,.5),sample(.5,.2),sample(.5,.8)];
 const d:SurfaceDomain={triangles:new Uint32Array([4]),uvTriangles:new Float32Array([0,0,1,0,0,1]),quadtree:{minUV:[0,0],maxUV:[1,1],depth:0,active:true},samples};
 fitGradients(d);const filter=createFilteredDomain(2,d,new Map([[4,t]]));
 near(filter.getFilteredCell(0,0,0)![0]!,-1/3,1e-5);
 const cached=filter.getFilteredCell(0,0,0)!;cached[0]=123;
 near(filter.getFilteredCell(0,0,0)![0]!,-1/3,1e-5);
 assert.equal(filter.getFilteredCell(1,1,1),null);assert.equal(filter.getFilteredCell(1,1,1),null);
});
test('xatlas creates chart domains with provenance, adjacency and separate back sides',async()=>{
 const positions=new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),indices=new Uint32Array([0,1,2,0,2,3]);
 const domains=await unwrapWithXatlas({positions,indices,triangleIds:new Uint32Array([40,41]),doubleSided:[true,true]});
 const front=domains.filter(x=>x.side===1),back=domains.filter(x=>x.side===-1);
 assert.equal(front.reduce((n,d)=>n+d.triangles.length,0),2);assert.equal(back.reduce((n,d)=>n+d.triangles.length,0),2);
 assert.ok(domains.every(d=>d.uvTriangles.every(x=>x>=0&&x<=1)&&d.edgeLinks.every(e=>e.domainId===d.id)));
 assert.ok(front.some(d=>d.edgeLinks.length>0));
 const d=back.find(d=>d.triangles[0]===40)!;
 const t:WorldTriangle={id:40,p0:[0,0,0],p1:[1,0,0],p2:[1,1,0]};
 const uv:[number,number]=[(d.uvTriangles[0]!+d.uvTriangles[2]!+d.uvTriangles[4]!)/3,(d.uvTriangles[1]!+d.uvTriangles[3]!+d.uvTriangles[5]!)/3];
 near(resolveSurface(d,uv,new Map([[40,t],[41,{id:41,p0:[0,0,0],p1:[1,1,0],p2:[0,1,0]}]]))!.geometricNormal[2],-1);
});
test('adaptive noise uses eight batches and spots a noisy channel',()=>{
 const sh=new Float32Array(27);sh[0]=Math.PI*Math.sqrt(4*Math.PI);sh[1]=sh[0]!;sh[2]=sh[0]!;
 const normals=controlNormals([0,0,1],[0,0,1]);assert.equal(normals.length,10);
 const energy=calculateBakeEnergyScale([{coefficients:sh,normal:[0,0,1],worldArea:2}]);near(energy,Math.PI);
 assert.ok(assessBatchNoise(Array.from({length:8},()=>sh.slice()),normals,energy).every(x=>x.pass));
 const noisy=Array.from({length:8},(_,i)=>{const v=sh.slice();v[0]!*=i%2?1.5:.5;return v;});
 assert.ok(assessBatchNoise(noisy,normals,energy).some(x=>!x.pass));
 assert.ok(assessSpatialError(sh,sh,normals,energy).every(x=>x.pass));
 assert.throws(()=>assessBatchNoise([sh],normals,energy),/invalid/);
});
test('UV cell intersection detects thin triangles with no covered corners',()=>{
 const hit=intersectTriangleCell([[-1,.49],[2,.49],[2,.51]],[0,0],[1,1]);assert.ok(hit);
 assert.ok(hit!.area>0);assert.ok(hit!.interior[0]>=0&&hit!.interior[0]<=1&&hit!.interior[1]>=0&&hit!.interior[1]<=1);
 assert.equal(intersectTriangleCell([[2,2],[3,2],[2,3]],[0,0],[1,1]),null);
});
test('MaxRects places padded mip rectangles within banks without overlaps',()=>{
 const items=Array.from({length:80},(_,i)=>({id:String(i),width:7+(i*11)%27,height:6+(i*13)%29}));
 const {bankCount,rectangles}=packAtlasRects(items,64);assert.ok(bankCount>1);
 for(const [i,a] of rectangles.entries()){
  assert.ok(a.x>=0&&a.y>=0&&a.x+a.width<=64&&a.y+a.height<=64);
  for(const b of rectangles.slice(i+1))if(a.bank===b.bank)assert.ok(a.x+a.width<=b.x||b.x+b.width<=a.x||a.y+a.height<=b.y||b.y+b.height<=a.y);
 }
 assert.throws(()=>packAtlasRects([{id:'x',width:65,height:1}],64),/invalid/);
});
test('initial quadtree subdivides by world-space size and seeds inside covered cells',()=>{
 const t:WorldTriangle={id:1,p0:[0,0,0],p1:[2,0,0],p2:[0,2,0]};
 const initial={minUV:[0,0] as const,maxUV:[1,1] as const,depth:0,active:true};
 const domain:SurfaceDomain={triangles:new Uint32Array([1]),uvTriangles:new Float32Array([0,0,1,0,0,1]),quadtree:initial,samples:[]};
 assert.throws(()=>createInitialQuadtree(7,domain,new Map([[1,t]]),{initialSpacing:.1,maxDepth:0}),/maximum/);
 assert.equal(domain.quadtree,initial);assert.equal(domain.samples.length,0);
 const root=createInitialQuadtree(7,domain,new Map([[1,t]]),{initialSpacing:1});
 const leaves=activeLeaves(root);assert.ok(leaves.length>1);assert.ok(domain.samples.length>=leaves.length);
 for(const s of domain.samples){assert.equal(s.sampleCount,0);assert.equal(s.domainId,7);assert.ok(s.uv[0]>=0&&s.uv[1]>=0&&s.uv[0]+s.uv[1]<=1+1e-8);assert.ok(s.supportRadius>0);}
 for(const n of leaves)assert.ok(Math.hypot((n.maxUV[0]-n.minUV[0])*2,(n.maxUV[1]-n.minUV[1])*2)<=1+1e-12);
});
test('quadtree balancing refines coarse neighbors and retains independent samples',()=>{
 const leaf=(x:number,y:number,size:number,depth:number):QuadNode=>({minUV:[x,y],maxUV:[x+size,y+size],depth,active:true});
 const subdivide=(n:QuadNode)=>{const x=n.minUV[0],y=n.minUV[1],s=(n.maxUV[0]-x)/2,d=n.depth+1;n.children=[leaf(x,y,s,d),leaf(x+s,y,s,d),leaf(x,y+s,s,d),leaf(x+s,y+s,s,d)];return n.children;};
 const root=leaf(0,0,1,0),children=subdivide(root),finer=subdivide(children[0]);subdivide(finer[1]);
 const triangles=new Map<number,WorldTriangle>([[0,{id:0,p0:[0,0,0],p1:[1,0,0],p2:[1,1,0]}],[1,{id:1,p0:[0,0,0],p1:[1,1,0],p2:[0,1,0]}]]);
 const d:SurfaceDomain={triangles:new Uint32Array([0,1]),uvTriangles:new Float32Array([0,0,1,0,1,1,0,0,1,1,0,1]),quadtree:root,samples:[]};
 balanceQuadtree(0,d,triangles);const nodes=activeLeaves(root);
 for(const [i,a] of nodes.entries())for(const b of nodes.slice(i+1)){
  const x=(a.maxUV[0]===b.minUV[0]||b.maxUV[0]===a.minUV[0])&&Math.min(a.maxUV[1],b.maxUV[1])>Math.max(a.minUV[1],b.minUV[1]);
  const y=(a.maxUV[1]===b.minUV[1]||b.maxUV[1]===a.minUV[1])&&Math.min(a.maxUV[0],b.maxUV[0])>Math.max(a.minUV[0],b.minUV[0]);
  if(x||y)assert.ok(Math.abs(a.depth-b.depth)<=1);
 }
 assert.ok(d.samples.length>0);assert.ok(d.samples.every(s=>s.sampleCount===0));
});
test('patch split preserves barycentric material attributes and rejects missing coverage',()=>{
 const vertex=(u:number,v:number):RenderVertex=>({position:[2*u,3*v,0],normal:[0,0,1],tangent:[1,0,0,1],materialUV:[u*2,v*3],domainUV:[u,v]});
 const vertices=[vertex(0,0),vertex(1,0),vertex(0,1)] as const;
 const patch=(min:number,max:number)=>({domainId:3,minUV:[min,0] as const,maxUV:[max,1] as const,baseLevel:1,firstMip:0,mipCount:2});
 const pieces=splitTriangleByPatches(vertices,3,[patch(0,.5),patch(.5,1)]);
 assert.ok(pieces.length>=6&&pieces.length%3===0);
 for(const p of pieces){near(p.position[0],p.domainUV[0]*2);near(p.position[1],p.domainUV[1]*3);near(p.materialUV[0],p.domainUV[0]*2);near(p.barycentric.reduce((a,b)=>a+b,0),1);}
 assert.throws(()=>splitTriangleByPatches(vertices,3,[patch(0,.5)]),/cover/);
 assert.throws(()=>splitTriangleByPatches(vertices,3,[patch(0,.75),patch(.5,1)]),/overlapping/);
 const root={minUV:[0,0] as const,maxUV:[1,1] as const,depth:0,active:true};
 assert.deepEqual(buildPatches(3,root,8),[{domainId:3,minUV:[0,0],maxUV:[1,1],baseLevel:1,firstMip:0,mipCount:2}]);
});
test('atlas packing preserves seven layers and two-texel gutter coordinates',()=>{
 const sh=new Float32Array(27);for(let i=0;i<27;i++)sh[i]=i-13;
 const patch={domainId:0,minUV:[0,0] as const,maxUV:[1,1] as const,baseLevel:0,firstMip:0,mipCount:1};
 const packed=packAndEncodeAtlas([patch],[{patchIndex:0,mip:0,pixels:Array.from({length:25},()=>sh)}],{size:8,maxBytes:4096});
 assert.deepEqual(Array.from(packed.mipInfo),[0,2,2,1,1,0,0,0]);assert.deepEqual(Array.from(packed.patchInfo),[0,1,0,0]);
 const scalars=encodeSH9Layers(sh,packed.coefficientScale);
 for(let i=0;i<27;i++){const layer=Math.floor(i/4),component=i%4,offset=(((layer*8+2)*8+2)*4+component);assert.equal(packed.data[offset],scalars[i]);}
 assert.throws(()=>packAndEncodeAtlas([patch],[{patchIndex:0,mip:0,pixels:[sh]}],{size:8,maxBytes:4096}),/gutter/);
 assert.throws(()=>packAndEncodeAtlas([patch],[{patchIndex:0,mip:0,pixels:Array.from({length:25},()=>sh)}],{size:8,maxBytes:1}),/budget/);
});
test('binary GI cache round-trips signed FP16 bits and rejects stale or truncated data',()=>{
 const key='ab'.repeat(32),data={key,coefficientScale:.5,atlasWidth:1,atlasHeight:1,bankCount:1,
  patchInfo:new Uint32Array([0,1,0,0]),mipInfo:new Uint32Array([0,2,2,1,1,0,0,0]),renderGeometry:new Uint8Array([1,2,3]),
  atlasFp16:new Uint16Array(28)};data.atlasFp16[0]=floatToHalf(-2);
 const encoded=serializeGI(data),decoded=deserializeGI(encoded,key);
 assert.equal(decoded.coefficientScale,.5);assert.deepEqual(decoded.patchInfo,data.patchInfo);assert.deepEqual(decoded.mipInfo,data.mipInfo);
 assert.deepEqual(decoded.renderGeometry,data.renderGeometry);assert.deepEqual(decoded.atlasFp16,data.atlasFp16);
 assert.throws(()=>deserializeGI(encoded,'ff'.repeat(32)),/key mismatch/);
 assert.throws(()=>deserializeGI(encoded.slice(0,-1)),/header|length/);
});
test('scene hash is stable across key order and changes with light or resource data',async()=>{
 const file={name:'geometry',bytes:new Uint8Array([1,2,3])};
 const a=await hashSceneAndBakeParameters([file],{light:1,bounces:2}),b=await hashSceneAndBakeParameters([file],{bounces:2,light:1});
 assert.equal(a,b);assert.notEqual(a,await hashSceneAndBakeParameters([file],{light:2,bounces:2}));
 assert.notEqual(a,await hashSceneAndBakeParameters([{name:'geometry',bytes:new Uint8Array([1,2,4])}],{light:1,bounces:2}));
});
test('mip cell bounds and signed coefficient packing use global coordinates',()=>{
 const patch={domainId:1,minUV:[.25,.25] as const,maxUV:[.5,.5] as const,baseLevel:3,firstMip:0,mipCount:4};
 assert.deepEqual(patchMipRect(patch,0),{globalLevel:3,gridMinX:2,gridMinY:2,width:2,height:2});
 assert.deepEqual(patchMipRect(patch,3),{globalLevel:0,gridMinX:0,gridMinY:0,width:1,height:1});
 assert.equal(floatToHalf(1),0x3c00);assert.equal(floatToHalf(-2),0xc000);assert.equal(floatToHalf(2**-24),1);
 const sh=new Float32Array(27);sh[0]=32768;sh[1]=-16384;sh[26]=1024;
 const scale=coefficientScale([sh]),packed=encodeSH9Layers(sh,scale);
 assert.equal(scale,2);assert.equal(packed.length,28);assert.equal(packed[0],floatToHalf(16384));assert.equal(packed[1],floatToHalf(-8192));assert.equal(packed[27],0);
});
