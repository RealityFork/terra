import type {SurfaceDomain,Vec2} from './types.ts';

export interface XatlasGeometry {
 /** World-space positions and original triangle indices. */
 positions:Float32Array;
 indices:Uint32Array;
 /** Optional stable source triangle IDs; otherwise face indices are used. */
 triangleIds?:Uint32Array;
 /** One flag per face. Back sides become separate domains. */
 doubleSided?:readonly boolean[];
}
export interface SurfaceEdgeLink {
 domainId:number;triangleId:number;edge:number;
 neighborDomainId:number;neighborTriangleId:number;neighborEdge:number;
 /** True when the endpoints occur in different xatlas charts. The two endpoint
  * UVs are kept explicitly so later seam code can map them without guessing. */
 uvSeam:boolean;uvStart:Vec2;uvEnd:Vec2;neighborUvStart:Vec2;neighborUvEnd:Vec2;
}
export interface UnwrappedSurfaceDomain extends SurfaceDomain {
 id:number;side:1|-1;sourceVertexIndices:Uint32Array;edgeLinks:SurfaceEdgeLink[];
}
let initialization:Promise<void>|undefined;
/** xatlas WASM chart generation. No lighting is computed by this function.
 * Non-manifold indexed edges are rejected because an unambiguous seam mapping
 * cannot be derived. Callers must keep original vertices split at hard seams. */
export async function unwrapWithXatlas(geometry:XatlasGeometry):Promise<UnwrappedSurfaceDomain[]> {
 const {positions,indices,triangleIds,doubleSided}=geometry;
 if(!(positions instanceof Float32Array)||positions.length%3||!positions.length||!positions.every(Number.isFinite)||
  !(indices instanceof Uint32Array)||!indices.length||indices.length%3||
  indices.some(i=>i>=positions.length/3)||
  (triangleIds!==undefined&&(!(triangleIds instanceof Uint32Array)||triangleIds.length!==indices.length/3||new Set(triangleIds).size!==triangleIds.length))||
  (doubleSided!==undefined&&(doubleSided.length!==indices.length/3||doubleSided.some(v=>typeof v!=='boolean'))))
  throw new TypeError('invalid xatlas source geometry');
 const watlas=await import('watlas');
 initialization??=watlas.Initialize().catch(error=>{initialization=undefined;throw error;});
 await initialization;
 const atlas=new watlas.Atlas();
 try{
  atlas.addMesh({vertexPositionData:positions,vertexCount:positions.length/3,vertexPositionStride:12,indexData:indices,indexCount:indices.length});
  atlas.generate();
  if(atlas.meshCount!==1)throw Error('xatlas returned an unexpected mesh count');
  const mesh=atlas.getMesh(0),rewritten=new Uint32Array(mesh.indexCount);
  if(mesh.indexCount!==indices.length||!mesh.getIndexArray(rewritten))throw Error('xatlas returned incomplete index data');
  const seen=new Set<number>(),domains:UnwrappedSurfaceDomain[]=[];
  for(let chartIndex=0;chartIndex<mesh.chartCount;chartIndex++){
   const chart=mesh.getChart(chartIndex),faces=new Uint32Array(chart.faceCount);
   if(!chart.getFaceArray(faces))throw Error('xatlas chart has incomplete face data');
   if(!faces.length)continue;
   const raw:{face:number;uv:Vec2[];source:number[]}[]=[];
   let minU=Infinity,minV=Infinity,maxU=-Infinity,maxV=-Infinity;
   for(const face of faces){
    if(face>=indices.length/3||seen.has(face))throw Error('xatlas returned duplicate or invalid face');
    seen.add(face);
    const uv:Vec2[]=[],source:number[]=[];
    for(let corner=0;corner<3;corner++){
     const vertex=mesh.getVertex(rewritten[face*3+corner]!);
     if(vertex.xref!==indices[face*3+corner]||vertex.chartIndex!==chartIndex||!vertex.uv.every(Number.isFinite))
      throw Error('xatlas changed face order or produced invalid vertex provenance');
     const u=vertex.uv[0],v=vertex.uv[1];uv.push([u,v]);source.push(vertex.xref);
     minU=Math.min(minU,u);minV=Math.min(minV,v);maxU=Math.max(maxU,u);maxV=Math.max(maxV,v);
    }
    raw.push({face,uv,source});
   }
   const size=Math.max(maxU-minU,maxV-minV);if(!(size>0&&Number.isFinite(size)))throw Error('degenerate xatlas chart');
   function createDomain(subset:typeof raw,side:1|-1){
    if(!subset.length)return;
    const uvTriangles=new Float32Array(subset.length*6),sourceVertexIndices=new Uint32Array(subset.length*3),faceIds=new Uint32Array(subset.length);
    subset.forEach((entry,i)=>{
     faceIds[i]=triangleIds?.[entry.face]??entry.face;
     entry.source.forEach((source,corner)=>{sourceVertexIndices[i*3+corner]=source;uvTriangles[i*6+corner*2]=(entry.uv[corner]![0]-minU)/size;uvTriangles[i*6+corner*2+1]=(entry.uv[corner]![1]-minV)/size;});
    });
    domains.push({id:domains.length,side,triangles:faceIds,uvTriangles,sourceVertexIndices,edgeLinks:[],
     quadtree:{minUV:[0,0],maxUV:[1,1],depth:0,active:true},samples:[]});
   }
   createDomain(raw,1);createDomain(raw.filter(x=>doubleSided?.[x.face]===true),-1);
  }
  if(seen.size!==indices.length/3)throw Error('xatlas omitted source triangles');
  // Indexed topology defines adjacency. A chart boundary carries both UV edge
  // coordinates; no light is copied between the independent front/back sides.
  type Edge={domain:UnwrappedSurfaceDomain;face:number;edge:number;a:number;b:number;uvA:Vec2;uvB:Vec2};
  const edges=new Map<string,Edge[]>();
  for(const domain of domains)for(let i=0;i<domain.triangles.length;i++)for(let e=0;e<3;e++){
   const j=(e+1)%3,a=domain.sourceVertexIndices[i*3+e]!,b=domain.sourceVertexIndices[i*3+j]!;
   const key=domain.side+':'+Math.min(a,b)+':'+Math.max(a,b),u=domain.uvTriangles;
   const item:Edge={domain,face:i,edge:e,a,b,uvA:[u[i*6+e*2]!,u[i*6+e*2+1]!],uvB:[u[i*6+j*2]!,u[i*6+j*2+1]!]};
   const list=edges.get(key)??[];list.push(item);edges.set(key,list);
  }
  for(const list of edges.values()){
   if(list.length>2)throw Error('non-manifold edge cannot provide an unambiguous chart seam');
   if(list.length!==2)continue;
   const [a,b]=list as [Edge,Edge];
   for(const [one,other] of [[a,b],[b,a]] as const){
    const reversed=one.a===other.b;
    one.domain.edgeLinks.push({domainId:one.domain.id,triangleId:one.domain.triangles[one.face]!,edge:one.edge,
     neighborDomainId:other.domain.id,neighborTriangleId:other.domain.triangles[other.face]!,neighborEdge:other.edge,
     uvSeam:one.domain.id!==other.domain.id,uvStart:one.uvA,uvEnd:one.uvB,
     neighborUvStart:reversed?other.uvB:other.uvA,neighborUvEnd:reversed?other.uvA:other.uvB});
   }
  }
  return domains;
 }finally{atlas.delete();}
}
