/**
 * Bounded CPU preparation for static opaque world GI. Outputs detached buffers
 * for a future WebGPU traversal; this module does not trace rays or render.
 * Budgets describe logical typed-array payload, not JS heap or elapsed time.
 */
export const WORLD_GI_BVH_NODE_BYTES=32;
export const WORLD_GI_BVH_LEAF_BIT=0x80000000;
export const WORLD_GI_BVH_MAX_DEPTH=48;
/** Synchronous initial limits; larger scenes require a cancellable worker builder. */
export const WORLD_GI_BVH_SYNC_MAX_TRIANGLES=32_768;
export const WORLD_GI_BVH_SYNC_MAX_VERTICES=65_536;
export const WORLD_GI_BVH_SYNC_MAX_INSTANCES=2_048;
export const WORLD_GI_BVH_SYNC_MAX_GEOMETRIES=4_096;
export const WORLD_GI_BVH_SYNC_MAX_BYTES=128*1024*1024;
export interface WorldGiGeometry {
 readonly geometryId:number; readonly primitiveId:number; readonly materialId:number;
 readonly doubleSided:boolean; readonly positions:Float32Array; readonly indices:Uint32Array;
}
export interface WorldGiInstance {
 readonly instanceId:number; readonly geometryId:number;
 readonly model:Float32Array; readonly inverseModel:Float32Array;
}
export interface WorldGiBvhInput {
 readonly geometries:readonly WorldGiGeometry[]; readonly instances:readonly WorldGiInstance[];
 /** Explicit count reported by the caller; BLEND stays in the regular render. */
 readonly excludedBlendDraws:number;
 /** MASK is not approximated by this first opaque-only representation. */
 readonly maskDraws:number;
}
export interface WorldGiBvhLimits {
 readonly maxBytes:number; readonly maxTriangles:number; readonly maxInstances:number;
 readonly maxNodeBufferBytes:number; readonly leafSize?:number;
 /** Upper bound for explicit scans, tree visits and sort comparisons. */
 readonly maxWorkUnits?:number;
}
export interface WorldGiGeometrySnapshot {
 readonly geometryId:number; readonly primitiveId:number; readonly materialId:number; readonly doubleSided:boolean;
 readonly positions:Float32Array; readonly indices:Uint32Array; readonly root:number;
 readonly orderStart:number; readonly triangleCount:number;
}
export interface WorldGiInstanceSnapshot {
 readonly instanceId:number; readonly geometryId:number; readonly model:Float32Array; readonly inverseModel:Float32Array;
}
export interface WorldGiBvhSnapshot {
 readonly nodes:ArrayBuffer; readonly nodeCount:number; readonly triangleOrder:Uint32Array;
 readonly instanceOrder:Uint32Array; readonly geometries:readonly WorldGiGeometrySnapshot[];
 readonly instances:readonly WorldGiInstanceSnapshot[]; readonly tlasRoot:number;
 readonly excludedBlendDraws:number; readonly logicalBytesUpperBound:number;
}
const LEAF= WORLD_GI_BVH_LEAF_BIT;
function fail(message:string):never {throw new RangeError('world GI BVH: '+message);}
function integer(value:number,label:string,max=0x7fffffff):void {
 if(!Number.isSafeInteger(value)||value<0||value>max)fail('invalid '+label);
}
function finite(value:number,label:string):void {if(!Number.isFinite(value))fail('non-finite '+label);}
function stableBuffer(array:Float32Array|Uint32Array,label:string):void {
 const buffer=array.buffer;
 if(!(buffer instanceof ArrayBuffer)||(buffer as ArrayBuffer & {resizable?:boolean}).resizable===true)fail(label+' must use a fixed unshared buffer');
 try { new Uint8Array(buffer,0,0); } catch { fail(label+' has detached buffer'); }
}
function f32Neighbor(value:number,up:boolean):number {
 const f=Math.fround(value);if(!Number.isFinite(f))fail('bounds exceed f32');
 if((up&&f>=value)||(!up&&f<=value))return f;
 const buf=new ArrayBuffer(4),floats=new Float32Array(buf),bits=new Uint32Array(buf);floats[0]=f;
 if(f===0)bits[0]=up?1:0x80000001;else bits[0]=bits[0]!+((f>0)===up?1:-1);
 const result=floats[0]!;if(!Number.isFinite(result))fail('bounds overflow');return result;
}
function checkedAdd(a:number,b:number):number {const n=a+b;if(!Number.isSafeInteger(n))fail('size overflow');return n;}
function checkedMul(a:number,b:number):number {const n=a*b;if(!Number.isSafeInteger(n))fail('size overflow');return n;}
type Bounds=[number,number,number,number,number,number];
function empty():Bounds{return [Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];}
function add(b:Bounds,x:number,y:number,z:number){b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.min(b[2],z);b[3]=Math.max(b[3],x);b[4]=Math.max(b[4],y);b[5]=Math.max(b[5],z);}
function matrixCheck(m:Float32Array,inv:Float32Array){
 if(!(m instanceof Float32Array)||!(inv instanceof Float32Array))fail('matrix must be f32 mat4');
 stableBuffer(m,'matrix');stableBuffer(inv,'inverse matrix');
 if(m.length!==16||inv.length!==16)fail('matrix must be f32 mat4');
 for(const v of [...m,...inv])finite(v,'matrix');
 for(const a of [m,inv])if(a[3]!==0||a[7]!==0||a[11]!==0||a[15]!==1)fail('non-affine matrix');
 for(let col=0;col<4;col++)for(let row=0;row<4;row++){
  let sum=0;for(let k=0;k<4;k++)sum+=m[k*4+row]!*inv[col*4+k]!;
  if(!Number.isFinite(sum)||Math.abs(sum-(row===col?1:0))>1e-3)fail('invalid inverse matrix');
 }
}
/** Box transform includes an explicit conservative f32 arithmetic envelope.
 * It covers standard f32 multiply/add rounding; shader fast-math/FTZ remains
 * an integration condition and must be independently validated before use. */
function transformBounds(b:Bounds,m:Float32Array):Bounds {
 const out=empty();const eps=2**-23;
 for(let mask=0;mask<8;mask++){
  const p=[b[(mask&1)?3:0]!,b[(mask&2)?4:1]!,b[(mask&4)?5:2]!],q:number[]=[],margin:number[]=[];
  for(let row=0;row<3;row++){
   const terms=[m[row]!*p[0]!,m[4+row]!*p[1]!,m[8+row]!*p[2]!,m[12+row]!];
   const value=terms.reduce((a,v)=>a+v,0),sum=terms.reduce((a,v)=>a+Math.abs(v),0);
   finite(value,'transformed bounds');finite(sum,'transform envelope');
   q.push(value);margin.push((sum+1)*eps*32);
  }
  add(out,q[0]!-margin[0]!,q[1]!-margin[1]!,q[2]!-margin[2]!);
  add(out,q[0]!+margin[0]!,q[1]!+margin[1]!,q[2]!+margin[2]!);
 }
 return out;
}
export function buildWorldGiBvh(input:WorldGiBvhInput,limits:WorldGiBvhLimits):WorldGiBvhSnapshot {
 return buildWorldGiBvhInternal(input,limits,false);
}
/** Worker-only entry: terminate the worker to cancel; do not invoke on the UI thread. */
export function buildWorldGiBvhInWorker(input:WorldGiBvhInput,limits:WorldGiBvhLimits):WorldGiBvhSnapshot {
 if(typeof document!=='undefined')fail('worker builder cannot run on the UI thread');
 return buildWorldGiBvhInternal(input,limits,true);
}
function buildWorldGiBvhInternal(input:WorldGiBvhInput,limits:WorldGiBvhLimits,worker:boolean):WorldGiBvhSnapshot {
 if(!input||!Array.isArray(input.geometries)||!Array.isArray(input.instances)||!limits)fail('invalid input');
 for(const [label,n] of Object.entries({maxBytes:limits.maxBytes,maxTriangles:limits.maxTriangles,maxInstances:limits.maxInstances,maxNodeBufferBytes:limits.maxNodeBufferBytes,excludedBlendDraws:input.excludedBlendDraws,maskDraws:input.maskDraws}))integer(n,label);
 if(input.maskDraws!==0)fail('MASK is unsupported; no opaque approximation');
 const leaf=limits.leafSize??8;integer(leaf,'leafSize',256);if(leaf<1)fail('leafSize must be positive');
 const workLimit=limits.maxWorkUnits??(worker?1_000_000_000:20_000_000);integer(workLimit,'maxWorkUnits',2_000_000_000);
 let work=0;function charge(n:number){work=checkedAdd(work,n);if(work>workLimit)fail('work budget exceeded');}
 if(!input.geometries.length||!input.instances.length)fail('empty opaque geometry');
 if(input.geometries.length>(worker?65_536:WORLD_GI_BVH_SYNC_MAX_GEOMETRIES))fail('geometry cap exceeded');
 if(input.instances.length>limits.maxInstances||input.instances.length>(worker?65_536:WORLD_GI_BVH_SYNC_MAX_INSTANCES))fail('instance cap exceeded');
 let triCount=0,vertexCount=0,positionBytes=0,indexBytes=0;
 const identities=new Map<number,WorldGiGeometry>(),instanceIds=new Set<number>();
 for(const g of input.geometries){
  integer(g.geometryId,'geometryId');integer(g.primitiveId,'primitiveId');integer(g.materialId,'materialId');
  if(typeof g.doubleSided!=='boolean'||identities.has(g.geometryId))fail('invalid or duplicate geometry');
  if(!(g.positions instanceof Float32Array)||!(g.indices instanceof Uint32Array))fail('invalid triangle arrays');
  stableBuffer(g.positions,'positions');stableBuffer(g.indices,'indices');
  if(g.positions.length%3||!g.indices.length||g.indices.length%3)fail('invalid triangle arrays');
  const n=g.indices.length/3;triCount=checkedAdd(triCount,n);vertexCount=checkedAdd(vertexCount,g.positions.length/3);
  if(triCount>(worker?8_000_000:WORLD_GI_BVH_SYNC_MAX_TRIANGLES)||vertexCount>(worker?12_000_000:WORLD_GI_BVH_SYNC_MAX_VERTICES))fail(worker?'worker geometry cap exceeded':'synchronous geometry cap exceeded');
  charge(g.positions.length+g.indices.length);
  positionBytes=checkedAdd(positionBytes,checkedMul(g.positions.length/3,16));indexBytes=checkedAdd(indexBytes,g.indices.byteLength);
  for(const v of g.positions)finite(v,'position');
  for(const v of g.indices)if(v>=g.positions.length/3)fail('index out of bounds');
  identities.set(g.geometryId,g);
 }
 if(triCount>limits.maxTriangles||triCount>=LEAF)fail('triangle cap exceeded');
 for(const inst of input.instances){
  integer(inst.instanceId,'instanceId');integer(inst.geometryId,'geometryId');
  if(instanceIds.has(inst.instanceId)||!identities.has(inst.geometryId))fail('duplicate instance or unknown geometry');
  instanceIds.add(inst.instanceId);matrixCheck(inst.model,inst.inverseModel);
 }
 // Median splitting: a leaf below a split has at least floor((leaf+1)/2)
 // entries. Count each tree separately; no data-dependent allocation needed.
 const maxNodesFor=(n:number)=>n<=leaf?1:checkedAdd(checkedMul(Math.floor(n/Math.floor((leaf+1)/2)),2),-1);
 let maxNodes=maxNodesFor(input.instances.length);
 for(const g of input.geometries)maxNodes=checkedAdd(maxNodes,maxNodesFor(g.indices.length/3));
 const nodeBytes=checkedMul(maxNodes,WORLD_GI_BVH_NODE_BYTES);
 if(maxNodes>=LEAF||nodeBytes>limits.maxNodeBufferBytes)fail('node buffer limit exceeded');
 // order arrays, output indexed geometry, detached matrices; f64 centroids and
 // scratch bounds included. JS engine overhead/sort implementation is not a heap cap.
 let required=checkedAdd(nodeBytes,checkedAdd(positionBytes,indexBytes));
 required=checkedAdd(required,checkedMul(triCount,4+24));
 required=checkedAdd(required,checkedMul(input.instances.length,4+128+48+24));
 if(worker){for(const g of input.geometries)required=checkedAdd(required,checkedAdd(g.positions.byteLength,g.indices.byteLength));required=checkedAdd(required,checkedMul(input.instances.length,128));}
 if(required>limits.maxBytes||required>(worker?1024*1024*1024:WORLD_GI_BVH_SYNC_MAX_BYTES))fail('logical budget exceeded');
 // Precharge packing, triangle centroid generation, node offset fix-up, and instance setup.
 charge(checkedAdd(checkedAdd(vertexCount,triCount),checkedAdd(maxNodes,input.instances.length)));
 const nodes=new ArrayBuffer(nodeBytes),dv=new DataView(nodes),triangleOrder=new Uint32Array(triCount),instanceOrder=new Uint32Array(input.instances.length);
 let nextNode=0,triangleOffset=0;
 function build(order:Uint32Array,centers:Float64Array,first:number,count:number,boundsOf:(i:number)=>Bounds,depth:number):number {
  if(depth>WORLD_GI_BVH_MAX_DEPTH)fail('tree depth cap exceeded');
  const id=nextNode++,bound=empty(),cb=empty();
  charge(count);
  for(let k=first;k<first+count;k++){const item=order[k]!,b=boundsOf(item);add(bound,b[0],b[1],b[2]);add(bound,b[3],b[4],b[5]);add(cb,centers[item*3]!,centers[item*3+1]!,centers[item*3+2]!);}
  let left:number,right:number;
  if(count<=leaf){left=(LEAF|first)>>>0;right=count;}
  else {
   const widths=[cb[3]-cb[0],cb[4]-cb[1],cb[5]-cb[2]],axis=widths.indexOf(Math.max(...widths));
   order.subarray(first,first+count).sort((a,b)=>{charge(1);return centers[a*3+axis]!-centers[b*3+axis]!||a-b;});
   const half=Math.floor(count/2);left=build(order,centers,first,half,boundsOf,depth+1);right=build(order,centers,first+half,count-half,boundsOf,depth+1);
  }
  const offset=id*WORLD_GI_BVH_NODE_BYTES;
  for(let k=0;k<3;k++){dv.setFloat32(offset+k*4,f32Neighbor(bound[k]!,false),true);dv.setFloat32(offset+16+k*4,f32Neighbor(bound[k+3]!,true),true);}
  dv.setUint32(offset+12,left,true);dv.setUint32(offset+28,right,true);return id;
 }
 const geometries:WorldGiGeometrySnapshot[]=[],localBounds=new Map<number,Bounds>();
 for(const g of input.geometries){
  const n=g.indices.length/3,packed=new Float32Array(g.positions.length/3*4),indices=g.indices.slice(),centers=new Float64Array(n*3);
  for(let i=0;i<g.positions.length/3;i++)packed.set(g.positions.subarray(i*3,i*3+3),i*4);
  const slice=triangleOrder.subarray(triangleOffset,triangleOffset+n);
  const triangleBounds=(i:number):Bounds=>{const b=empty();for(let j=0;j<3;j++){const v=indices[i*3+j]!;add(b,packed[v*4]!,packed[v*4+1]!,packed[v*4+2]!);}return b;};
  for(let i=0;i<n;i++){slice[i]=i;const b=triangleBounds(i);for(let k=0;k<3;k++)centers[i*3+k]=(b[k]!+b[k+3]!)*.5;}
  // Each leaf start must index the global triangleOrder array.
  const root=build(slice,centers,0,n,triangleBounds,0);
  const adjust=(id:number)=>{const at=id*32,a=dv.getUint32(at+12,true);if(a&LEAF)dv.setUint32(at+12,((a&0x7fffffff)+triangleOffset|LEAF)>>>0,true);else{adjust(a);adjust(dv.getUint32(at+28,true));}};adjust(root);
  const off=root*32;localBounds.set(g.geometryId,[dv.getFloat32(off,true),dv.getFloat32(off+4,true),dv.getFloat32(off+8,true),dv.getFloat32(off+16,true),dv.getFloat32(off+20,true),dv.getFloat32(off+24,true)]);
  geometries.push({geometryId:g.geometryId,primitiveId:g.primitiveId,materialId:g.materialId,doubleSided:g.doubleSided,positions:packed,indices,root,orderStart:triangleOffset,triangleCount:n});triangleOffset+=n;
 }
 const instances=input.instances.map(inst=>({instanceId:inst.instanceId,geometryId:inst.geometryId,model:inst.model.slice(),inverseModel:inst.inverseModel.slice()}));
 const instanceBounds=instances.map(inst=>transformBounds(localBounds.get(inst.geometryId)!,inst.model)),centers=new Float64Array(instances.length*3);
 for(let i=0;i<instances.length;i++){instanceOrder[i]=i;const b=instanceBounds[i]!;for(let k=0;k<3;k++)centers[i*3+k]=(b[k]!+b[k+3]!)*.5;}
 const tlasRoot=build(instanceOrder,centers,0,instances.length,i=>instanceBounds[i]!,0);
 return {nodes,nodeCount:nextNode,triangleOrder,instanceOrder,geometries,instances,tlasRoot,excludedBlendDraws:input.excludedBlendDraws,logicalBytesUpperBound:required};
}
