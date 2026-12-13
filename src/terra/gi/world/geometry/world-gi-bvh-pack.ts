import { WORLD_GI_BVH_NODE_BYTES, type WorldGiBvhSnapshot } from './world-gi-bvh-builder.ts';

export interface PackedWorldGiBvh {
 readonly nodes:ArrayBuffer;readonly triangleOrder:ArrayBuffer;readonly instanceOrder:ArrayBuffer;
 readonly geometries:ArrayBuffer;readonly positions:ArrayBuffer;readonly indices:ArrayBuffer;readonly instances:ArrayBuffer;
 readonly tlasRoot:number;readonly bytes:number;
}
/** Copies a validated bounded snapshot into fixed GPU storage ABI; no GPU resources are allocated. */
export function packWorldGiBvh(snapshot:WorldGiBvhSnapshot,limits:{maxBytes:number;maxBufferBytes:number}):PackedWorldGiBvh {
 const fail=(s:string):never=>{throw new RangeError('world GI pack: '+s);};
 if(!snapshot||!limits||!Number.isSafeInteger(limits.maxBytes)||limits.maxBytes<1||limits.maxBytes>128*1024*1024||
    !Number.isSafeInteger(limits.maxBufferBytes)||limits.maxBufferBytes<1)fail('invalid limits');
 const fixed=(view:ArrayBufferView)=>{const b=view.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable)fail('storage must be fixed and unshared');try{new Uint8Array(b,0,0);}catch{fail('detached storage');}};
 if(!(snapshot.nodes instanceof ArrayBuffer)||(snapshot.nodes as ArrayBuffer&{resizable?:boolean}).resizable)fail('invalid node storage');
 if(!(snapshot.triangleOrder instanceof Uint32Array)||!(snapshot.instanceOrder instanceof Uint32Array))fail('invalid order storage');
 fixed(snapshot.triangleOrder);fixed(snapshot.instanceOrder);
 if(!Number.isSafeInteger(snapshot.nodeCount)||snapshot.nodeCount<1||snapshot.nodeCount*WORLD_GI_BVH_NODE_BYTES>snapshot.nodes.byteLength||
    !Number.isSafeInteger(snapshot.tlasRoot)||snapshot.tlasRoot<0||snapshot.tlasRoot>=snapshot.nodeCount||
    !Array.isArray(snapshot.geometries)||!snapshot.geometries.length||!Array.isArray(snapshot.instances)||!snapshot.instances.length)fail('invalid topology');
 const ids=new Map<number,number>();let positionBytes=0,indexBytes=0;
 for(const [i,g] of snapshot.geometries.entries()){
  if(!Number.isSafeInteger(g.geometryId)||g.geometryId<0||g.geometryId>0x7fffffff||ids.has(g.geometryId)||
     !Number.isSafeInteger(g.primitiveId)||g.primitiveId<0||g.primitiveId>0x7fffffff||
     !Number.isSafeInteger(g.materialId)||g.materialId<0||g.materialId>0x7fffffff||typeof g.doubleSided!=='boolean'||
     !(g.positions instanceof Float32Array)||g.positions.length%4||!(g.indices instanceof Uint32Array)||
     !Number.isSafeInteger(g.root)||g.root<0||g.root>=snapshot.nodeCount||
     !Number.isSafeInteger(g.triangleCount)||g.triangleCount<1||g.indices.length!==g.triangleCount*3)fail('invalid geometry');
  fixed(g.positions);fixed(g.indices);
  for(const value of g.positions)if(!Number.isFinite(value)||Math.abs(value)>10000)fail('geometry coordinate out of range');
  for(const index of g.indices)if(index>=g.positions.length/4)fail('invalid index');
  ids.set(g.geometryId,i);positionBytes+=g.positions.byteLength;indexBytes+=g.indices.byteLength;
 }
 const instanceIds=new Set<number>();
 for(const instance of snapshot.instances){
  if(!Number.isSafeInteger(instance.instanceId)||instance.instanceId<0||instance.instanceId>0x7fffffff||instanceIds.has(instance.instanceId)||!ids.has(instance.geometryId)||
     !(instance.model instanceof Float32Array)||instance.model.length!==16||!(instance.inverseModel instanceof Float32Array)||instance.inverseModel.length!==16)fail('invalid instance');
  fixed(instance.model);fixed(instance.inverseModel);instanceIds.add(instance.instanceId);
  for(const m of [instance.model,instance.inverseModel]){for(const value of m)if(!Number.isFinite(value)||Math.abs(value)>10000)fail('instance matrix out of range');
   if(m[3]!==0||m[7]!==0||m[11]!==0||m[15]!==1)fail('non-affine instance');}
  for(let c=0;c<4;c++)for(let r=0;r<4;r++){let v=0;for(let k=0;k<4;k++)v+=instance.model[k*4+r]!*instance.inverseModel[c*4+k]!;
   if(!Number.isFinite(v)||Math.abs(v-(r===c?1:0))>1e-3)fail('instance inverse mismatch');}
 }
 const nodesBytes=snapshot.nodeCount*32,geoBytes=snapshot.geometries.length*32,instBytes=snapshot.instances.length*144;
 const sizes=[nodesBytes,snapshot.triangleOrder.byteLength,snapshot.instanceOrder.byteLength,geoBytes,positionBytes,indexBytes,instBytes];
 const bytes=sizes.reduce((a,b)=>a+b,0);if(!Number.isSafeInteger(bytes)||bytes>limits.maxBytes||sizes.some(size=>size<1||size>limits.maxBufferBytes))fail('storage budget exceeded');
 const nodeView=new DataView(snapshot.nodes);
 for(let id=0;id<snapshot.nodeCount;id++)for(const at of [0,4,8,16,20,24]){const x=nodeView.getFloat32(id*32+at,true);if(!Number.isFinite(x)||Math.abs(x)>10000)fail('node bounds out of range');}
 // Snapshot arrays are mutable: validate reachability, ownership, AABBs and
 // exact leaf coverage before copying; do not trust a prior builder invocation.
 const validationBytes=snapshot.nodeCount+2*snapshot.triangleOrder.length+snapshot.instances.length;
 if(!Number.isSafeInteger(bytes+validationBytes)||bytes+validationBytes>limits.maxBytes)fail('storage and validation budget exceeded');
 const seenNodes=new Uint8Array(snapshot.nodeCount), seenTriangles=new Uint8Array(snapshot.triangleOrder.length), seenInstances=new Uint8Array(snapshot.instances.length);
 const bounds=(id:number)=>{if(id>=snapshot.nodeCount)fail('node index out of range');const o=id*32;return [0,4,8,16,20,24].map(k=>nodeView.getFloat32(o+k,true));};
 const contains=(outer:number[],inner:number[])=>[0,1,2].every(k=>outer[k]!<=inner[k]!&&outer[k+3]!>=inner[k+3]!);
 const visit=(root:number,leaf:(start:number,count:number,box:number[])=>void)=>{
  const stack:Array<{id:number;parent?:number[];depth:number}>=[{id:root,depth:0}];
  while(stack.length){const item=stack.pop()!;if(item.depth>48||item.id>=snapshot.nodeCount||seenNodes[item.id])fail('invalid or cyclic node topology');
   seenNodes[item.id]=1;const box=bounds(item.id);
   if(box.some(value=>!Number.isFinite(value)||Math.abs(value)>10000)||[0,1,2].some(k=>box[k]!>box[k+3]!))fail('invalid node bounds');
   if(item.parent&&!contains(item.parent,box))fail('child escapes parent bounds');
   const at=item.id*32,left=nodeView.getUint32(at+12,true),right=nodeView.getUint32(at+28,true);
   if((left&0x80000000)!==0){if(right<1||right>256)fail('invalid leaf count');leaf(left&0x7fffffff,right,box);}
   else {if(left>=snapshot.nodeCount||right>=snapshot.nodeCount)fail('child index out of range');
    stack.push({id:right,parent:box,depth:item.depth+1},{id:left,parent:box,depth:item.depth+1});}
  }
 };
 for(const g of snapshot.geometries){
  if(!Number.isSafeInteger(g.orderStart)||g.orderStart<0||g.orderStart+g.triangleCount>snapshot.triangleOrder.length)fail('geometry order range');
  const localSeen=new Uint8Array(g.triangleCount);
  visit(g.root,(start,count,box)=>{
   if(start<g.orderStart||start+count>g.orderStart+g.triangleCount)fail('geometry leaf range');
   for(let at=start;at<start+count;at++){
    if(seenTriangles[at])fail('overlapping triangle order');seenTriangles[at]=1;
    const tri=snapshot.triangleOrder[at]!;if(tri>=g.triangleCount||localSeen[tri])fail('invalid triangle order');localSeen[tri]=1;
    for(let corner=0;corner<3;corner++){const index=g.indices[tri*3+corner]!,p=index*4;
     const point=[g.positions[p]!,g.positions[p+1]!,g.positions[p+2]!];
     if(![0,1,2].every(k=>point[k]!>=box[k]!&&point[k]!<=box[k+3]!))fail('triangle escapes leaf bounds');}
   }
  });
  if(localSeen.some(value=>value===0))fail('incomplete triangle coverage');
 }
 visit(snapshot.tlasRoot,(start,count,box)=>{
  if(start+count>snapshot.instanceOrder.length)fail('instance leaf range');
  for(let at=start;at<start+count;at++){
   const index=snapshot.instanceOrder[at]!;
   if(index>=snapshot.instances.length||seenInstances[index])fail('invalid instance order');seenInstances[index]=1;
   const instance=snapshot.instances[index]!,geometry=snapshot.geometries[ids.get(instance.geometryId)!]!,b=bounds(geometry.root),m=instance.model;
   for(let mask=0;mask<8;mask++){const x=b[(mask&1)?3:0]!,y=b[(mask&2)?4:1]!,z=b[(mask&4)?5:2]!;
    const point=[m[0]!*x+m[4]!*y+m[8]!*z+m[12]!,m[1]!*x+m[5]!*y+m[9]!*z+m[13]!,m[2]!*x+m[6]!*y+m[10]!*z+m[14]!];
    if(![0,1,2].every(k=>Number.isFinite(point[k]!)&&point[k]!>=box[k]!&&point[k]!<=box[k+3]!))fail('instance escapes leaf bounds');
   }
  }
 });
 if(seenNodes.some(value=>value===0)||seenTriangles.some(value=>value===0)||seenInstances.some(value=>value===0))fail('incomplete tree coverage');
 const nodes=snapshot.nodes.slice(0,nodesBytes),triangleOrder=snapshot.triangleOrder.slice().buffer,instanceOrder=snapshot.instanceOrder.slice().buffer;
 const geometries=new ArrayBuffer(geoBytes),positions=new ArrayBuffer(positionBytes),indices=new ArrayBuffer(indexBytes),instances=new ArrayBuffer(instBytes);
 const gd=new DataView(geometries),pd=new Float32Array(positions),ix=new Uint32Array(indices),id=new DataView(instances);
 let positionOffset=0,indexOffset=0;
 snapshot.geometries.forEach((g,n)=>{
  const vals=[g.root,positionOffset,indexOffset,g.triangleCount,g.positions.length/4,g.materialId,g.primitiveId,Number(g.doubleSided)];
  vals.forEach((v,k)=>gd.setUint32(n*32+k*4,v,true));pd.set(g.positions,positionOffset*4);ix.set(g.indices,indexOffset);
  positionOffset+=g.positions.length/4;indexOffset+=g.indices.length;
 });
 snapshot.instances.forEach((instance,n)=>{
  for(let k=0;k<16;k++){id.setFloat32(n*144+k*4,instance.model[k]!,true);id.setFloat32(n*144+64+k*4,instance.inverseModel[k]!,true);}
  id.setUint32(n*144+128,ids.get(instance.geometryId)!,true);id.setUint32(n*144+132,instance.instanceId,true);id.setUint32(n*144+136,instance.geometryId,true);
 });
 return {nodes,triangleOrder,instanceOrder,geometries,positions,indices,instances,tlasRoot:snapshot.tlasRoot,bytes};
}
