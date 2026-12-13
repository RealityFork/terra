/** 130 independent triangles, one selected receiver (ordinal 65), one
 * unselected receiver (0), a tilted donor (129), and offscreen filler.
 * All faces share one factor-only material; no GLB path is faked. */
export function publicSparseFixture():Uint8Array {return buildSparse();}
export function publicSparseMultiFixture(blocked:boolean):Uint8Array {return buildSparse(blocked);}
function buildSparse(blocked?:boolean):Uint8Array {
 const count=blocked===undefined?130:131;
 const positions=new Float32Array(count*9),normals=new Float32Array(count*9),indices=new Uint16Array(count*3);
 const face=(i:number,xyz:readonly number[],n:readonly number[])=>{positions.set(xyz,i*9);for(let k=0;k<3;k++){normals.set(n,i*9+k*3);indices[i*3+k]=i*3+k;}};
 for(let i=0;i<count;i++){const x=4+i*.03;face(i,[x,3,0,x+.01,3,0,x,3.01,0],[0,0,1]);}
 face(0,[.2,-.6,0,1.4,-.6,0,.8,1.2,0],[0,0,1]);
 face(65,[-1.4,-.6,0,-.2,-.6,0,-.8,1.2,0],[0,0,1]);
 const s=Math.SQRT1_2,y=-s,z=s,n=Math.hypot(1,.2);
 face(129,[-1.25,y-.13,z-.65,-.8,y+.26,z+1.3,-.35,y-.13,z-.65],[0,1/n,-.2/n]);
 if(blocked!==undefined){const by=y+.16,bz=z+.12,a=[-1.1,by-.06,bz+.08],b=[-.5,by-.06,bz+.08],c=[-.8,by+.12,bz-.16];
  face(130,blocked?[...a,...c,...b]:[...a,...b,...c],blocked?[0,-.8,-.6]:[0,.8,.6]);}
 const arrays=[new Uint8Array(positions.buffer),new Uint8Array(normals.buffer),new Uint8Array(indices.buffer)];
 const length=arrays.reduce((sum,a)=>sum+a.byteLength,0),padded=Math.ceil(length/4)*4,binary=new Uint8Array(padded);let offset=0;
 const bufferViews=arrays.map(a=>{const v={buffer:0,byteOffset:offset,byteLength:a.byteLength};binary.set(a,offset);offset+=a.byteLength;return v;});
 const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];for(let i=0;i<positions.length;i++){const axis=i%3;min[axis]=Math.min(min[axis]!,positions[i]!);max[axis]=Math.max(max[axis]!,positions[i]!);}
 const doc={asset:{version:'2.0'},buffers:[{byteLength:length}],bufferViews,
  accessors:[{bufferView:0,componentType:5126,count:count*3,type:'VEC3',min,max},
   {bufferView:1,componentType:5126,count:count*3,type:'VEC3'},{bufferView:2,componentType:5123,count:count*3,type:'SCALAR'}],
  materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.7,.6,1],metallicFactor:0,roughnessFactor:.9}}],
  meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:1},indices:2,material:0}]}],nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0};
 const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,total=28+size+padded,bytes=new Uint8Array(total),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,total,true);view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+size);bytes.set(json,20);view.setUint32(20+size,padded,true);view.setUint32(24+size,0x004e4942,true);bytes.set(binary,28+size);return bytes;
}
