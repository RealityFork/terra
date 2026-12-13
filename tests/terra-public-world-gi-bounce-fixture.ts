/** Synthetic two-triangle glTF: center receiver + off-axis, facing donor. */
export function publicWorldGiBounceFixture():Uint8Array {
 const arrays=[
  new Float32Array([-1,-.7,0, 1,-.7,0, 0,1.4,0]),
  new Float32Array([0,0,1, 0,0,1, 0,0,1]),
  new Float32Array([-.4,-.85,1, 0,-.05,1, .4,-.85,1]),
  new Float32Array([0,0,-1, 0,0,-1, 0,0,-1])
 ];
 const binary=new Uint8Array(arrays.reduce((sum,a)=>sum+a.byteLength,0));
 let offset=0;const views=arrays.map(a=>{const view={buffer:0,byteOffset:offset,byteLength:a.byteLength};binary.set(new Uint8Array(a.buffer),offset);offset+=a.byteLength;return view;});
 const doc={asset:{version:'2.0'},buffers:[{byteLength:binary.byteLength}],bufferViews:views,
  accessors:arrays.map((_,i)=>({bufferView:i,componentType:5126,count:3,type:'VEC3',...(i===0?{min:[-1,-.7,0],max:[1,1.4,0]}:i===2?{min:[-.4,-.85,1],max:[.4,-.05,1]}:{})})),
  materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.7,.6,1],metallicFactor:0,roughnessFactor:.9}}],
  meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:1},material:0},{attributes:{POSITION:2,NORMAL:3},material:0}]}],
  nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0};
 const json=new TextEncoder().encode(JSON.stringify(doc)),length=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+length+binary.length),d=new DataView(bytes.buffer);
 d.setUint32(0,0x46546c67,true);d.setUint32(4,2,true);d.setUint32(8,bytes.length,true);d.setUint32(12,length,true);d.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+length);bytes.set(json,20);d.setUint32(20+length,binary.length,true);d.setUint32(24+length,0x004e4942,true);bytes.set(binary,28+length);
 return bytes;
}
