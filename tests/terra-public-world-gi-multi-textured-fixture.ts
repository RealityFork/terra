import {parseGLB} from '../src/terra/gltf/glb.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';

/** Receiver plus a two-triangle donor primitive: original triangle 0 is offscreen,
 * and original triangle 1 receives the receiver's deterministic ray. */
export function multiTexturedFixture(png:Uint8Array,options:{
 readonly donorMaterial?:boolean;readonly offset?:number;readonly blocker?:'on'|'off';readonly blockerCopies?:1|2;
}={}):Uint8Array {
 const input=parseGLB(worldGiTexturedFixture(png,{donorMaterial:options.donorMaterial!==false,offset:options.offset}));if(!input.bin)throw Error('missing BIN');
 const doc=structuredClone(input.json) as Record<string,any>;
 const data:Float32Array[]=[
  new Float32Array([4,-.85,1,4.4,-.05,1,4.8,-.85,1, -.4,-.85,1,0,-.05,1,.4,-.85,1]),
  new Float32Array([0,0,-1,0,0,-1,0,0,-1, 0,0,-1,0,0,-1,0,0,-1]),
  new Float32Array([.125,.5,.125,.5,.125,.5, .375,.5,.375,.5,.375,.5]),
 ];
 if(options.blocker){
  const points=options.blocker==='on'?[-.3,-.75,.8,.3,-.75,.8,0,-.5,.8]:[-.3,-.75,.8,0,-.5,.8,.3,-.75,.8];
  const z=options.blocker==='on'?1:-1;
  data.push(new Float32Array(points),new Float32Array([0,0,z,0,0,z,0,0,z]),new Float32Array([.375,.5,.375,.5,.375,.5]));
 }
 const bin=new Uint8Array(input.bin.length+data.reduce((n,a)=>n+a.byteLength,0));bin.set(input.bin);
 let offset=input.bin.length;const ids:number[]=[];
 for(let i=0;i<data.length;i++){
  const a=data[i]!;bin.set(new Uint8Array(a.buffer),offset);doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:a.byteLength});offset+=a.byteLength;
  const vec2=i%3===2,count=i<3?6:3;
  doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType:5126,count,type:vec2?'VEC2':'VEC3',
   ...(i===0?{min:[-.4,-.85,1],max:[4.8,-.05,1]}:i===3?{min:[-.3,-.75,.8],max:[.3,-.5,.8]}:{})});
  ids.push(doc.accessors.length-1);
 }
 doc.meshes[0].primitives[1].attributes={POSITION:ids[0],NORMAL:ids[1],TEXCOORD_0:ids[2]};
 if(options.blocker)for(let i=0;i<(options.blockerCopies??1);i++)doc.meshes[0].primitives.push({
  attributes:{POSITION:ids[3],NORMAL:ids[4],TEXCOORD_0:ids[5]},material:options.donorMaterial===false?0:1});
 doc.buffers[0].byteLength=bin.length;
 const json=new TextEncoder().encode(JSON.stringify(doc)),pad=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+pad+bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,pad,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+pad);bytes.set(json,20);view.setUint32(20+pad,bin.length,true);view.setUint32(24+pad,0x004e4942,true);bytes.set(bin,28+pad);return bytes;
}
