import { parseGLB } from '../src/terra/gltf/glb.ts';
import { quantizedTangentGpuFixture } from './terra-public-quantized-tangent-fixture.ts';

/** The existing BYTE/SHORT/FLOAT tangent control with a shared optional imported point light. */
export function quantizedTangentLodFixture(kind:'byte'|'short'|'float',flat=false):Uint8Array {
 const parsed=parseGLB(quantizedTangentGpuFixture(kind,flat));if(!parsed.bin)throw new Error('Missing BIN');
 const doc=structuredClone(parsed.json) as Record<string,any>;
 // Exact unit, orthogonal frame survives BYTE/SHORT decoding and the strict LOD eligibility gate.
 const bin=new Uint8Array(parsed.bin),data=new DataView(bin.buffer);
 const primitive=doc.meshes[0].primitives[0],normal=doc.accessors[primitive.attributes.NORMAL],tangent=doc.accessors[primitive.attributes.TANGENT];
 const normalView=doc.bufferViews[normal.bufferView],tangentView=doc.bufferViews[tangent.bufferView];
 for(let i=0;i<normal.count;i++){
  const n=(normalView.byteOffset??0)+(normal.byteOffset??0)+i*(normalView.byteStride??12);
  data.setFloat32(n,0,true);data.setFloat32(n+4,0,true);data.setFloat32(n+8,1,true);
  const t=(tangentView.byteOffset??0)+(tangent.byteOffset??0)+i*(tangentView.byteStride??(kind==='byte'?4:kind==='short'?8:16));
  for(let c=0;c<4;c++){const value=c===0||c===3?1:0;
   if(kind==='byte')data.setInt8(t+c,value*127);else if(kind==='short')data.setInt16(t+c*2,value*32767,true);else data.setFloat32(t+c*4,value,true);}
 }
 doc.extensionsUsed=[...new Set([...(doc.extensionsUsed??[]),'KHR_lights_punctual'])];
 doc.extensions={...doc.extensions,KHR_lights_punctual:{lights:[{type:'point',intensity:150}]}};
 doc.nodes.push({translation:[0,1,-12],extensions:{KHR_lights_punctual:{light:0}}});
 doc.scenes[0].nodes.push(doc.nodes.length-1);
 const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4;
 const out=new Uint8Array(28+padded+parsed.bin.length),view=new DataView(out.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
 view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
 view.setUint32(20+padded,parsed.bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}
