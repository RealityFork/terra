import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildPbrUv0LodFixtureGlb } from './terra-pbr-uv0-lod-fixture.ts';

/** Identical decoded tangents; only source accessor encoding differs. */
export function quantizedTangentGpuFixture(encoding: 'byte' | 'short' | 'float', flat = false): Uint8Array {
  const source = parseGLB(buildPbrUv0LodFixtureGlb());
  if (!source.bin) throw new Error('Missing BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  const accessor = doc.accessors[doc.meshes[0].primitives[0].attributes.TANGENT];
  const sourceView = doc.bufferViews[accessor.bufferView];
  const input = new DataView(source.bin.buffer, source.bin.byteOffset, source.bin.byteLength);
  const stride = encoding === 'byte' ? 4 : encoding === 'short' ? 8 : 16;
  const bin = new Uint8Array(Math.ceil(source.bin.length / 4) * 4 + accessor.count * stride);
  bin.set(source.bin);
  const offset = Math.ceil(source.bin.length / 4) * 4, output = new DataView(bin.buffer);
  // Common signed-byte grid makes FLOAT, BYTE and SHORT independently equivalent.
  for (let i = 0; i < accessor.count; i++) for (let c = 0; c < 4; c++) {
    const raw = input.getFloat32((sourceView.byteOffset ?? 0) + (accessor.byteOffset ?? 0) + i * 16 + c * 4, true);
    const q = Math.round(Math.max(-1, Math.min(1, raw)) * 127);
    if (encoding === 'byte') output.setInt8(offset + i * stride + c, q);
    else if (encoding === 'short') output.setInt16(offset + i * stride + c * 2, Math.round(q / 127 * 32767), true);
    else output.setFloat32(offset + i * stride + c * 4, q / 127, true);
  }
  doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:accessor.count*stride,byteStride:stride});
  doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType:encoding==='byte'?5120:encoding==='short'?5122:5126,
    ...(encoding==='float'?{}:{normalized:true}),count:accessor.count,type:'VEC4'});
  for (const primitive of doc.meshes[0].primitives) primitive.attributes.TANGENT=doc.accessors.length-1;
  doc.nodes[0].translation = [-4, 0, -18]; doc.nodes[1].translation = [4, 0, -18];
  doc.nodes[0].scale = [.65, .65, 1]; doc.nodes[1].scale = [-.65, .65, 1];
  if(flat)doc.materials[0].normalTexture.scale=0;
  if(encoding!=='float'){
    doc.extensionsUsed=[...new Set([...(doc.extensionsUsed??[]),'KHR_mesh_quantization'])];
    doc.extensionsRequired=['KHR_mesh_quantization'];
  }
  doc.buffers[0].byteLength=bin.length;
  const json=new TextEncoder().encode(JSON.stringify(doc)), padded=Math.ceil(json.length/4)*4;
  const bytes=new Uint8Array(28+padded+bin.length), view=new DataView(bytes.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);bytes.fill(32,20,20+padded);bytes.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);bytes.set(bin,28+padded);
  return bytes;
}
