import assert from 'node:assert/strict';
import test from 'node:test';
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import { MeshoptEncoder } from 'meshoptimizer/encoder';
import { decodeTerraMeshoptGlb, EXT_MESHOPT_COMPRESSION as ext } from '../src/terra/gltf/gltf-meshopt.ts';
import { parseGLB, type GLTFDocument } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveLocalGltfFilesToGlb } from '../src/terra/gltf/gltf-local-files.ts';

function glb(document: GLTFDocument, data: Uint8Array): Uint8Array<ArrayBuffer> {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLen = (json.length+3)&~3, binLen = (data.length+3)&~3;
  const out = new Uint8Array(28+jsonLen+binLen);
  const view = new DataView(out.buffer);
  [0x46546c67,2,out.length,jsonLen,0x4e4f534a].forEach((v,i)=>view.setUint32(4*i,v,true));
  view.setUint32(20+jsonLen,binLen,true);
  view.setUint32(24+jsonLen,0x004e4942,true);
  out.fill(32,20,20+jsonLen);out.set(json,20);out.set(data,28+jsonLen);
  return out;
}
async function fixture() {
  await MeshoptEncoder.ready;
  const positions = Float32Array.of(-1,-1,0,1,-1,0,0,1,0);
  const normals=Float32Array.of(0,0,1,0,0,1,0,0,1);
  const index=Uint16Array.of(0,1,2);
  const vb=MeshoptEncoder.encodeGltfBuffer(new Uint8Array(positions.buffer),3,12,'ATTRIBUTES');
  const ib=MeshoptEncoder.encodeGltfBuffer(new Uint8Array(index.buffer),3,2,'TRIANGLES');
  const indexOffset=(vb.length+3)&~3, normalOffset=(indexOffset+ib.length+3)&~3;
  const data=new Uint8Array(normalOffset+normals.byteLength);
  data.set(vb);data.set(ib,indexOffset);data.set(new Uint8Array(normals.buffer),normalOffset);
  const document = {
    asset:{version:'2.0'},extensionsUsed:[ext],extensionsRequired:[ext],
    buffers:[{byteLength:data.length},{byteLength:42,extensions:{[ext]:{fallback:true}}}],
    bufferViews:[
      {buffer:1,byteLength:36,extensions:{[ext]:{buffer:0,byteLength:vb.length,byteStride:12,count:3,mode:'ATTRIBUTES'}}},
      {buffer:1,byteOffset:36,byteLength:6,extensions:{[ext]:{buffer:0,byteOffset:indexOffset,byteLength:ib.length,byteStride:2,count:3,mode:'TRIANGLES'}}},
      {buffer:0,byteOffset:normalOffset,byteLength:36},
    ],
    accessors:[
      {bufferView:0,componentType:5126,type:'VEC3',count:3,min:[-1,-1,0],max:[1,1,0]},
      {bufferView:1,componentType:5123,type:'SCALAR',count:3},
      {bufferView:2,componentType:5126,type:'VEC3',count:3},
    ],
    meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:2},indices:1}]}],
    nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0,
  };
  return {document,data,positions,normals};
}

test('self-contained Meshopt GLB imports using real WASM, with compressed positions/indices and ordinary normals', async () => {
  const {document,data,positions,normals}=await fixture();
  const compressed=glb(document,data);
  let initialized=0;
  const codec=async()=>{initialized++;return MeshoptDecoder;};
  const decoded=await decodeTerraMeshoptGlb(compressed,codec);
  const primitive=parseStaticSceneGLB(decoded).primitives[0]!;
  assert.deepEqual(primitive.positions,positions);
  assert.deepEqual(primitive.normals,normals);
  assert.deepEqual(Array.from(primitive.indices),[0,1,2]);
  assert.equal(parseGLB(decoded).json.extensionsRequired,undefined);
  assert.equal(await decodeTerraMeshoptGlb(decoded,codec),decoded);
  assert.equal(initialized,1);
});

test('invalid Meshopt ranges and excessive decoded size are rejected before calling a codec', async () => {
  const {document,data}=await fixture();
  const count=100_000;
  Object.assign(document.buffers[1]!,{byteLength:12*count+6});
  Object.assign(document.bufferViews[0]!,{byteLength:12*count});
  document.bufferViews[0]!.extensions![ext]!.count=count;
  let calls=0;
  const codec={supported:true,ready:Promise.resolve(),decodeGltfBuffer(){calls++;}};
  await assert.rejects(decodeTerraMeshoptGlb(glb(document,data),codec,4096),/byte limit/);
  document.bufferViews[0]!.extensions![ext]!.byteLength=data.length+1;
  await assert.rejects(decodeTerraMeshoptGlb(glb(document,data),codec),/compressed data/);
  assert.equal(calls,0);
});

test('local glTF imports Meshopt geometry from an external BIN and preserves ordinary views', async () => {
  const { document, data, positions, normals } = await fixture();
  Object.assign(document.buffers[0]!, { uri: 'data/geometry.bin' });
  const source = new Blob([JSON.stringify(document)]);
  const files = [{ path: 'models/data/geometry.bin', blob: new Blob([data]) }];
  await assert.rejects(resolveLocalGltfFilesToGlb(source, files), /required.*Meshopt decoder/);
  const decoded = await resolveLocalGltfFilesToGlb(source, files, {
    gltfPath: 'models/scene.gltf',
    meshoptDecoder: async () => MeshoptDecoder,
  });
  const primitive = parseStaticSceneGLB(decoded).primitives[0]!;
  assert.deepEqual(primitive.positions, positions);
  assert.deepEqual(primitive.normals, normals);
  assert.deepEqual(Array.from(primitive.indices), [0, 1, 2]);
  assert.equal(parseGLB(decoded).json.extensionsRequired, undefined);
});

test('local glTF uses optional Meshopt fallback bytes without reading a compressed-only buffer', async () => {
  const { document, data, positions, normals } = await fixture();
  Object.assign(document.buffers[0]!, { uri: 'compressed.bin' });
  Object.assign(document.buffers[1]!, { uri: 'fallback.bin' });
  Object.assign(document.bufferViews[2]!, { buffer: 2, byteOffset: 0 });
  document.buffers.push({ byteLength: normals.byteLength });
  Object.assign(document.buffers[2]!, { uri: 'normals.bin' });
  const { extensionsRequired: _required, ...optionalDocument } = document;
  const fallback = new Uint8Array(42);
  fallback.set(new Uint8Array(positions.buffer), 0);
  fallback.set(new Uint8Array(Uint16Array.of(0, 1, 2).buffer), 36);
  const files = [
    { path: 'fallback.bin', blob: new Blob([fallback]) },
    { path: 'normals.bin', blob: new Blob([data.subarray(-normals.byteLength)]) },
  ];
  const decoded = await resolveLocalGltfFilesToGlb(new Blob([JSON.stringify(optionalDocument)]), files);
  const primitive = parseStaticSceneGLB(decoded).primitives[0]!;
  assert.deepEqual(primitive.positions, positions);
  assert.deepEqual(primitive.normals, normals);
  assert.deepEqual(Array.from(primitive.indices), [0, 1, 2]);
});
