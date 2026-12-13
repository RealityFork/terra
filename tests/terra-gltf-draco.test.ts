import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { parseGLB, type GLTFDocument } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import { decodeTerraDracoGlb, KHR_DRACO_MESH_COMPRESSION as ext } from '../src/terra/gltf/gltf-draco.ts';
import { createTerraDracoDecoder, type TerraDracoModule } from '../src/terra/gltf/gltf-draco-codec.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

const require = createRequire(import.meta.url);
const draco = require('draco3dgltf');
const positions = Float32Array.of(-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0);
const normals = Float32Array.of(0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1);
const indices = Uint32Array.of(0, 1, 2, 2, 1, 3);
const ids = Uint8Array.of(0, 85, 170, 255);

function pack(document: GLTFDocument, data: Uint8Array): Uint8Array<ArrayBuffer> {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(data.length / 4) * 4;
  const bytes = new Uint8Array(28 + jsonLength + binLength);
  const view = new DataView(bytes.buffer);
  const header = [0x46546c67, 2, bytes.length, jsonLength, 0x4e4f534a];
  header.forEach((value, index) => view.setUint32(index * 4, value, true));
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  view.setUint32(20 + jsonLength, binLength, true);
  view.setUint32(24 + jsonLength, 0x004e4942, true);
  bytes.set(data, 28 + jsonLength);
  return bytes;
}

async function fixture() {
  const module = await draco.createEncoderModule({});
  const mesh = new module.Mesh();
  const builder = new module.MeshBuilder();
  const encoder = new module.Encoder();
  const encoded = new module.DracoInt8Array();
  let data: Uint8Array;
  let positionId: number;
  let customId: number;

  try {
    builder.AddFacesToMesh(mesh, 2, indices);
    positionId = builder.AddFloatAttributeToMesh(mesh, module.POSITION, 4, 3, positions);
    customId = builder.AddUInt8Attribute(mesh, module.GENERIC, 4, 1, ids);
    builder.SetNormalizedFlagForAttribute(mesh, customId, true);
    encoder.SetEncodingMethod(module.MESH_SEQUENTIAL_ENCODING);
    const length = encoder.EncodeMeshToDracoBuffer(mesh, encoded);
    assert.ok(length > 0);
    const normalsOffset = Math.ceil(length / 4) * 4;
    data = new Uint8Array(normalsOffset + normals.byteLength);
    for (let i = 0; i < length; i++) data[i] = encoded.GetValue(i);
    data.set(new Uint8Array(normals.buffer), normalsOffset);

    const extension = { bufferView: 0, attributes: { POSITION: positionId, _ID: customId } };
    const primitive = {
      mode: 4,
      attributes: { POSITION: 0, NORMAL: 1, _ID: 2 },
      indices: 3,
      extensions: { [ext]: extension },
    };
    const doc = {
      asset: { version: '2.0' }, extensionsUsed: [ext], extensionsRequired: [ext],
      buffers: [{ byteLength: data.length }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: length },
        { buffer: 0, byteOffset: normalsOffset, byteLength: normals.byteLength },
      ],
      accessors: [
        { componentType: 5126, type: 'VEC3', count: 4, min: [-1, -1, 0], max: [1, 1, 0] },
        { bufferView: 1, componentType: 5126, type: 'VEC3', count: 4 },
        { componentType: 5121, type: 'SCALAR', count: 4, normalized: true },
        { componentType: 5121, type: 'SCALAR', count: 6 },
      ],
      meshes: [{ primitives: [primitive] }],
      nodes: [{ mesh: 0 }], scenes: [{ nodes: [0] }], scene: 0,
    };

    return { doc, data, extension, primitive };
  } finally {
    module.destroy(encoded);
    module.destroy(encoder);
    module.destroy(builder);
    module.destroy(mesh);
  }
}

const createCodec = async () => createTerraDracoDecoder(await draco.createDecoderModule({}) as TerraDracoModule);

test('real Draco WASM decodes indexed geometry, preserves ordinary attributes and normalizes integer accessors', async () => {
  const { doc, data, primitive } = await fixture();
  const input = pack(doc, data);
  let initializations = 0;
  const codec = async () => {
    initializations++;
    return createCodec();
  };
  const output = await decodeTerraDracoGlb(input, codec);
  const { json, bin } = parseGLB(output);
  const imported = parseStaticSceneGLB(output).primitives[0]!;

  assert.deepEqual(imported.positions, positions);
  assert.deepEqual(imported.normals, normals);
  assert.deepEqual(Array.from(imported.indices), Array.from(indices));
  assert.equal(json.extensionsRequired, undefined);
  assert.equal(json.extensionsUsed, undefined);

  const ordinary = (json.meshes as typeof doc.meshes)[0]!.primitives[0]!;
  assert.equal(ordinary.extensions, undefined);
  assert.equal(ordinary.attributes.NORMAL, primitive.attributes.NORMAL);
  assert.deepEqual(Array.from(readAccessor(json, [bin!], ordinary.attributes._ID).values), [0, 1 / 3, 2 / 3, 1]);
  assert.equal(await decodeTerraDracoGlb(output, codec), output);
  assert.equal(initializations, 1);
});

test('real Draco WASM extracts triangle strips with the declared UNSIGNED_SHORT index count', async () => {
  const { doc, data, primitive } = await fixture();
  primitive.mode = 5;
  Object.assign(doc.accessors[3]!, { count: 4, componentType: 5123 });
  const output = await decodeTerraDracoGlb(pack(doc, data), createCodec);
  const imported = parseStaticSceneGLB(output).primitives[0]!;
  const triangles = [Array.from(imported.indices.subarray(0, 3)), Array.from(imported.indices.subarray(3, 6))];
  assert.deepEqual(triangles.map(face => face.sort().join(',')).sort(), ['0,1,2', '1,2,3']);
});

test('optional Draco uses embedded fallback without a codec, and mapped accessors do not overwrite ordinary users', async () => {
  const { doc, data, primitive } = await fixture();
  Object.assign(doc, { extensionsRequired: undefined });
  const positionsOffset = data.length;
  const idOffset = positionsOffset + positions.byteLength;
  const indexOffset = idOffset + 4 * ids.length;
  const withFallback = new Uint8Array(indexOffset + indices.length);
  withFallback.set(data);
  const fallbackPositions = positions.map((value, component) => component % 3 === 2 ? value : -value);
  withFallback.set(new Uint8Array(fallbackPositions.buffer), positionsOffset);
  for (let i = 0; i < ids.length; i++) withFallback[idOffset + 4 * i] = ids[i]!;
  withFallback.set(indices, indexOffset);
  doc.buffers[0]!.byteLength = withFallback.length;
  doc.bufferViews.push(
    { buffer: 0, byteOffset: positionsOffset, byteLength: positions.byteLength },
    { buffer: 0, byteOffset: idOffset, byteLength: 4 * ids.length, byteStride: 4 },
    { buffer: 0, byteOffset: indexOffset, byteLength: indices.length },
  );
  Object.assign(doc.accessors[0]!, { bufferView: 2 });
  Object.assign(doc.accessors[2]!, { bufferView: 3 });
  Object.assign(doc.accessors[3]!, { bufferView: 4 });
  doc.meshes[0]!.primitives.push({ ...primitive, extensions: undefined } as unknown as typeof primitive);
  const input = pack(doc, withFallback);

  assert.equal(await decodeTerraDracoGlb(input), input);
  assert.equal(await decodeTerraDracoGlb(input, async () => { throw new Error('WASM unavailable'); }), input);
  assert.deepEqual(parseStaticSceneGLB(input).primitives[0]!.positions, fallbackPositions);

  const normalized = await decodeTerraDracoGlb(input, createCodec);
  const imported = parseStaticSceneGLB(normalized).primitives;
  assert.deepEqual(imported[0]!.positions, positions);
  assert.deepEqual(imported[1]!.positions, fallbackPositions);
});

test('required payloads, invalid source ranges and oversized plans fail with contextual errors', async () => {
  const { doc, data } = await fixture();
  const input = pack(doc, data);
  await assert.rejects(decodeTerraDracoGlb(input), /requires a Draco decoder/);
  await assert.rejects(decodeTerraDracoGlb(new Uint8Array(64), createCodec, 32), /byte limit/);

  let initializations = 0;
  const codec = async () => { initializations++; return createCodec(); };
  doc.bufferViews[0]!.byteLength = data.length + 1;
  await assert.rejects(decodeTerraDracoGlb(pack(doc, data), codec), /Draco source bufferView exceeds the embedded BIN/);
  doc.bufferViews[0]!.byteLength = 8;
  doc.accessors[0]!.count = doc.accessors[2]!.count = 100_000;
  await assert.rejects(decodeTerraDracoGlb(pack(doc, data), codec, 4096), /Decoded Draco buffers exceed the GLB byte limit/);
  assert.equal(initializations, 0);

  doc.accessors[0]!.count = doc.accessors[2]!.count = 4;
  await assert.rejects(decodeTerraDracoGlb(pack(doc, data), codec), /Draco decoding failed in meshes\[0\]\.primitives\[0\]/);
  assert.equal(initializations, 1);
});
