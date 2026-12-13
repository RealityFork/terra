import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticGLB, StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';

const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const GLB_MAGIC = 0x46546c67;

function align4(value: number): number {
  return (value + 3) & ~3;
}

function makeGlb(document: Record<string, unknown>, payload: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(payload.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, JSON_CHUNK, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, BIN_CHUNK, true);
  glb.set(payload, binHeader + 8);
  return glb;
}

function appendBytes(chunks: Uint8Array[], bytes: Uint8Array, alignment = 4): { offset: number; length: number } {
  const current = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const offset = alignTo(current, alignment);
  if (offset > current) chunks.push(new Uint8Array(offset - current));
  chunks.push(bytes);
  return { offset, length: bytes.byteLength };
}

function alignTo(value: number, alignment: number): number {
  return Math.ceil(value / alignment) * alignment;
}

function floatBytes(values: number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  return bytes;
}

function uint16Bytes(values: number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 2);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setUint16(index * 2, value, true));
  return bytes;
}

function primitiveModeAsset(mode: number, indices?: number[]): { document: Record<string, unknown>; payload: Uint8Array } {
  const chunks: Uint8Array[] = [];
  const positions = appendBytes(chunks, floatBytes([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]));
  const indexView = indices === undefined ? undefined : appendBytes(chunks, uint16Bytes(indices), 2);
  const payload = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0));
  let cursor = 0;
  for (const chunk of chunks) {
    payload.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const document: Record<string, unknown> = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: payload.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: positions.offset, byteLength: positions.length },
      ...(indexView === undefined ? [] : [{ buffer: 0, byteOffset: indexView.offset, byteLength: indexView.length }]),
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      ...(indexView === undefined ? [] : [{ bufferView: 1, componentType: 5123, count: indices!.length, type: 'SCALAR' }]),
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode, ...(indexView === undefined ? {} : { indices: 1 }) }] }],
  };
  return { document, payload };
}

function validAsset(): { document: Record<string, unknown>; payload: Uint8Array } {
  const chunks: Uint8Array[] = [];
  const positionsA = appendBytes(chunks, floatBytes([0, 0, 0, 1, 0, 0, 0, 1, 0]));
  const normalsA = appendBytes(chunks, floatBytes([0, 0, 1, 0, 0, 1, 0, 0, 1]));
  const indicesA = appendBytes(chunks, uint16Bytes([0, 1, 2]), 2);
  const positionsB = appendBytes(chunks, floatBytes([2, 0, 0, 3, 0, 0, 2, 1, 0]));
  const payloadLength = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const payload = new Uint8Array(payloadLength);
  let cursor = 0;
  for (const chunk of chunks) {
    payload.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const document = {
    asset: { version: '2.0', generator: 'synthetic test' },
    buffers: [{ byteLength: payload.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: positionsA.offset, byteLength: positionsA.length },
      { buffer: 0, byteOffset: normalsA.offset, byteLength: normalsA.length },
      { buffer: 0, byteOffset: indicesA.offset, byteLength: indicesA.length },
      { buffer: 0, byteOffset: positionsB.offset, byteLength: positionsB.length },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5123, count: 3, type: 'SCALAR' },
      { bufferView: 3, componentType: 5126, count: 3, type: 'VEC3', min: [2, 0, 0], max: [3, 1, 0] },
    ],
    materials: [{
      name: 'Warm',
      pbrMetallicRoughness: { baseColorFactor: [0.8, 0.4, 0.2, 1], metallicFactor: 0.25, roughnessFactor: 0.6 },
      emissiveFactor: [0.1, 0, 0],
      alphaMode: 'OPAQUE',
      doubleSided: true,
    }],
    meshes: [
      {
        name: 'two surface mesh',
        primitives: [
          { attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 },
          { attributes: { POSITION: 3 } },
        ],
      },
    ],
  };
  return { document, payload };
}

function parsedWith(mutator: (document: Record<string, unknown>) => void): Uint8Array {
  const valid = validAsset();
  const document = structuredClone(valid.document);
  mutator(document);
  return makeGlb(document, valid.payload);
}

function interleavedAsset(includeStride = true): Uint8Array {
  const chunks: Uint8Array[] = [];
  const interleaved: number[] = [];
  for (const [position, normal] of [
    [[0, 0, 0], [0, 0, 1]],
    [[1, 0, 0], [0, 0, 1]],
    [[0, 1, 0], [0, 0, 1]],
  ]) {
    interleaved.push(...position, ...normal);
  }
  const vertices = appendBytes(chunks, floatBytes(interleaved));
  const indices = appendBytes(chunks, uint16Bytes([0, 1, 2]), 2);
  const payload = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0));
  let cursor = 0;
  for (const chunk of chunks) {
    payload.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const vertexView: Record<string, unknown> = {
    buffer: 0,
    byteOffset: vertices.offset,
    byteLength: vertices.length,
  };
  if (includeStride) vertexView.byteStride = 24;
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: payload.byteLength }],
    bufferViews: [
      vertexView,
      { buffer: 0, byteOffset: indices.offset, byteLength: indices.length },
    ],
    accessors: [
      { bufferView: 0, byteOffset: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      { bufferView: 0, byteOffset: 12, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2 }] }],
  };
  return makeGlb(document, payload);
}

test('imports interleaved vertex attributes when the shared view declares byteStride', () => {
  const result = parseStaticGLB(interleavedAsset());
  assert.deepEqual(Array.from(result.primitives[0]!.positions), [0, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.deepEqual(Array.from(result.primitives[0]!.normals ?? []), [0, 0, 1, 0, 0, 1, 0, 0, 1]);
});

test('rejects shared vertex attribute views without byteStride and misaligned vertex offsets', () => {
  assert.throws(() => parseStaticGLB(interleavedAsset(false)), /shared by multiple vertex attribute accessors and must define byteStride/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const accessors = doc.accessors as Array<Record<string, unknown>>;
    accessors.push({ bufferView: 0, byteOffset: 1, componentType: 5121, count: 3, type: 'VEC4' });
    const meshes = doc.meshes as Array<{ primitives: Array<{ attributes: Record<string, number> }> }>;
    meshes[0].primitives[0].attributes.COLOR_0 = 4;
  })), /vertex attribute COLOR_0 accessor.byteOffset must be aligned to four bytes/);
});

test('accepts a sparse POSITION accessor with no base bufferView', () => {
  const valid = validAsset();
  const document = structuredClone(valid.document) as Record<string, unknown>;
  const views = document.bufferViews as Array<Record<string, unknown>>;
  const buffers = document.buffers as Array<Record<string, unknown>>;
  const accessors = document.accessors as Array<Record<string, unknown>>;
  const sparseIndicesOffset = alignTo(valid.payload.byteLength, 4);
  const sparseValuesOffset = alignTo(sparseIndicesOffset + 3, 4);
  const payload = new Uint8Array(sparseValuesOffset + 36);
  payload.set(valid.payload);
  payload.set([0, 1, 2], sparseIndicesOffset);
  payload.set(valid.payload.subarray(0, 36), sparseValuesOffset);
  views.push(
    { buffer: 0, byteOffset: sparseIndicesOffset, byteLength: 3 },
    { buffer: 0, byteOffset: sparseValuesOffset, byteLength: 36 },
  );
  buffers[0].byteLength = payload.byteLength;
  delete accessors[0].bufferView;
  accessors[0].sparse = {
    count: 3,
    indices: { bufferView: views.length - 2, componentType: 5121 },
    values: { bufferView: views.length - 1 },
  };
  const result = parseStaticGLB(makeGlb(document, payload));
  assert.deepEqual(Array.from(result.primitives[0]!.positions), [0, 0, 0, 1, 0, 0, 0, 1, 0]);
});

test('imports two triangle primitives from a synthetic self-contained GLB', () => {
  const valid = validAsset();
  const result = parseStaticGLB(makeGlb(valid.document, valid.payload));

  assert.equal(result.primitives.length, 2);
  const first = result.primitives[0];
  assert.equal(first.meshIndex, 0);
  assert.equal(first.primitiveIndex, 0);
  assert.equal(first.name, 'two surface mesh');
  assert.equal(first.mode, 4);
  assert.deepEqual(Array.from(first.positions), [0, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.deepEqual(Array.from(first.normals ?? []), [0, 0, 1, 0, 0, 1, 0, 0, 1]);
  assert.deepEqual(Array.from(first.indices), [0, 1, 2]);
  assert.deepEqual(first.attributes.POSITION.count, 3);
  assert.equal(first.materialIndex, 0);

  const second = result.primitives[1];
  assert.equal(second.normals, null);
  assert.deepEqual(Array.from(second.indices), [0, 1, 2]);
  assert.deepEqual(Array.from(second.positions), [2, 0, 0, 3, 0, 0, 2, 1, 0]);

  assert.equal(result.materials.length, 1);
  assert.equal(result.materials[0].name, 'Warm');
  assert.deepEqual(
    Array.from(result.materials[0].baseColorFactor).map((value) => Math.round(value * 100) / 100),
    [0.8, 0.4, 0.2, 1],
  );
  assert.equal(result.materials[0].metallicFactor, 0.25);
  assert.equal(result.materials[0].roughnessFactor, 0.6);
  assert.equal(result.materials[0].doubleSided, true);
});

test('imports normalized COLOR_0 and core alpha/double-sided material fields from GLB', () => {
  const valid = validAsset();
  const document = structuredClone(valid.document);
  const colors = new Uint8Array([
    0, 127, 255, 64,
    255, 128, 0, 255,
    10, 20, 30, 40,
  ]);
  const colorOffset = valid.payload.byteLength;
  const payload = new Uint8Array(colorOffset + colors.byteLength);
  payload.set(valid.payload, 0);
  payload.set(colors, colorOffset);

  const buffers = document.buffers as Array<Record<string, unknown>>;
  buffers[0]!.byteLength = payload.byteLength;
  const bufferViews = document.bufferViews as Array<Record<string, unknown>>;
  bufferViews.push({ buffer: 0, byteOffset: colorOffset, byteLength: colors.byteLength });
  const accessors = document.accessors as Array<Record<string, unknown>>;
  accessors.push({
    bufferView: bufferViews.length - 1,
    componentType: 5121,
    normalized: true,
    count: 3,
    type: 'VEC4',
  });
  const meshes = document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number> }> }>;
  meshes[0]!.primitives[0]!.attributes.COLOR_0 = accessors.length - 1;
  const materials = document.materials as Array<Record<string, unknown>>;
  materials[0]!.alphaMode = 'MASK';
  materials[0]!.alphaCutoff = 1.25;
  materials[0]!.doubleSided = true;

  const imported = parseStaticGLB(makeGlb(document, payload));
  assert.deepEqual(
    Array.from(imported.primitives[0]!.attributes.COLOR_0!.values),
    [0, 127 / 255, 1, 64 / 255, 1, 128 / 255, 0, 1, 10 / 255, 20 / 255, 30 / 255, 40 / 255],
  );
  assert.equal(imported.primitives[0]!.attributes.COLOR_0!.normalized, true);
  assert.equal(imported.materials[0]!.alphaMode, 'MASK');
  assert.equal(imported.materials[0]!.alphaCutoff, 1.25);
  assert.equal(imported.materials[0]!.doubleSided, true);
});

test('preserves distinct source mesh and primitive indices', () => {
  const valid = validAsset();
  const document = structuredClone(valid.document);
  const meshes = document.meshes as Array<Record<string, unknown>>;
  meshes.push({
    name: 'second mesh',
    primitives: [{ attributes: { POSITION: 3 }, mode: 4 }],
  });
  const result = parseStaticGLB(makeGlb(document, valid.payload));
  assert.deepEqual(result.primitives.map((primitive) => [primitive.meshIndex, primitive.primitiveIndex, primitive.name]), [
    [0, 0, 'two surface mesh'],
    [0, 1, 'two surface mesh'],
    [1, 0, 'second mesh'],
  ]);
});

test('rejects wrong glTF version, external buffers, and unsupported extensions', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    (doc.asset as Record<string, unknown>).version = '1.0';
  })), /expected 2.0/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    (doc.buffers as Array<Record<string, unknown>>)[0].uri = 'mesh.bin';
  })), /External or data-URI buffers/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.extensionsUsed = ['EXT_mesh_gpu_instancing'];
    doc.extensionsRequired = ['EXT_mesh_gpu_instancing'];
  })), /Unsupported required glTF extension/);
});

test('validates required-extension declarations and rejects unsupported ones under external handling', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.extensionsRequired = [];
  })), /extensionsRequired must contain at least one extension when present/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.extensionsUsed = ['EXT_example', 'EXT_example'];
  })), /extensionsUsed entries must be unique/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.extensionsRequired = ['EXT_example'];
  })), /must also be listed in extensionsUsed/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.extensionsUsed = ['EXT_example', 'EXT_compression'];
    doc.extensionsRequired = ['EXT_example', 'EXT_compression'];
  }), { sceneHandling: 'external', animationHandling: 'external', textureHandling: 'external' }),
  /Unsupported required glTF extension\(s\): EXT_example, EXT_compression/);
});

test('rejects line and point modes, transforms, animation, skin, and morph targets', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const meshes = doc.meshes as Array<{ primitives: Array<Record<string, unknown>> }>;
    meshes[0].primitives[0].mode = 1;
  })), /TRIANGLE_STRIP \(5\), or TRIANGLE_FAN \(6\) is required/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.nodes = [{ mesh: 0, translation: [1, 0, 0] }];
  })), /node transforms are not applied/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.animations = [{}];
  })), /animations are unsupported/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.skins = [{}];
  })), /skins are unsupported/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    doc.nodes = [{ weights: [0.5] }];
  })), /weights morphing is unsupported/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const meshes = doc.meshes as Array<{ primitives: Array<Record<string, unknown>> }>;
    meshes[0].primitives[0].targets = [{ POSITION: 0 }];
  })), /morph targets are unsupported/);
});

test('rejects mismatched attribute counts, invalid material references, and invalid indices', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const accessors = doc.accessors as Array<Record<string, unknown>>;
    accessors[1].count = 2;
  })), /attribute NORMAL count does not match POSITION/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const meshes = doc.meshes as Array<{ primitives: Array<Record<string, unknown>> }>;
    meshes[0].primitives[0].material = 4;
  })), /references missing material/);
  const invalid = validAsset();
  const invalidDocument = structuredClone(invalid.document);
  const invalidIndices = new Uint8Array(invalid.payload);
  new DataView(invalidIndices.buffer).setUint16(72 + 2, 9, true);
  assert.throws(() => parseStaticGLB(makeGlb(invalidDocument, invalidIndices)), /exceeds vertex count/);
});

test('rejects quantized normals without their extension and non-finite vertex values', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const accessors = doc.accessors as Array<Record<string, unknown>>;
    accessors[1].componentType = 5120;
  })), /NORMAL must be a FLOAT VEC3 accessor/);

  const nonFinite = validAsset();
  const payload = new Uint8Array(nonFinite.payload);
  new DataView(payload.buffer).setFloat32(0, Number.NaN, true);
  assert.throws(
    () => parseStaticGLB(makeGlb(nonFinite.document, payload)),
    /POSITION contains a non-finite value/,
  );
});

test('rejects texture-backed and extension-backed materials rather than dropping them', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const materials = doc.materials as Array<Record<string, unknown>>;
    materials[0].normalTexture = { index: 0 };
  })), /normalTexture is unsupported/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const materials = doc.materials as Array<Record<string, unknown>>;
    materials[0].extensions = { KHR_materials_unlit: {} };
  })), /unsupported material extension/);
});

test('wraps invalid material parameters with a static mesh error', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const materials = doc.materials as Array<Record<string, unknown>>;
    materials[0].pbrMetallicRoughness = { metallicFactor: 1.2 };
  })), (error: unknown) => error instanceof StaticMeshError && /between 0 and 1/.test(error.message));
});

test('rejects the reserved maximum value in unsigned primitive indices', () => {
  const chunks: Uint8Array[] = [];
  const coordinates: number[] = [];
  for (let vertex = 0; vertex < 256; vertex += 1) {
    coordinates.push(vertex, vertex % 2, 0);
  }
  const positions = appendBytes(chunks, floatBytes(coordinates));
  const indices = appendBytes(chunks, new Uint8Array([0, 1, 255]), 1);
  const payload = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0));
  let cursor = 0;
  for (const chunk of chunks) {
    payload.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: payload.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: positions.offset, byteLength: positions.length },
      { buffer: 0, byteOffset: indices.offset, byteLength: indices.length },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 256, type: 'VEC3', min: [0, 0, 0], max: [255, 1, 0] },
      { bufferView: 1, componentType: 5121, count: 3, type: 'SCALAR' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
  };
  assert.throws(
    () => parseStaticGLB(makeGlb(document, payload)),
    /reserved maximum value/,
  );
});

test('requires valid POSITION min and max metadata', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const accessors = doc.accessors as Array<Record<string, unknown>>;
    delete accessors[0].min;
  })), /POSITION accessor must define both min and max/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const accessors = doc.accessors as Array<Record<string, unknown>>;
    accessors[0].max = [1, 1, 1];
  })), /POSITION accessor max does not match decoded data/);
});

test('rejects index accessors whose bufferViews declare byteStride', () => {
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const views = doc.bufferViews as Array<Record<string, unknown>>;
    views[2].byteStride = 4;
  })), /index bufferView must not define byteStride/);
});

test('rejects invalid buffer padding and malformed position accessors', () => {
  const valid = validAsset();
  const oversizedPayload = new Uint8Array(valid.payload.byteLength + 4);
  oversizedPayload.set(valid.payload);
  assert.throws(() => parseStaticGLB(makeGlb(valid.document, oversizedPayload)), /more than the allowed three padding bytes/);
  assert.throws(() => parseStaticGLB(parsedWith((doc) => {
    const accessors = doc.accessors as Array<Record<string, unknown>>;
    accessors[0].type = 'VEC2';
  })), /POSITION must be an unnormalized FLOAT VEC3/);
});

test('external scene handling keeps geometry local and continues rejecting skinning', () => {
  const asset = parsedWith((doc) => {
    doc.nodes = [{ mesh: 0, translation: [5, 0, 0] }];
  });
  assert.throws(() => parseStaticGLB(asset), /node transforms are not applied/);
  const result = parseStaticGLB(asset, { sceneHandling: 'external' });
  assert.deepEqual(Array.from(result.primitives[0].positions.slice(0, 3)), [0, 0, 0]);
  const skinned = parsedWith((doc) => {
    doc.nodes = [{ mesh: 0, skin: 0, translation: [5, 0, 0] }];
  });
  assert.throws(() => parseStaticGLB(skinned, { sceneHandling: 'external' }), /skin/);
});

test('converts indexed triangle strips to triangle lists with alternating winding and preserved degenerates', () => {
  const asset = primitiveModeAsset(5, [0, 1, 1, 2, 3]);
  const result = parseStaticGLB(makeGlb(asset.document, asset.payload));
  assert.equal(result.primitives[0]!.mode, 4);
  assert.deepEqual(Array.from(result.primitives[0]!.indices), [0, 1, 1, 1, 1, 2, 1, 2, 3]);
});

test('converts indexed triangle fans and non-indexed strips to the same triangle-list ABI', () => {
  const fan = primitiveModeAsset(6, [3, 0, 1, 2]);
  const fanResult = parseStaticGLB(makeGlb(fan.document, fan.payload));
  assert.deepEqual(Array.from(fanResult.primitives[0]!.indices), [3, 0, 1, 3, 1, 2]);

  const strip = primitiveModeAsset(5);
  const stripResult = parseStaticGLB(makeGlb(strip.document, strip.payload));
  assert.deepEqual(Array.from(stripResult.primitives[0]!.indices), [0, 1, 2, 2, 1, 3]);
});

test('preflights expanded strip index output before reading an oversized index accessor', () => {
  const asset = primitiveModeAsset(5, [0, 1, 2]);
  const accessors = asset.document.accessors as Array<Record<string, unknown>>;
  accessors[1]!.count = 5_592_411;
  assert.throws(
    () => parseStaticGLB(makeGlb(asset.document, asset.payload)),
    /expanded triangle-list indices exceed/,
  );
});

test('continues to reject line and point primitive modes', () => {
  for (const mode of [0, 1, 2, 3]) {
    const asset = primitiveModeAsset(mode);
    assert.throws(() => parseStaticGLB(makeGlb(asset.document, asset.payload)), /unsupported mode/);
  }
});
