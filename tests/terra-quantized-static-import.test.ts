import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { quantizedStaticFixture } from './terra-quantized-static-fixture.ts';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareViewerSceneLoad } from '../src/terra/viewer/viewer-scene-load-preparation.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';

test('opt-in decodes normalized integer positions and normals while preserving dequantization transform', () => {
  const bytes = quantizedStaticFixture();
  assert.throws(() => parseStaticSceneGLB(bytes), /quantization/i);
  const scene = parseStaticSceneGLB(bytes, undefined, { meshQuantizationHandling: 'decode' });
  const primitive = scene.primitives[0]!;
  assert.deepEqual([...primitive.positions], [-1, 0, 0, 1, 0, 0, 0, 1, 0]);
  const normalY = Math.fround(64 / 127);
  assert.deepEqual([...primitive.normals!], [0, normalY, 1, 0, normalY, 1, 0, normalY, 1]);
  const matrix = scene.scene.meshInstances[0]!.node.worldMatrix;
  assert.equal(matrix[0], 2); assert.equal(matrix[5], 3); assert.equal(matrix[12], 10);
  const raw = parseStaticSceneGLB(quantizedStaticFixture({ unnormalized: true }), undefined, { meshQuantizationHandling: 'decode' });
  assert.deepEqual([...raw.primitives[0]!.positions], [-32768, 0, 0, 32767, 0, 0, 0, 32767, 0]);
  for (const positionType of [5120, 5121, 5122, 5123] as const) {
    const decoded = parseStaticSceneGLB(quantizedStaticFixture({ positionType }), undefined, { meshQuantizationHandling: 'decode' });
    const expectedFirst = positionType === 5120 || positionType === 5122 ? -1 : 0;
    assert.deepEqual([...decoded.primitives[0]!.positions], [expectedFirst, 0, 0, 1, 0, 0, 0, 1, 0]);
  }
});

test('viewer imports the decoded quantized static scene without changing node transforms', async () => {
  const source = quantizedStaticFixture();
  const bytes = source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength) as ArrayBuffer;
  const scene = await importViewerGlb(bytes, { gpuMorphEnabled: false, gpuSkinningEnabled: false,
    textureTransformEnabled: false, pbrUv1Enabled: false, normalOcclusionUvEnabled: false,
    maxStorageBufferBindingSize: 1 << 20 });
  assert.deepEqual([...scene.parsed.primitives[0]!.positions], [-1, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.equal(scene.parsed.scene.meshInstances[0]!.node.worldMatrix[12], 10);
  const prepared = prepareViewerSceneLoad({
    parsed: scene.parsed, gltfDocument: scene.gltfDocument, hasAnimations: scene.hasAnimations,
    sceneHasSkins: scene.sceneHasSkins, sceneHasMorphTargets: scene.sceneHasMorphTargets,
    textureTransformEnabled: false, pbrUv1Enabled: false, normalOcclusionUvEnabled: false,
    normalOcclusionPipelineReady: false, normalOcclusionPipelineUnavailableReason: '',
    pbrUv1PipelineReady: false, pbrUv1PipelineUnavailableReason: '',
  });
  assert.deepEqual(prepared.bounds.center, [10, 1.5, 0]);
  assert.equal(prepared.bounds.radius, 2.5);
  const packed = createInterleavedGeometry(scene.parsed.primitives[0]!);
  assert.deepEqual([...packed.vertices.slice(0, 6)], [-1, 0, 0, 0, Math.fround(64 / 127), 1]);
});

function quantizedTangentFixture(type: 5120 | 5121 | 5122, normalized = true, shape = 'VEC4', w = 1, zero = false): Uint8Array {
  const source = parseGLB(quantizedStaticFixture());
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  const short = type === 5122, stride = short ? 8 : 4, max = short ? 32767 : 127, min = short ? -32768 : -128;
  const bin = new Uint8Array(source.bin.length + 3 * stride);
  bin.set(source.bin);
  const view = new DataView(bin.buffer);
  for (let i = 0; i < 3; i++) {
    const vector = zero ? [0, 0, 0, w * max] : [min, 0, Math.floor(max / 2), w * max];
    for (let j = 0; j < 4; j++) {
      const offset = source.bin.length + i * stride + j * (short ? 2 : 1);
      if (short) view.setInt16(offset, vector[j]!, true);
      else if (type === 5121) view.setUint8(offset, Math.max(0, vector[j]!));
      else view.setInt8(offset, vector[j]!);
    }
  }
  doc.buffers[0].byteLength = bin.length;
  doc.bufferViews.push({buffer: 0, byteOffset: source.bin.length, byteLength: 3 * stride, byteStride: stride});
  doc.accessors.push({bufferView: doc.bufferViews.length - 1, componentType: type, normalized, count: 3, type: shape});
  doc.meshes[0].primitives[0].attributes.TANGENT = doc.accessors.length - 1;
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + bin.length), header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true); header.setUint32(4, 2, true); header.setUint32(8, bytes.length, true);
  header.setUint32(12, padded, true); header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + padded); bytes.set(json, 20);
  header.setUint32(20 + padded, bin.length, true); header.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(bin, 28 + padded);
  return bytes;
}

test('quantized BYTE and SHORT tangents retain signed-normalized values and handedness', () => {
  const options = { meshQuantizationHandling: 'decode' } as const;
  for (const type of [5120, 5122] as const) for (const w of [-1, 1]) {
    const scene = parseStaticSceneGLB(quantizedTangentFixture(type, true, 'VEC4', w), undefined, options);
    const tangent = scene.primitives[0]!.attributes.TANGENT!;
    assert.equal(tangent.componentType, type);
    assert.equal(tangent.normalized, true);
    assert.equal(tangent.componentsPerElement, 4);
    const max = type === 5120 ? 127 : 32767;
    for (let i = 0; i < 3; i++) {
      assert.equal(tangent.values[i * 4], -1);
      assert.equal(tangent.values[i * 4 + 1], 0);
      assert.equal(tangent.values[i * 4 + 2], Math.floor(max / 2) / max);
      assert.equal(tangent.values[i * 4 + 3], w);
    }
  }
  assert.throws(() => parseStaticSceneGLB(quantizedTangentFixture(5120, false), undefined, options), /Quantized TANGENT/);
  assert.throws(() => parseStaticSceneGLB(quantizedTangentFixture(5121), undefined, options), /Quantized TANGENT/);
  assert.throws(() => parseStaticSceneGLB(quantizedTangentFixture(5120, true, 'VEC3'), undefined, options), /Quantized TANGENT/);
  assert.throws(() => parseStaticSceneGLB(quantizedTangentFixture(5122, true, 'MAT2'), undefined, options), /Quantized TANGENT/);
  assert.throws(() => parseStaticSceneGLB(quantizedTangentFixture(5120, true, 'VEC4', 0), undefined, options), /handedness/);
  assert.throws(() => parseStaticSceneGLB(quantizedTangentFixture(5122, true, 'VEC4', 1, true), undefined, options), /nonzero/);
});

test('quantization rejects malformed bounds, missing required declaration and unsupported attributes', () => {
  const options = { meshQuantizationHandling: 'decode' } as const;
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ wrongBounds: true }), undefined, options), /min does not match/);
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ required: false }), undefined, options), /extensionsRequired/);
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ tangent: true }), undefined, options), /handedness/);
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ quantUv: true }), undefined, options), /Quantized TEXCOORD/);
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ normalUnsigned: true }), undefined, options), /NORMAL.*FLOAT/);
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ missingStride: true }), undefined, options), /stride/);
  assert.throws(() => parseStaticSceneGLB(quantizedStaticFixture({ morph: true }), undefined, options), /morph/i);
});
