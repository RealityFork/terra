import test from 'node:test';
import assert from 'node:assert/strict';
import { GLBError, parseGLB } from '../src/terra/gltf/glb.ts';

const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const UNKNOWN_CHUNK = 0x12345678;
const MAGIC = 0x46546c67;

interface Chunk {
  type: number;
  bytes: Uint8Array;
}

function padded(bytes: Uint8Array, fill = 0): Uint8Array {
  const size = Math.ceil(bytes.byteLength / 4) * 4;
  const result = new Uint8Array(size);
  result.fill(fill);
  result.set(bytes);
  return result;
}

function chunk(type: number, bytes: Uint8Array): Chunk {
  return { type, bytes: padded(bytes, type === JSON_CHUNK ? 0x20 : 0) };
}

function makeGLB(chunks: Chunk[]): Uint8Array {
  const totalLength = 12 + chunks.reduce((sum, item) => sum + 8 + item.bytes.byteLength, 0);
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);

  let offset = 12;
  for (const item of chunks) {
    view.setUint32(offset, item.bytes.byteLength, true);
    view.setUint32(offset + 4, item.type, true);
    bytes.set(item.bytes, offset + 8);
    offset += 8 + item.bytes.byteLength;
  }
  return bytes;
}

function jsonChunk(value: unknown = { asset: { version: '2.0' } }): Chunk {
  return chunk(JSON_CHUNK, new TextEncoder().encode(JSON.stringify(value)));
}

function replaceUint32(bytes: Uint8Array, offset: number, value: number): Uint8Array {
  const copy = bytes.slice();
  new DataView(copy.buffer).setUint32(offset, value, true);
  return copy;
}

test('reads JSON and an optional BIN chunk from a GLB 2.0 container', () => {
  const source = new Uint8Array([1, 2, 3, 0]);
  const result = parseGLB(makeGLB([jsonChunk(), chunk(BIN_CHUNK, source)]));

  assert.deepEqual(result.json, { asset: { version: '2.0' } });
  assert.deepEqual(result.bin, source);
});

test('reads JSON without a BIN chunk and accepts a Uint8Array view with an offset', () => {
  const glb = makeGLB([jsonChunk()]);
  const wrapped = new Uint8Array(glb.byteLength + 6);
  wrapped.set(glb, 3);

  const result = parseGLB(wrapped.subarray(3, 3 + glb.byteLength));
  assert.deepEqual(result.json, { asset: { version: '2.0' } });
  assert.equal('bin' in result, false);
});

test('rejects a bad magic signature, unsupported version, and mismatched total length', () => {
  const valid = makeGLB([jsonChunk()]);
  assert.throws(() => parseGLB(replaceUint32(valid, 0, 0)), GLBError);
  assert.throws(() => parseGLB(replaceUint32(valid, 4, 1)), /Unsupported GLB version 1/);
  assert.throws(() => parseGLB(replaceUint32(valid, 8, valid.byteLength - 4)), /length mismatch/);
  assert.throws(() => parseGLB(new Uint8Array(11)), /shorter than the 12-byte header/);
});

test('rejects malformed JSON and a JSON root that is not an object', () => {
  const malformed = chunk(JSON_CHUNK, padded(new TextEncoder().encode('{ bad')));
  const arrayRoot = jsonChunk([]);
  assert.throws(() => parseGLB(makeGLB([malformed])), /Invalid JSON in GLB JSON chunk/);
  assert.throws(() => parseGLB(makeGLB([arrayRoot])), /must contain a JSON object/);
});

test('rejects invalid chunk structure, order, and duplicate known chunks', () => {
  const firstJson = jsonChunk();
  const bin = chunk(BIN_CHUNK, new Uint8Array([7, 8, 9, 0]));

  assert.throws(() => parseGLB(makeGLB([bin])), /first GLB chunk must be JSON/);
  assert.throws(() => parseGLB(makeGLB([firstJson, chunk(UNKNOWN_CHUNK, new Uint8Array(0)), bin])), /BIN chunk must be the second/);
  assert.throws(() => parseGLB(makeGLB([firstJson, jsonChunk()])), /exactly one JSON chunk/);
  assert.throws(() => parseGLB(makeGLB([firstJson, bin, bin])), /at most one BIN chunk/);
});

test('skips repeated unknown chunks after JSON, per GLB forward compatibility rules', () => {
  const marker = new Uint8Array([9, 8, 7, 6]);
  const result = parseGLB(makeGLB([
    jsonChunk(),
    chunk(UNKNOWN_CHUNK, marker),
    chunk(UNKNOWN_CHUNK, marker),
  ]));

  assert.deepEqual(result.json, { asset: { version: '2.0' } });
  assert.equal('bin' in result, false);
});

test('rejects a chunk with a misaligned length or a truncated payload', () => {
  const valid = makeGLB([jsonChunk()]);
  const misaligned = replaceUint32(valid, 12, 3);
  const beyondEnd = replaceUint32(valid, 12, valid.byteLength);

  assert.throws(() => parseGLB(misaligned), /not aligned to 4 bytes/);
  assert.throws(() => parseGLB(beyondEnd), /extends beyond the declared GLB length/);
});
