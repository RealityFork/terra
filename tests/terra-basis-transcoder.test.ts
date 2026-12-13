import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { createTerraBasisTranscoder, type TerraBasisModule } from '../src/terra/materials/basis-transcoder.ts';
import { parseKtx2Basis, selectKtx2TranscodeTarget } from '../src/terra/materials/ktx2.ts';

const colors = [[64, 128, 255, 131], [133, 68, 184, 93], [200, 156, 80, 33]];

function createUastcMipFixture(): Uint8Array<ArrayBuffer> {
  // One solid-color UASTC block (mode 8) per level, stored in reverse mip order.
  const bytes = new Uint8Array(256);
  const view = new DataView(bytes.buffer);
  const set32 = (offset: number, value: number) => view.setUint32(offset, value, true);
  bytes.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  [0, 1, 4, 4, 0, 0, 1, colors.length, 0, 152, 44].forEach((value, i) => set32(12 + i * 4, value));
  const dfd = 152;
  set32(dfd, 44);
  set32(dfd + 8, (40 << 16) | 2);
  bytes.set([166, 1, 2, 0, 3, 3, 0, 0, 16], dfd + 12);
  bytes.set([127, 3], dfd + 30);
  set32(dfd + 40, 255);
  for (const [mip, color] of colors.entries()) {
    const level = 80 + mip * 24;
    const offset = 240 - mip * 16;
    set32(level, offset);
    set32(level + 8, 16);
    set32(level + 16, 16);
    let block = 0x17n;
    for (const [index, channel] of color.entries()) {
      block |= BigInt(channel) << BigInt(5 + 8 * index);
    }
    view.setBigUint64(offset, block, true);
  }
  return bytes;
}

test('standalone Basis WASM transcodes UASTC mip levels with the expected channels and layout', async () => {
  const path = 'three/examples/jsm/libs/basis/basis_transcoder.';
  const javascript = readFileSync(new URL(import.meta.resolve(path + 'js')), 'utf8');
  const wasmBinary = Uint8Array.from(readFileSync(new URL(import.meta.resolve(path + 'wasm')))).buffer;
  const sandbox: {
    window: object;
    Uint8Array: typeof Uint8Array;
    BASIS?: (options: { wasmBinary: ArrayBuffer }) => Promise<TerraBasisModule>;
  } = { window: {}, Uint8Array };
  runInNewContext(javascript, sandbox);
  assert.ok(sandbox.BASIS);
  const transcode = createTerraBasisTranscoder(await sandbox.BASIS({ wasmBinary }));
  const source = parseKtx2Basis(createUastcMipFixture());

  const rgba8 = await transcode(source, selectKtx2TranscodeTarget(source, undefined), 3);
  assert.deepEqual(rgba8.map(data => data.byteLength), [64, 16, 4]);
  for (const [mip, data] of rgba8.entries()) {
    for (let offset = 0; offset < data.length; offset += 4) {
      assert.deepEqual(Array.from(data.subarray(offset, offset + 4)), colors[mip]);
    }
  }

  for (const codec of ['bc', 'astc', 'etc2'] as const) {
    const target = selectKtx2TranscodeTarget(source, { has: name => name === 'texture-compression-' + codec });
    assert.equal(target.codec, { bc: 'bc7', astc: 'astc', etc2: 'etc2-rgba' }[codec]);
    const compressed = await transcode(source, target, 3);
    assert.deepEqual(compressed.map(data => data.byteLength), [16, 16, 16]);
  }
});
