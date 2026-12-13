import test from 'node:test';
import assert from 'node:assert/strict';
import { inflateSync } from 'node:zlib';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { aoUv1Fixture } from './terra-public-ao-uv1-fixture.ts';

test('AO UV1 fixture uses known linear red texels and independent UV/transform controls', () => {
  const actual = parseGLB(aoUv1Fixture('uv1'));
  const reference = parseGLB(aoUv1Fixture('reference'));
  const wrong = parseGLB(aoUv1Fixture('wrong-uv'));
  const noTransform = parseGLB(aoUv1Fixture('no-transform'));
  const white = parseGLB(aoUv1Fixture('white'));
  const a = actual.json as any, r = reference.json as any, w = wrong.json as any;
  const n = noTransform.json as any, z = white.json as any;
  const uv = a.meshes[0].primitives[0].attributes;
  assert.notEqual(uv.TEXCOORD_0, uv.TEXCOORD_1);
  assert.equal(r.meshes[0].primitives[0].attributes.TEXCOORD_0, uv.TEXCOORD_1);
  const tx = (doc: any) => doc.materials[0].occlusionTexture.extensions.KHR_texture_transform;
  assert.equal(tx(a).texCoord, 1); assert.equal(tx(r).texCoord, 0); assert.equal(tx(w).texCoord, 0);
  assert.deepEqual(tx(a).offset, [0.125, 0]); assert.equal(tx(n).offset, undefined);
  assert.equal(tx(n).texCoord, 1); assert.equal(z.materials[0].occlusionTexture.strength, 0);
  assert.ok(actual.bin);
  const image = a.images[0], view = a.bufferViews[image.bufferView];
  const bytes = actual.bin.subarray(view.byteOffset, view.byteOffset + view.byteLength);
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(data.getUint32(16), 2); assert.equal(data.getUint32(20), 1);
  let pos = 8, idat: Uint8Array | undefined;
  while (pos < bytes.length) {
    const length = data.getUint32(pos), type = new TextDecoder().decode(bytes.subarray(pos + 4, pos + 8));
    if (type === 'IDAT') idat = bytes.subarray(pos + 8, pos + 8 + length);
    pos += 12 + length;
  }
  assert.ok(idat);
  const row = inflateSync(idat);
  assert.equal(row[0], 1, 'PNG Sub filter');
  const decoded = [...row.subarray(1)];
  for (let i = 4; i < decoded.length; i++) decoded[i] = (decoded[i]! + decoded[i - 4]!) & 255;
  assert.deepEqual(decoded, [0, 0, 0, 255, 255, 0, 0, 255]);
});
