import test from 'node:test';
import assert from 'node:assert/strict';
import { inflateSync } from 'node:zlib';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { diffuseIblFixture } from './terra-public-diffuse-ibl-fixture.ts';

test('diffuse IBL fixture embeds distinct linear AO texels and strength controls', () => {
  for (const red of [0, 128, 255] as const) for (const strength of [0, 1] as const) {
    const glb = parseGLB(diffuseIblFixture(red, strength));
    assert.ok(glb.bin);
    const doc = glb.json as any;
    const mat = doc.materials[0];
    assert.equal(mat.occlusionTexture.strength, strength);
    assert.equal(mat.occlusionTexture.texCoord, 0);
    assert.equal(mat.pbrMetallicRoughness.metallicFactor, 0);
    const image = doc.images[0], view = doc.bufferViews[image.bufferView];
    assert.equal(image.mimeType, 'image/png');
    const bytes = glb.bin.subarray(view.byteOffset, view.byteOffset + view.byteLength);
    const png = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    assert.equal(png.getUint32(16), 1); assert.equal(png.getUint32(20), 1);
    let position = 8, idat: Uint8Array | undefined;
    while (position < bytes.length) {
      const length = png.getUint32(position);
      const type = new TextDecoder().decode(bytes.subarray(position + 4, position + 8));
      if (type === 'IDAT') idat = bytes.subarray(position + 8, position + 8 + length);
      position += 12 + length;
    }
    assert.ok(idat);
    assert.deepEqual([...inflateSync(idat)], [0, red, 0, 0, 255]);
  }
});
