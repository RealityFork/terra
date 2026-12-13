import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfImageError,
  resolveGltfMaterialImages,
  resolveGltfTextureImages,
  type ImageBitmapDecoder,
} from '../src/terra/gltf/gltf-images.ts';

function pngHeader(width: number, height: number): Uint8Array {
  const bytes = new Uint8Array(24);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  bytes.set([0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52], 8);
  const view = new DataView(bytes.buffer);
  view.setUint32(16, width, false);
  view.setUint32(20, height, false);
  return bytes;
}

function jpegHeader(width: number, height: number): Uint8Array {
  const bytes = new Uint8Array(21);
  bytes.set([0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08]);
  bytes[7] = (height >>> 8) & 0xff;
  bytes[8] = height & 0xff;
  bytes[9] = (width >>> 8) & 0xff;
  bytes[10] = width & 0xff;
  bytes[11] = 3;
  return bytes;
}

function bitmap(width: number, height: number) {
  let closed = 0;
  return {
    value: { width, height, close() { closed += 1; } } as unknown as ImageBitmap,
    closes: () => closed,
  };
}

function simpleDocument(
  bytes: Uint8Array,
  mimeType: string = 'image/png',
  imageProperties: Record<string, unknown> = {},
  bufferViewProperties: Record<string, unknown> = {},
) {
  return {
    document: {
      buffers: [{ byteLength: bytes.byteLength }],
      images: [{ bufferView: 0, mimeType, ...imageProperties }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bytes.byteLength, ...bufferViewProperties }],
      textures: [{ source: 0 }],
    },
    buffers: [bytes],
  };
}

test('resolves embedded PNG bytes once, shares bitmap, and supplies defaults per texture link', async () => {
  const png = pngHeader(2, 2);
  const surrounding = new Uint8Array([0xaa, 0xbb, ...png, 0xcc, 0xdd]);
  const bitmapResult = bitmap(2, 2);
  const seen: Array<{ type: string; bytes: number[] }> = [];
  const decoder: ImageBitmapDecoder = async (blob) => {
    seen.push({ type: blob.type, bytes: Array.from(new Uint8Array(await blob.arrayBuffer())) });
    return bitmapResult.value;
  };
  const result = await resolveGltfTextureImages({
    buffers: [{ byteLength: surrounding.byteLength }],
    images: [{ bufferView: 0, mimeType: 'image/png' }],
    bufferViews: [{ buffer: 0, byteOffset: 2, byteLength: png.byteLength }],
    samplers: [
      { magFilter: 9728, wrapS: 33071 },
      { minFilter: 9987, wrapT: 33648 },
    ],
    textures: [
      { source: 0, sampler: 0 },
      { source: 0 },
      { source: 0, sampler: 1 },
    ],
  }, [surrounding], { createImageBitmap: decoder });

  assert.equal(seen.length, 1, 'one shared images[] entry should decode once');
  assert.equal(seen[0].type, 'image/png');
  assert.deepEqual(seen[0].bytes, Array.from(png), 'bytes outside the bufferView must not reach the Blob');
  assert.equal(result.images.size, 1);
  assert.equal(result.images.get(0), bitmapResult.value);
  assert.equal(result.textures.length, 3);
  assert.equal(result.textures[0].image, result.textures[1].image);
  assert.equal(result.textures[1].image, result.textures[2].image);

  assert.deepEqual(result.textures[0].sampler, {
    source: { magFilter: 9728, wrapS: 33071 },
    effective: { magFilter: 9728, minFilter: 'auto', wrapS: 33071, wrapT: 10497 },
  });
  assert.equal(result.textures[1].samplerIndex, null);
  assert.deepEqual(result.textures[1].sampler, {
    source: {},
    effective: { magFilter: 'auto', minFilter: 'auto', wrapS: 10497, wrapT: 10497 },
  });
  assert.deepEqual(result.textures[2].sampler, {
    source: { minFilter: 9987, wrapT: 33648 },
    effective: { magFilter: 'auto', minFilter: 9987, wrapS: 10497, wrapT: 33648 },
  });

  result.dispose();
  result.dispose();
  assert.equal(bitmapResult.closes(), 1);
});

test('accepts embedded JPEG and derives dimensions before decoding', async () => {
  const jpeg = jpegHeader(3, 2);
  const resultBitmap = bitmap(3, 2);
  let decodedType = '';
  const result = await resolveGltfTextureImages(
    simpleDocument(jpeg, 'image/jpeg').document,
    [jpeg],
    {
      createImageBitmap: async (blob) => {
        decodedType = blob.type;
        assert.equal(blob.size, jpeg.byteLength);
        return resultBitmap.value;
      },
    },
  );
  assert.equal(decodedType, 'image/jpeg');
  assert.equal(result.textures[0].image.width, 3);
  assert.equal(result.textures[0].image.height, 2);
  result.dispose();
});

test('rejects external URI, unsupported MIME and image extensions explicitly', async () => {
  const png = pngHeader(1, 1);
  const decoder: ImageBitmapDecoder = async () => bitmap(1, 1).value;
  const cases = [
    {
      document: simpleDocument(png, 'image/png', { uri: 'https://example.invalid/a.png' }).document,
      message: /uri is unsupported/,
    },
    {
      document: simpleDocument(png, 'image/ktx2').document,
      message: /mimeType.*unsupported/,
    },
    {
      document: simpleDocument(png, 'image/png', { extensions: { EXT_texture_webp: {} } }).document,
      message: /extensions.*unsupported/,
    },
  ];
  for (const item of cases) {
    await assert.rejects(
      resolveGltfTextureImages(item.document, [png], { createImageBitmap: decoder }),
      item.message,
    );
  }
});

test('validates bufferView range, image byte limit, and header dimensions before decode', async () => {
  const png = pngHeader(2, 2);
  let decodeCalls = 0;
  const decoder: ImageBitmapDecoder = async () => {
    decodeCalls += 1;
    return bitmap(2, 2).value;
  };

  const outOfBounds = simpleDocument(png, 'image/png', {}, { byteOffset: 20, byteLength: 24 });
  await assert.rejects(
    resolveGltfTextureImages(outOfBounds.document, outOfBounds.buffers, { createImageBitmap: decoder }),
    /range exceeds declared buffers\[0\]\.byteLength/,
  );

  // GLB may have up to three physical BIN padding bytes, but a bufferView cannot include them.
  const padded = new Uint8Array([...png, 0, 0, 0]);
  const intoPadding = {
    buffers: [{ byteLength: png.byteLength }],
    images: [{ bufferView: 0, mimeType: 'image/png' }],
    bufferViews: [{ buffer: 0, byteOffset: png.byteLength - 1, byteLength: 2 }],
    textures: [{ source: 0 }],
  };
  await assert.rejects(
    resolveGltfTextureImages(intoPadding, [padded], { createImageBitmap: decoder }),
    /range exceeds declared buffers\[0\]\.byteLength/,
  );

  const oversize = simpleDocument(png);
  await assert.rejects(
    resolveGltfTextureImages(oversize.document, oversize.buffers, {
      maxImageBytes: 23,
      createImageBitmap: decoder,
    }),
    /exceeds maxImageBytes/,
  );

  const tooManyPixels = simpleDocument(png);
  await assert.rejects(
    resolveGltfTextureImages(tooManyPixels.document, tooManyPixels.buffers, {
      maxPixels: 3,
      createImageBitmap: decoder,
    }),
    /pixel count exceeds maxPixels/,
  );
  assert.equal(decodeCalls, 0, 'limits must fail before creating a Blob or invoking the decoder');
});

test('rejects invalid image links and sampler values before decoding', async () => {
  const png = pngHeader(1, 1);
  const document = {
    buffers: [{ byteLength: png.byteLength }],
    images: [{ bufferView: 0, mimeType: 'image/png' }],
    bufferViews: [{ buffer: 0, byteLength: png.byteLength }],
    samplers: [{ minFilter: 1234 }],
    textures: [{ source: 0, sampler: 0 }],
  };
  let decodeCalls = 0;
  await assert.rejects(
    resolveGltfTextureImages(document, [png], {
      createImageBitmap: async () => {
        decodeCalls += 1;
        return bitmap(1, 1).value;
      },
    }),
    (error: unknown) => error instanceof GltfImageError && /minFilter 1234/.test(error.message),
  );
  assert.equal(decodeCalls, 0);

  await assert.rejects(
    resolveGltfTextureImages({ ...document, textures: [{ source: 9 }] }, [png], {
      createImageBitmap: async () => bitmap(1, 1).value,
    }),
    /references missing image/,
  );
});

test('closes already-decoded bitmaps when a later decode fails', async () => {
  const first = pngHeader(1, 1);
  const second = pngHeader(2, 1);
  const combined = new Uint8Array([...first, ...second]);
  const firstBitmap = bitmap(1, 1);
  let calls = 0;
  const document = {
    buffers: [{ byteLength: combined.byteLength }],
    images: [
      { bufferView: 0, mimeType: 'image/png' },
      { bufferView: 1, mimeType: 'image/png' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: first.byteLength },
      { buffer: 0, byteOffset: first.byteLength, byteLength: second.byteLength },
    ],
    textures: [{ source: 0 }, { source: 1 }],
  };
  await assert.rejects(
    resolveGltfTextureImages(document, [combined], {
      createImageBitmap: async () => {
        calls += 1;
        if (calls === 1) return firstBitmap.value;
        throw new Error('decode failed');
      },
    }),
    /decode failed/,
  );
  assert.equal(calls, 2);
  assert.equal(firstBitmap.closes(), 1);
});

test('aggregate decoded-pixel budget rejects before allocating any ImageBitmap', async () => {
  const first = pngHeader(1, 1);
  const second = pngHeader(2, 1);
  const combined = new Uint8Array([...first, ...second]);
  let decodeCalls = 0;
  const document = {
    buffers: [{ byteLength: combined.byteLength }],
    images: [
      { bufferView: 0, mimeType: 'image/png' },
      { bufferView: 1, mimeType: 'image/png' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: first.byteLength },
      { buffer: 0, byteOffset: first.byteLength, byteLength: second.byteLength },
    ],
    textures: [{ source: 0 }, { source: 1 }],
  };
  await assert.rejects(
    resolveGltfTextureImages(document, [combined], {
      maxTotalPixels: 2,
      createImageBitmap: async () => { decodeCalls += 1; return bitmap(1, 1).value; },
    }),
    /maxTotalPixels/,
  );
  assert.equal(decodeCalls, 0);
});

test('closes a decoded bitmap when actual dimensions disagree with the header', async () => {
  const png = pngHeader(2, 2);
  const wrong = bitmap(1, 2);
  await assert.rejects(
    resolveGltfTextureImages(simpleDocument(png).document, [png], {
      createImageBitmap: async () => wrong.value,
    }),
    /decoder dimensions do not match/,
  );
  assert.equal(wrong.closes(), 1);
});

function basisDocument() {
  const png = pngHeader(2, 2);
  const ktx = new Uint8Array(176);
  const view = new DataView(ktx.buffer);
  const set32 = (offset: number, value: number) => view.setUint32(offset, value, true);
  ktx.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  [0, 1, 4, 4, 0, 0, 1, 1, 0, 104, 44].forEach((value, index) => set32(12 + index * 4, value));
  set32(80, 160);
  set32(88, 16);
  set32(96, 16);
  set32(104, 44);
  set32(112, (40 << 16) | 2);
  ktx.set([166, 1, 2, 0, 3, 3, 0, 0, 16], 116);
  ktx.set([127, 3], 134);
  set32(144, 255);
  const combined = new Uint8Array([...png, ...ktx, 0xff]);
  const texture = { source: 0, extensions: { KHR_texture_basisu: { source: 1 } } };
  return {
    document: {
      buffers: [{ byteLength: combined.byteLength }],
      extensionsUsed: ['KHR_texture_basisu'],
      images: [{ bufferView: 0, mimeType: 'image/png' }, { bufferView: 1, mimeType: 'image/ktx2' }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: png.byteLength },
        { buffer: 0, byteOffset: png.byteLength, byteLength: ktx.byteLength },
      ],
      textures: [texture, texture],
    },
    buffers: [combined],
  };
}

const deferredTranscoder = () => { throw new Error('resolution must defer Basis transcoding to upload'); };

test('material images select and share the exact compressed Basis source', async () => {
  const { document, buffers } = basisDocument();
  const result = await resolveGltfMaterialImages(document, buffers, {
    basisTranscoder: deferredTranscoder,
    maxTotalPixels: 16,
  });
  const [first, second] = result.textures;
  assert.equal(first.imageIndex, 1);
  assert.equal(first.samplerIndex, null);
  assert.ok(first.basis);
  assert.equal(first.basis, second.basis);
  assert.equal(first.transcoder, deferredTranscoder);
  assert.equal(first.basis.bytes.buffer, buffers[0].buffer);
  assert.equal(first.basis.bytes.byteOffset, document.bufferViews[1].byteOffset);
  assert.equal(first.basis.bytes.byteLength, document.bufferViews[1].byteLength);
  assert.equal(result.images.size, 0);
  result.dispose();
});

test('optional Basis uses the shared PNG fallback when no transcoder is available', async () => {
  const { document, buffers } = basisDocument();
  const fallback = bitmap(2, 2);
  let decodes = 0;
  const result = await resolveGltfMaterialImages(document, buffers, {
    maxTotalPixels: 4,
    createImageBitmap: async (blob) => {
      decodes += 1;
      assert.equal(blob.type, 'image/png');
      return fallback.value;
    },
  });
  assert.equal(decodes, 1);
  assert.equal(result.textures[0].imageIndex, 0);
  assert.equal(result.textures[0].image, result.textures[1].image);
  assert.equal(result.images.get(0), fallback.value);
  assert.equal(result.images.has(1), false);
  result.dispose();
  result.dispose();
  assert.equal(fallback.closes(), 1);
});

test('required Basis needs a transcoder even when a core source exists', async () => {
  const { document, buffers } = basisDocument();
  const required = { ...document, extensionsRequired: ['KHR_texture_basisu'] };
  await assert.rejects(
    resolveGltfMaterialImages(required, buffers),
    /Required KHR_texture_basisu textures need a Basis transcoder/,
  );

  const texture = { extensions: { KHR_texture_basisu: { source: 1 } } };
  const result = await resolveGltfMaterialImages(
    { ...required, textures: [texture] }, buffers, { basisTranscoder: deferredTranscoder },
  );
  assert.equal(result.textures[0].basis?.width, 4);
  result.dispose();
});

test('material limits count Basis and bitmap pixels together before decoding', async () => {
  const { document, buffers } = basisDocument();
  await assert.rejects(
    resolveGltfMaterialImages({ ...document, textures: [...document.textures, { source: 0 }] }, buffers, {
      basisTranscoder: deferredTranscoder,
      maxTotalPixels: 19,
      createImageBitmap: async () => { throw new Error('resolution must validate limits before decoding'); },
    }),
    /maxTotalPixels/,
  );
});

test('Basis sources must link to bounded embedded KTX2 images', async () => {
  const { document, buffers } = basisDocument();
  await assert.rejects(
    resolveGltfMaterialImages({
      ...document,
      images: [document.images[0], { ...document.images[1], mimeType: 'image/jpeg' }],
    }, buffers),
    /mimeType must be image\/ktx2 for KHR_texture_basisu/,
  );
  await assert.rejects(
    resolveGltfMaterialImages({
      ...document,
      images: [document.images[0], { ...document.images[1], uri: 'external.ktx2' }],
    }, buffers),
    /uri is unsupported/,
  );
  buffers[0][document.bufferViews[1].byteOffset] = 0;
  await assert.rejects(
    resolveGltfMaterialImages(document, buffers, { basisTranscoder: deferredTranscoder }),
    (error: unknown) => error instanceof GltfImageError && /images\[1\]: KTX2/.test(error.message),
  );
});
