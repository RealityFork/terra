import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { decodeViewerAlphaPickTextures } from '../src/terra/viewer/picking/viewer-alpha-pick-textures.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

interface FixtureDocument extends Record<string, unknown> {
  samplers: Array<Record<string, unknown>>;
  images: Array<Record<string, unknown>>;
  materials: Array<Record<string, unknown>>;
}

function fixtureDocument() {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const document = parsed.json as FixtureDocument;
  document.materials[0]!.alphaMode = 'MASK';
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  return { bytes, bin: parsed.bin, document, primitives: imported.primitives };
}

function fakeBitmap(close: () => void): ImageBitmap {
  return { width: 4, height: 4, close } as unknown as ImageBitmap;
}

function fakeCanvasFactory(options: {
  readonly pixels?: Uint8ClampedArray;
  readonly failRead?: boolean;
  readonly onReset?: (width: number, height: number) => void;
} = {}) {
  const canvases: Array<{ width: number; height: number }> = [];
  return {
    canvases,
    createCanvas: () => {
      const canvas = {
        width: 0,
        height: 0,
        getContext: () => ({
          drawImage: () => {},
          getImageData: (_x: number, _y: number, width: number, height: number) => {
            if (options.failRead) throw new Error('synthetic canvas read failed');
            const pixels = options.pixels ?? new Uint8ClampedArray(width * height * 4).fill(255);
            return { data: pixels };
          },
        }),
      };
      canvases.push(canvas);
      return canvas;
    },
  };
}

test('decodes the actual embedded PNG into bounded CPU RGBA and closes bitmap/canvas resources', async () => {
  const fixture = fixtureDocument();
  const canvas = fakeCanvasFactory();
  let closeCount = 0;
  let decodeCount = 0;
  let blobType = '';
  let blobBytes = 0;
  const image = fakeBitmap(() => { closeCount += 1; });
  const decoded = await decodeViewerAlphaPickTextures({
    document: fixture.document,
    buffers: [fixture.bin],
    primitives: fixture.primitives,
  }, {
    createImageBitmap: async blob => {
      decodeCount += 1;
      blobType = blob.type;
      blobBytes = blob.size;
      return image;
    },
    createCanvas: canvas.createCanvas,
  });

  assert.equal(decodeCount, 1);
  assert.equal(blobType, 'image/png');
  assert.ok(blobBytes > 0);
  assert.equal(decoded.textures.size, 1);
  const alpha = decoded.textures.get(0);
  assert.ok(alpha);
  assert.equal(alpha.width, 4);
  assert.equal(alpha.height, 4);
  assert.equal(alpha.rgba.byteLength, 4 * 4 * 4);
  assert.deepEqual(alpha.sampler.effective, {
    magFilter: 9728,
    minFilter: 9728,
    wrapS: 33071,
    wrapT: 33071,
  });
  for (let pixel = 0; pixel < 16; pixel += 1) assert.equal(alpha.rgba[pixel * 4 + 3], 255);
  assert.equal(closeCount, 1, 'decoded ImageBitmap is closed after pixel copy');
  assert.deepEqual(canvas.canvases.map(item => [item.width, item.height]), [[0, 0]],
    'temporary canvas backing store is released before returning');
  decoded.dispose();
  decoded.dispose();
  assert.equal(decoded.textures.size, 0);
  assert.equal(closeCount, 1, 'dispose is idempotent; bitmap was already closed');
});

test('ignores unrelated unreferenced image formats when selecting MASK base-color pixels', async () => {
  const fixture = fixtureDocument();
  fixture.document.images.push({ uri: 'external:unused.webp', mimeType: 'image/webp' });
  fixture.document.textures.push({ source: 1, sampler: 0 });
  let decodeCount = 0;
  const decoded = await decodeViewerAlphaPickTextures({
    document: fixture.document,
    buffers: [fixture.bin],
    primitives: fixture.primitives,
  }, {
    createImageBitmap: async () => {
      decodeCount += 1;
      return fakeBitmap(() => {});
    },
    createCanvas: fakeCanvasFactory().createCanvas,
  });
  assert.equal(decodeCount, 1);
  assert.deepEqual([...decoded.textures.keys()], [0]);
  decoded.dispose();
});

test('rejects mip/automatic samplers and missing effective UV streams before image decoding', async () => {
  for (const mutate of [
    (document: FixtureDocument) => { document.samplers[0]!.minFilter = 9987; },
    (document: FixtureDocument) => { delete document.samplers[0]!.magFilter; },
  ]) {
    const fixture = fixtureDocument();
    mutate(fixture.document);
    let decodeCount = 0;
    await assert.rejects(
      decodeViewerAlphaPickTextures({
        document: fixture.document,
        buffers: [fixture.bin],
        primitives: fixture.primitives,
      }, {
        createImageBitmap: async () => {
          decodeCount += 1;
          return fakeBitmap(() => {});
        },
        createCanvas: fakeCanvasFactory().createCanvas,
      }),
      /matching explicit nearest or linear non-mip filters/,
    );
    assert.equal(decodeCount, 0);
  }

  const missingUv = fixtureDocument();
  const textureInfo = ((missingUv.document.materials[0]!.pbrMetallicRoughness as Record<string, unknown>)
    .baseColorTexture as Record<string, unknown>);
  const ext = textureInfo.extensions as Record<string, Record<string, unknown>>;
  ext.KHR_texture_transform!.texCoord = 2;
  let decodeCount = 0;
  await assert.rejects(
    decodeViewerAlphaPickTextures({
      document: missingUv.document,
      buffers: [missingUv.bin],
      primitives: missingUv.primitives,
    }, {
      createImageBitmap: async () => {
        decodeCount += 1;
        return fakeBitmap(() => {});
      },
      createCanvas: fakeCanvasFactory().createCanvas,
    }),
    /missing its effective material UV stream TEXCOORD_2/,
  );
  assert.equal(decodeCount, 0);
});

test('enforces aggregate pixel, dimension and image-format caps before bitmap allocation', async () => {
  const limitFixture = fixtureDocument();
  let decoderCalls = 0;
  const decoder = async () => {
    decoderCalls += 1;
    return fakeBitmap(() => {});
  };
  await assert.rejects(
    decodeViewerAlphaPickTextures({
      document: limitFixture.document,
      buffers: [limitFixture.bin],
      primitives: limitFixture.primitives,
    }, { maxTotalPixels: 8, createImageBitmap: decoder }),
    /maxTotalPixels 8/,
  );
  await assert.rejects(
    decodeViewerAlphaPickTextures({
      document: limitFixture.document,
      buffers: [limitFixture.bin],
      primitives: limitFixture.primitives,
    }, { maxDimension: 3, createImageBitmap: decoder }),
    /exceed maxDimension 3/,
  );
  const badFormat = fixtureDocument();
  badFormat.document.images[0]!.mimeType = 'image/webp';
  await assert.rejects(
    decodeViewerAlphaPickTextures({
      document: badFormat.document,
      buffers: [badFormat.bin],
      primitives: badFormat.primitives,
    }, { createImageBitmap: decoder }),
    /image\/webp is unsupported/,
  );
  assert.equal(decoderCalls, 0);
});

test('canvas read failure resets its backing store and closes decoded images', async () => {
  const fixture = fixtureDocument();
  const canvas = fakeCanvasFactory({ failRead: true });
  let closeCount = 0;
  await assert.rejects(
    decodeViewerAlphaPickTextures({
      document: fixture.document,
      buffers: [fixture.bin],
      primitives: fixture.primitives,
    }, {
      createImageBitmap: async () => fakeBitmap(() => { closeCount += 1; }),
      createCanvas: canvas.createCanvas,
    }),
    /synthetic canvas read failed/,
  );
  assert.equal(closeCount, 1);
  assert.deepEqual(canvas.canvases.map(item => [item.width, item.height]), [[0, 0]]);
});
