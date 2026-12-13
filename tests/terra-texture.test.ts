import assert from 'node:assert/strict';
import test from 'node:test';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';

function fixture() {
  const events: Array<{ kind: string; value: unknown }> = [];
  let destroyed = 0;
  let textureCreates = 0;
  let samplerCreates = 0;
  let copyFailure: Error | undefined;
  let samplerFailure: Error | undefined;
  const view = {} as GPUTextureView;
  const texture = {
    createView() { return view; },
    destroy() { destroyed += 1; events.push({ kind: 'destroy-texture', value: null }); },
  } as unknown as GPUTexture;
  const sampler = {} as GPUSampler;
  const device = {
    limits: { maxTextureDimension2D: 4096 },
    queue: {
      copyExternalImageToTexture(source: unknown, destination: unknown, size: unknown) {
        events.push({ kind: 'copy', value: { source, destination, size } });
        if (copyFailure) throw copyFailure;
      },
    },
    createSampler(descriptor: unknown) {
      samplerCreates += 1;
      events.push({ kind: 'sampler', value: descriptor });
      if (samplerFailure) throw samplerFailure;
      return sampler;
    },
    createTexture(descriptor: unknown) {
      textureCreates += 1;
      events.push({ kind: 'texture', value: descriptor });
      return texture;
    },
  } as unknown as GPUDevice;
  return {
    device,
    texture,
    sampler,
    events,
    stats: () => ({ destroyed, textureCreates, samplerCreates }),
    failCopy(error: Error) { copyFailure = error; },
    failSampler(error: Error) { samplerFailure = error; },
  };
}

function bitmap(width = 4, height = 2): ImageBitmap {
  return { width, height } as ImageBitmap;
}

test('uploads external image, chooses sRGB format, and owns an idempotently disposable texture', () => {
  const f = fixture();
  const image = bitmap();
  const result = uploadImageBitmap(f.device, image, {
    sampler: { magFilter: 9728, minFilter: 9729, wrapS: 33071, wrapT: 33648 },
  });

  assert.equal(result.texture, f.texture);
  assert.equal(result.sampler, f.sampler);
  assert.equal(result.view, (f.texture as unknown as { createView: () => GPUTextureView }).createView());
  assert.equal(result.format, 'rgba8unorm-srgb');
  assert.equal(result.mipLevelCount, 1);
  assert.deepEqual(f.events, [
    {
      kind: 'sampler',
      value: {
        magFilter: 'nearest',
        minFilter: 'linear',
        mipmapFilter: 'nearest',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'mirror-repeat',
      },
    },
    {
      kind: 'texture',
      value: {
        label: 'Terra ImageBitmap Texture',
        size: { width: 4, height: 2, depthOrArrayLayers: 1 },
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: 'rgba8unorm-srgb',
        usage: 22,
      },
    },
    {
      kind: 'copy',
      value: {
        source: { source: image, flipY: false },
        destination: { texture: f.texture, colorSpace: 'srgb', premultipliedAlpha: false },
        size: { width: 4, height: 2, depthOrArrayLayers: 1 },
      },
    },
  ]);

  result.destroy();
  result.destroy();
  assert.equal(f.stats().destroyed, 1);
});

test('maps linear format and glTF default sampler modes', () => {
  const f = fixture();
  const image = bitmap();
  const result = uploadImageBitmap(f.device, image, { colorSpace: 'linear', flipY: true });
  assert.equal(result.format, 'rgba8unorm');
  assert.deepEqual(f.events[0], {
    kind: 'sampler',
    value: {
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    },
  });
  assert.deepEqual(f.events[2], {
    kind: 'copy',
    value: {
      source: { source: image, flipY: true },
      destination: { texture: f.texture, colorSpace: 'srgb', premultipliedAlpha: false },
      size: { width: 4, height: 2, depthOrArrayLayers: 1 },
    },
  });
  result.destroy();
});

test('rejects glTF mipmap minification modes and explicit mipmap generation before allocating', () => {
  for (const minFilter of [9984, 9985, 9986, 9987]) {
    const f = fixture();
    assert.throws(
      () => uploadImageBitmap(f.device, bitmap(), { sampler: { minFilter } }),
      /minFilter.*mipmap|mipmap.*minFilter/i,
    );
    assert.equal(f.stats().textureCreates, 0);
    assert.equal(f.stats().samplerCreates, 0);
  }

  const f = fixture();
  assert.throws(() => uploadImageBitmap(f.device, bitmap(), { generateMipmaps: true }), /mipmaps are not generated/i);
  assert.equal(f.stats().textureCreates, 0);
  assert.equal(f.stats().samplerCreates, 0);
});

test('validates bitmap dimensions and max texture size before allocating resources', () => {
  const f = fixture();
  for (const image of [bitmap(0, 1), bitmap(1, -1), bitmap(Number.NaN, 1), bitmap(1, 1.5)]) {
    assert.throws(() => uploadImageBitmap(f.device, image), RangeError);
  }
  assert.throws(() => uploadImageBitmap(f.device, bitmap(4097, 1)), /maxTextureDimension2D/);
  assert.equal(f.stats().textureCreates, 0);
  assert.equal(f.stats().samplerCreates, 0);
});

test('rejects unsupported glTF filters, wraps, and color-space choices', () => {
  const f = fixture();
  assert.throws(() => uploadImageBitmap(f.device, bitmap(), { sampler: { magFilter: 0 } }), /magFilter/);
  assert.throws(() => uploadImageBitmap(f.device, bitmap(), { sampler: { wrapS: 0 } }), /wrapS/);
  assert.throws(
    () => uploadImageBitmap(f.device, bitmap(), { colorSpace: 'display-p3' as 'srgb' }),
    /colorSpace/,
  );
  assert.equal(f.stats().samplerCreates, 0);
  assert.equal(f.stats().textureCreates, 0);
});

test('destroys a created texture when external copy fails', () => {
  const f = fixture();
  const copyError = new Error('copy failed');
  f.failCopy(copyError);
  assert.throws(() => uploadImageBitmap(f.device, bitmap()), (error) => error === copyError);
  assert.equal(f.stats().textureCreates, 1);
  assert.equal(f.stats().destroyed, 1);
});

test('does not leak a texture if sampler creation fails', () => {
  const f = fixture();
  const samplerError = new Error('sampler failed');
  f.failSampler(samplerError);
  assert.throws(() => uploadImageBitmap(f.device, bitmap()), (error) => error === samplerError);
  assert.equal(f.stats().textureCreates, 0);
  assert.equal(f.stats().destroyed, 0);
});
