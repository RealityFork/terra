import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerSceneTextureStage } from '../src/terra/viewer/materials/viewer-scene-texture-stage.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
const descriptor = (minFilter: number | 'auto' = 'auto') => ({
  textureIndex: 0, imageIndex: 0, image: {}, samplerIndex: null,
  sampler: { source: {}, effective: { magFilter: 'auto', minFilter, wrapS: 10497, wrapT: 33071 } },
});
const texture = (name: string, destroyed: string[]) => ({ name, destroy() { destroyed.push(name); } } as any);

test('stages and deduplicates textures by color space, preserving sampler and mask ownership', async () => {
  const destroyed: string[] = [];
  const uploads: any[] = [];
  const factories: any = {
    upload(_device: any, _image: any, options: any) { uploads.push(options); return texture(options.colorSpace, destroyed); },
    uploadWithMipmaps() { throw new Error('unexpected mip path'); },
  };
  const stage = createViewerSceneTextureStage({ device: {} as GPUDevice, getResolvedTextures: () => [descriptor() as any],
    isCurrentRequest: () => true }, factories);
  const [a, b] = await Promise.all([stage.getTexture(0, 'srgb'), stage.getTexture(0, 'srgb')]);
  const linear = await stage.getTexture(0, 'linear');
  assert.equal(a, b);
  assert.notEqual(a, linear);
  assert.equal(uploads.length, 2);
  assert.deepEqual(uploads[0].sampler, { magFilter: 9729, minFilter: 9729, wrapS: 10497, wrapT: 33071 });
  assert.equal(stage.maskTextures.get(0), a);
  assert.equal(stage.textures.size, 2);
});

test('late mip upload is destroyed when a newer request supersedes its owner', async () => {
  const upload = deferred<any>(), destroyed: string[] = [];
  let current = true, mipCalls = 0;
  const factories: any = {
    upload() { throw new Error('unexpected base path'); },
    uploadWithMipmaps() { mipCalls += 1; return upload.promise; },
  };
  const stage = createViewerSceneTextureStage({ device: {} as GPUDevice, getResolvedTextures: () => [descriptor(9987) as any],
    isCurrentRequest: () => current }, factories);
  const pending = stage.getTexture(0, 'srgb');
  current = false;
  upload.resolve(texture('late', destroyed));
  await assert.rejects(pending, /newer GLB request/);
  assert.deepEqual(destroyed, ['late']);
  assert.equal(stage.textures.size, 0);
  assert.equal(stage.maskTextures.size, 0);
  assert.equal(mipCalls, 1);
});

test('failed mip upload is evicted so a later attempt can succeed', async () => {
  let calls = 0;
  const uploaded = texture('retry', []);
  const factories: any = {
    upload() { throw new Error('unexpected base path'); },
    async uploadWithMipmaps() {
      calls += 1;
      if (calls === 1) throw new Error('temporary mip failure');
      return uploaded;
    },
  };
  const stage = createViewerSceneTextureStage({ device: {} as GPUDevice, getResolvedTextures: () => [descriptor(9987) as any],
    isCurrentRequest: () => true }, factories);
  await assert.rejects(stage.getTexture(0, 'linear'), /temporary mip failure/);
  assert.equal(await stage.getTexture(0, 'linear'), uploaded);
  assert.equal(calls, 2);
  assert.equal(stage.textures.has(uploaded), true);
});

test('failed fallback setup leaves the successfully created texture in the rollback set', () => {
  const previous = globalThis.GPUTextureUsage;
  (globalThis as any).GPUTextureUsage = { TEXTURE_BINDING: 4, COPY_DST: 2, RENDER_ATTACHMENT: 16 };
  const destroyed: string[] = [];
  let count = 0;
  const device: any = {
    createTexture() {
      if (++count === 2) throw new Error('normal allocation failed');
      return { createView() { return {}; }, destroy() { destroyed.push('white'); } };
    },
    createSampler() { return {}; }, queue: { writeTexture() {} },
  };
  try {
    const stage = createViewerSceneTextureStage({ device, getResolvedTextures: () => [], isCurrentRequest: () => true });
    assert.throws(() => stage.initializeFallbacks(), /normal allocation failed/);
    assert.equal(stage.textures.size, 1);
    for (const item of stage.textures) item.destroy();
    assert.deepEqual(destroyed, ['white']);
  } finally {
    (globalThis as any).GPUTextureUsage = previous;
  }
});
