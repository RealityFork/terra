import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  ViewerAlphaAwareScenePicker,
  type ViewerAlphaAwareScenePickerScene,
} from '../src/terra/viewer/picking/viewer-alpha-aware-scene-picker.ts';
import type { ViewerAlphaPickCanvasFactory } from '../src/terra/viewer/picking/viewer-alpha-pick-textures.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

function makeScene(): ViewerAlphaAwareScenePickerScene {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const document = parsed.json;
  const sourceMaterials = document.materials as Array<Record<string, unknown>>;
  sourceMaterials[0]!.alphaMode = 'MASK';
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const primitive = imported.primitives[0]!;
  const material = resolveGltfMaterialDescriptors(document, 1, {
    textureTransformHandling: 'external',
  }).materials[0]!;
  return {
    document,
    buffers: [parsed.bin],
    objects: [{
      id: 'imported-mask-node',
      geometryKey: {},
      primitive,
      material,
      positions: primitive.positions,
      indices: primitive.indices,
      worldMatrix: new Float32Array([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0.2, 1,
      ]),
      doubleSided: true,
      frontFace: 'ccw',
    }],
  };
}

function fakeBitmap(close: () => void): ImageBitmap {
  return { width: 4, height: 4, close } as unknown as ImageBitmap;
}

function canvasFactory(): ViewerAlphaPickCanvasFactory {
  return () => ({
    width: 0,
    height: 0,
    getContext: () => ({
      drawImage: () => {},
      getImageData: (_x, _y, width, height) => {
        const data = new Uint8ClampedArray(width * height * 4);
        for (let pixel = 0; pixel < width * height; pixel += 1) data[pixel * 4 + 3] = 255;
        return { data };
      },
    }),
  });
}

function cursor() {
  return {
    cursor: [50, 50] as const,
    viewport: { x: 0, y: 0, width: 100, height: 100 },
    inverseViewProjection: new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ]),
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

async function flushUntil(predicate: () => boolean): Promise<void> {
  for (let attempt = 0; attempt < 20 && !predicate(); attempt += 1) {
    await new Promise<void>(resolve => setImmediate(resolve));
  }
  assert.equal(predicate(), true, 'expected async operation to reach the requested checkpoint');
}

test('CPU texture decoding and shared BVH are lazy, reused, and released on scene replacement', async () => {
  const firstScene = makeScene();
  const secondScene = makeScene();
  let decodeCount = 0;
  let closeCount = 0;
  const picker = new ViewerAlphaAwareScenePicker({
    textureDecode: {
      createImageBitmap: async () => {
        decodeCount += 1;
        return fakeBitmap(() => { closeCount += 1; });
      },
      createCanvas: canvasFactory(),
    },
  });

  picker.replaceScene(firstScene);
  assert.equal(picker.bvhBuildCount, 0);
  assert.equal(picker.cachedTextureCount, 0);
  assert.equal(decodeCount, 0, 'setScene does not eagerly decode images');

  const first = await picker.pick(cursor());
  assert.equal(first.state, 'hit');
  assert.equal(decodeCount, 1);
  assert.equal(picker.bvhBuildCount, 1);
  assert.equal(picker.cachedTextureCount, 1);

  const repeated = await picker.pick(cursor());
  assert.equal(repeated.state, 'hit');
  assert.equal(decodeCount, 1, 'same scene shares one decoded pixel set');
  assert.equal(picker.bvhBuildCount, 1, 'same primitive shares one lazy BVH');

  picker.replaceScene(secondScene);
  assert.equal(picker.cachedTextureCount, 0);
  assert.equal(picker.bvhBuildCount, 0);
  assert.equal(closeCount, 1, 'replacing a scene releases its retained CPU texture set');
  const next = await picker.pick(cursor());
  assert.equal(next.state, 'hit');
  assert.equal(decodeCount, 2);
  picker.dispose();
  assert.equal(picker.cachedTextureCount, 0);
  assert.equal(closeCount, 2);
});

test('scene replacement during decode returns unsupported for stale pick and serializes replacement decode', async () => {
  const oldScene = makeScene();
  const newScene = makeScene();
  const bitmaps: Array<ReturnType<typeof deferred<ImageBitmap>>> = [];
  let decodeCount = 0;
  let closeCount = 0;
  const picker = new ViewerAlphaAwareScenePicker({
    textureDecode: {
      createImageBitmap: () => {
        decodeCount += 1;
        const bitmap = deferred<ImageBitmap>();
        bitmaps.push(bitmap);
        return bitmap.promise;
      },
      createCanvas: canvasFactory(),
    },
  });

  picker.replaceScene(oldScene);
  const stalePick = picker.pick(cursor());
  await flushUntil(() => decodeCount === 1);
  picker.replaceScene(newScene);
  const freshPick = picker.pick(cursor());
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(decodeCount, 1, 'new generation waits for stale image decode cleanup');

  bitmaps[0]!.resolve(fakeBitmap(() => { closeCount += 1; }));
  const staleResult = await stalePick;
  assert.equal(staleResult.state, 'unsupported');
  if (staleResult.state === 'unsupported') assert.match(staleResult.reason, /scene changed/);
  await flushUntil(() => decodeCount === 2);
  bitmaps[1]!.resolve(fakeBitmap(() => { closeCount += 1; }));
  const freshResult = await freshPick;
  assert.equal(freshResult.state, 'hit');
  assert.equal(closeCount, 2, 'both stale and current bitmaps are closed');
  assert.equal(picker.cachedTextureCount, 1);
  picker.dispose();
  assert.equal(picker.cachedTextureCount, 0);
});

test('decode failures become explicit unsupported results and are cached for the scene', async () => {
  const scene = makeScene();
  let decodeCount = 0;
  const picker = new ViewerAlphaAwareScenePicker({
    textureDecode: {
      createImageBitmap: async () => {
        decodeCount += 1;
        throw new Error('synthetic decode failure');
      },
      createCanvas: canvasFactory(),
    },
  });
  picker.replaceScene(scene);
  const first = await picker.pick(cursor());
  const second = await picker.pick(cursor());
  assert.equal(first.state, 'unsupported');
  assert.equal(second.state, 'unsupported');
  if (first.state === 'unsupported') assert.match(first.reason, /synthetic decode failure/);
  assert.equal(decodeCount, 1, 'failed decode is not retried every pointer event');
  picker.dispose();
});

test('BVH cap failures become unsupported before CPU texture decode', async () => {
  const scene = makeScene();
  let decodeCount = 0;
  const picker = new ViewerAlphaAwareScenePicker({
    maxTriangles: 0,
    textureDecode: {
      createImageBitmap: async () => {
        decodeCount += 1;
        return fakeBitmap(() => {});
      },
      createCanvas: canvasFactory(),
    },
  });
  picker.replaceScene(scene);
  const result = await picker.pick(cursor());
  assert.equal(result.state, 'unsupported');
  if (result.state === 'unsupported') assert.match(result.reason, /lazy BVH cap/);
  assert.equal(decodeCount, 0);
  picker.dispose();
});

test('dispose invalidates a pending decode and prevents stale texture cache commit', async () => {
  const scene = makeScene();
  const bitmap = deferred<ImageBitmap>();
  let decodeCount = 0;
  let closeCount = 0;
  const picker = new ViewerAlphaAwareScenePicker({
    textureDecode: {
      createImageBitmap: () => { decodeCount += 1; return bitmap.promise; },
      createCanvas: canvasFactory(),
    },
  });
  picker.replaceScene(scene);
  const pendingPick = picker.pick(cursor());
  await flushUntil(() => decodeCount === 1);
  picker.dispose();
  bitmap.resolve(fakeBitmap(() => { closeCount += 1; }));
  const result = await pendingPick;
  assert.equal(result.state, 'unsupported');
  assert.equal(picker.cachedTextureCount, 0);
  assert.equal(closeCount, 1);
});

test('aggregate BVH caps reject many individually valid geometries before any build or decode', async () => {
  const base = makeScene();
  const source = base.objects[0]!;
  const second = { ...source, id: 'second-unique-geometry', geometryKey: {} };
  const scene = { ...base, objects: [source, second] };
  const oneVertices = source.positions.length / 3;
  const oneTriangles = source.indices.length / 3;
  let decodeCount = 0;

  for (const limits of [
    { maxSceneVertices: oneVertices * 2 - 1 },
    { maxSceneTriangles: oneTriangles * 2 - 1 },
    { maxSceneBvhBytes: 1 },
  ]) {
    const picker = new ViewerAlphaAwareScenePicker({
      ...limits,
      textureDecode: {
        createImageBitmap: async () => {
          decodeCount += 1;
          return fakeBitmap(() => {});
        },
        createCanvas: canvasFactory(),
      },
    });
    picker.replaceScene(scene);
    const result = await picker.pick(cursor());
    assert.equal(result.state, 'unsupported');
    if (result.state === 'unsupported') assert.match(result.reason, /aggregate lazy BVH budget/);
    assert.equal(picker.bvhBuildCount, 0, 'preflight prevents partial BVH allocation');
    assert.equal(picker.cachedTextureCount, 0);
    picker.dispose();
  }
  assert.equal(decodeCount, 0, 'aggregate geometry rejection happens before image decode');
});

test('aggregate BVH boundary allows shared geometry to count once', async () => {
  const base = makeScene();
  const source = base.objects[0]!;
  const scene = {
    ...base,
    objects: [
      source,
      { ...source, id: 'shared-instance', worldMatrix: new Float32Array(source.worldMatrix) },
    ],
  };
  const vertexCount = source.positions.length / 3;
  const triangleCount = source.indices.length / 3;
  const estimatedBytes = vertexCount * 24 + triangleCount * 552;
  const picker = new ViewerAlphaAwareScenePicker({
    maxSceneVertices: vertexCount,
    maxSceneTriangles: triangleCount,
    maxSceneBvhBytes: estimatedBytes,
    textureDecode: {
      createImageBitmap: async () => fakeBitmap(() => {}),
      createCanvas: canvasFactory(),
    },
  });
  picker.replaceScene(scene);
  const result = await picker.pick(cursor());
  assert.equal(result.state, 'hit');
  assert.equal(picker.bvhBuildCount, 1, 'same geometryKey shares one exact-boundary BVH');
  picker.dispose();
});
