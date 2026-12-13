import test from 'node:test';
import assert from 'node:assert/strict';
import { buildViewerAlphaPickingFixtureGlb } from './support/terra/fixtures/viewer-alpha-picking-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { createStaticAlphaPickingOwner } from '../src/terra/renderer/static/static-renderer-alpha-picking.ts';

function scene(source = buildViewerAlphaPickingFixtureGlb()) {
  const document = parseGLB(source).json;
  const parsed = parseStaticSceneGLB(source, undefined, { textureHandling: 'external', textureTransformHandling: 'external' });
  const materials = resolveGltfMaterialDescriptors(document, 1, { textureTransformHandling: 'external' });
  const draws = parsed.scene.meshInstances.flatMap(instance => parsed.primitives.filter(p => p.meshIndex === instance.meshIndex)
    .map(primitive => ({ instance, primitive, meshIndex: primitive.meshIndex, primitiveIndex: primitive.primitiveIndex, doubleSided: true })));
  return { source, scene: parsed.scene, materials, draws };
}
const cursor = { cursor: [50, 50], viewport: { x: 0, y: 0, width: 100, height: 100 },
  inverseViewProjection: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) };
function bitmap() { return { width: 4, height: 4, close() {} } as ImageBitmap; }
function canvas() {
  return { width: 0, height: 0, getContext() { return {
    drawImage() {}, getImageData(_x: number, _y: number, width: number, height: number) {
      const data = new Uint8ClampedArray(width * height * 4);
      for (let i = 3; i < data.length; i += 4) data[i] = 255;
      return { data };
    },
  }; } };
}

test('public adapter skips transparent MASK and returns nearest opaque draw identity', async () => {
  const owner = createStaticAlphaPickingOwner(scene(), { createImageBitmap: async () => bitmap(), createCanvas: canvas });
  const hit = await owner.pick(cursor);
  assert.equal(hit.state, 'hit');
  if (hit.state === 'hit') {
    assert.equal(hit.hit.nodeIndex, 1);
    assert.equal(hit.hit.instanceIndex, 1);
    assert.equal(hit.hit.meshIndex, 1);
    assert.ok(hit.hit.distance > 0);
  }
  owner.dispose();
  assert.equal((await owner.pick(cursor)).state, 'unsupported');
});

test('mip-filtered MASK is explicitly unsupported before bitmap decoding', async () => {
  const source = buildViewerAlphaPickingFixtureGlb();
  const offset = new TextDecoder().decode(source).indexOf('"minFilter":9728');
  assert.ok(offset >= 0);
  source.set(new TextEncoder().encode('9987'), offset + '"minFilter":'.length);
  let decodes = 0;
  const owner = createStaticAlphaPickingOwner(scene(source), {
    createImageBitmap: async () => { decodes++; return bitmap(); }, createCanvas: canvas,
  });
  const result = await owner.pick(cursor);
  assert.equal(result.state, 'unsupported');
  if (result.state === 'unsupported') assert.match(result.reason, /filter/i);
  assert.equal(decodes, 0);
  owner.dispose();
});

test('unsupported image decoding fails closed and scene disposal rejects a late decode', async () => {
  let finish!: (image: ImageBitmap) => void;
  let started!: () => void;
  const active = new Promise<void>(resolve => { started = resolve; });
  const owner = createStaticAlphaPickingOwner(scene(), { createImageBitmap: () => { started(); return new Promise(resolve => { finish = resolve; }); }, createCanvas: canvas });
  const pending = owner.pick(cursor);
  await active;
  owner.dispose();
  finish(bitmap());
  assert.equal((await pending).state, 'unsupported');
});
