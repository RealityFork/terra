import assert from 'node:assert/strict';
import test from 'node:test';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { GltfAnimatedSceneError, prepareSceneAnimations } from '../src/terra/gltf/animation/gltf-animated-scene.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function makeAnimatedDocument() {
  const chunks: Uint8Array[] = [];
  const bufferViews: Record<string, number>[] = [];
  const accessors: Record<string, unknown>[] = [];
  let byteOffset = 0;

  const addAccessor = (values: number[], type: 'SCALAR' | 'VEC3' | 'VEC4') => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(index * 4, value, true));
    const bufferView = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.length });
    chunks.push(bytes);
    byteOffset += bytes.length;
    const components = type === 'SCALAR' ? 1 : type === 'VEC3' ? 3 : 4;
    const count = values.length / components;
    accessors.push({
      bufferView,
      componentType: 5126,
      count,
      type,
      ...(type === 'SCALAR' ? { min: [Math.min(...values)], max: [Math.max(...values)] } : {}),
    });
    return accessors.length - 1;
  };

  const times = addAccessor([0, 1], 'SCALAR');
  const rootTranslation = addAccessor([10, 0, 0, 20, 0, 0], 'VEC3');
  const childTranslation = addAccessor([1, 0, 0, 3, 0, 0], 'VEC3');
  const childRotation = addAccessor([0, 0, 0, 1, 0, 0, Math.SQRT1_2, Math.SQRT1_2], 'VEC4');
  const binary = new Uint8Array(byteOffset);
  let cursor = 0;
  for (const chunk of chunks) {
    binary.set(chunk, cursor);
    cursor += chunk.length;
  }

  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.length }],
    bufferViews,
    accessors,
    nodes: [
      { name: 'root', translation: [10, 0, 0], children: [1] },
      { name: 'child', translation: [1, 0, 0] },
    ],
    scenes: [{ nodes: [0] }],
    scene: 0,
    animations: [
      {
        samplers: [
          { input: times, output: rootTranslation, interpolation: 'LINEAR' },
          { input: times, output: childTranslation, interpolation: 'LINEAR' },
        ],
        channels: [
          { sampler: 0, target: { node: 0, path: 'translation' } },
          { sampler: 1, target: { node: 1, path: 'translation' } },
        ],
      },
      {
        samplers: [{ input: times, output: childRotation, interpolation: 'LINEAR' }],
        channels: [{ sampler: 0, target: { node: 1, path: 'rotation' } }],
      },
    ],
  };
  return { document, buffers: [binary] };
}

function close(actual: number, expected: number, epsilon = 1e-5): void {
  assert.ok(Math.abs(actual - expected) <= epsilon, `expected ${expected}, got ${actual}`);
}

test('prepares two real glTF accessor clips for a parent and child scene and supports seek/reset', () => {
  const { document, buffers } = makeAnimatedDocument();
  const scene = importGltfScene(document);
  const clips = prepareSceneAnimations(document, buffers, scene);
  const root = scene.getNode(0)!;
  const child = scene.getNode(1)!;

  assert.equal(clips.length, 2);
  assert.deepEqual(clips.map((clip) => clip.duration), [1, 1]);

  clips[0]!.update(0.5);
  close(root.worldMatrix[12], 15);
  close(child.worldMatrix[12], 17);
  clips[0]!.update(1);
  close(child.worldMatrix[12], 23);
  clips[0]!.update(0.5);
  close(root.worldMatrix[12], 15);
  close(child.worldMatrix[12], 17);

  clips[0]!.reset();
  close(root.worldMatrix[12], 10);
  close(child.worldMatrix[12], 11);
  clips[1]!.update(0.5);
  close(child.worldMatrix[12], 11);
  close(child.worldMatrix[13], 0);
  close(child.worldMatrix[0], Math.SQRT1_2);
  close(child.worldMatrix[1], Math.SQRT1_2);
  clips[1]!.update(0.5);
  close(child.worldMatrix[12], 11);
  close(child.worldMatrix[13], 0);
  close(child.worldMatrix[0], Math.SQRT1_2);
  close(child.worldMatrix[1], Math.SQRT1_2);
  clips[1]!.reset();
  close(child.worldMatrix[12], 11);
  close(child.worldMatrix[13], 0);

  clips[0]!.update(0.5);
  close(root.worldMatrix[12], 15);
  close(child.worldMatrix[12], 17);
  clips[0]!.update(0.5);
  close(child.worldMatrix[12], 17);
});

test('rejects an animation that targets a node outside the selected glTF scene', () => {
  const { document, buffers } = makeAnimatedDocument();
  document.nodes.push({ name: 'outside' });
  document.scenes.push({ nodes: [2] });
  document.animations[1]!.channels[0]!.target.node = 2;
  const selectedScene = importGltfScene(document, 0);

  assert.throws(
    () => prepareSceneAnimations(document, buffers, selectedScene),
    (error: unknown) => error instanceof GltfAnimatedSceneError &&
      /animation 1 channel 0 targets node 2 outside the selected scene/.test(error.message),
  );
});

test('opt-in selected-scene projection keeps clips and does not mutate target records', () => {
  const { document, buffers } = makeAnimatedDocument();
  document.nodes.push({ name: 'outside' });
  document.scenes.push({ nodes: [2] });
  document.animations[1]!.channels[0]!.target.node = 2;
  const outsideTimes = new Float32Array([3, 4]);
  document.buffers.push({ byteLength: outsideTimes.byteLength });
  document.bufferViews.push({ buffer: 1, byteOffset: 0, byteLength: outsideTimes.byteLength });
  document.accessors.push({ bufferView: document.bufferViews.length - 1, componentType: 5126,
    count: 2, type: 'SCALAR', min: [3], max: [4] });
  const outsideTimeAccessor = document.accessors.length - 1;
  document.animations[0]!.samplers.push({ input: outsideTimeAccessor, output: 1, interpolation: 'LINEAR' });
  document.animations[0]!.channels.push({ sampler: 2, target: { node: 2, path: 'translation' } });
  document.animations[1]!.samplers[0]!.input = outsideTimeAccessor;
  buffers.push(new Uint8Array(outsideTimes.buffer));
  const original = structuredClone(document);
  const scene = importGltfScene(document, 0);
  const clips = prepareSceneAnimations(document, buffers, scene, { outsideSceneTargets: 'ignore' });
  assert.deepEqual(clips.map(clip => [clip.animationIndex, clip.startTime, clip.duration]), [[0, 0, 1], [1, 0, 0]]);
  clips[0]!.update(0.5);
  close(scene.getNode(1)!.worldMatrix[12], 17);
  const before = Array.from(scene.getNode(1)!.worldMatrix);
  clips[1]!.update(1);
  assert.deepEqual(Array.from(scene.getNode(1)!.worldMatrix), before);
  assert.deepEqual(document, original);
  document.animations[1]!.channels[0]!.target.node = 999;
  assert.throws(() => prepareSceneAnimations(document, buffers, scene, { outsideSceneTargets: 'ignore' }), /existing node/);
});

test('validates the imported scene and its indexed node lookup', () => {
  const { document, buffers } = makeAnimatedDocument();
  assert.throws(() => prepareSceneAnimations(document, buffers, null as never), /ImportedGltfScene object/);

  const listedNode = new Node('listed');
  const unlistedNode = new Node('unlisted');
  const malformed = {
    sceneIndex: 0,
    roots: [listedNode],
    nodes: [listedNode],
    meshInstances: [],
    getNode: () => unlistedNode,
  };
  assert.throws(
    () => prepareSceneAnimations(document, buffers, malformed),
    /must return a listed Terra Node/,
  );
});

test('returns an empty clip list when the valid document has no animations', () => {
  const { document, buffers } = makeAnimatedDocument();
  delete (document as { animations?: unknown }).animations;
  assert.deepEqual(prepareSceneAnimations(document, buffers, importGltfScene(document)), []);
});
