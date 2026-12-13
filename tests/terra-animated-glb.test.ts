import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedSceneGLB, parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';

function makeAnimatedGlb(): Uint8Array {
  const chunks: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let byteOffset = 0;

  const addFloatAccessor = (
    values: number[],
    type: 'SCALAR' | 'VEC3',
    bounds?: { min: number[]; max: number[] },
  ): number => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(index * 4, value, true));
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
    chunks.push(bytes);
    const index = accessors.length;
    accessors.push({
      bufferView: bufferViews.length - 1,
      componentType: 5126,
      count: values.length / (type === 'SCALAR' ? 1 : 3),
      type,
      ...(bounds === undefined ? {} : { min: bounds.min, max: bounds.max }),
    });
    byteOffset += bytes.byteLength;
    return index;
  };

  const positions = addFloatAccessor(
    [0, 0, 0, 1, 0, 0, 0, 1, 0],
    'VEC3',
    { min: [0, 0, 0], max: [1, 1, 0] },
  );
  const times = addFloatAccessor([0, 1], 'SCALAR', { min: [0], max: [1] });
  const translation = addFloatAccessor([1, 0, 0, 11, 0, 0], 'VEC3');
  const payload = new Uint8Array(byteOffset);
  let cursor = 0;
  for (const chunk of chunks) {
    payload.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: payload.byteLength }],
    bufferViews,
    accessors,
    meshes: [{ name: 'animated triangle', primitives: [{ attributes: { POSITION: positions } }] }],
    nodes: [
      { name: 'root', translation: [10, 0, 0], children: [1] },
      { name: 'child', translation: [1, 0, 0], mesh: 0 },
    ],
    scenes: [{ nodes: [0] }],
    scene: 0,
    animations: [{
      name: 'move child',
      samplers: [{ input: times, output: translation, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
    }],
  };
  return encodeGlb(document, payload);
}

function encodeGlb(document: Record<string, unknown>, payload: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binLength = Math.ceil(payload.byteLength / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(payload, binHeader + 8);
  return glb;
}

function changeDocument(glb: Uint8Array, change: (document: Record<string, any>) => void): Uint8Array {
  const parsed = parseGLB(glb);
  const document = structuredClone(parsed.json) as Record<string, any>;
  change(document);
  return encodeGlb(document, parsed.bin ?? new Uint8Array());
}

test('loads an animated GLB and applies translation clips through child world transforms', () => {
  const bytes = makeAnimatedGlb();
  const loaded = parseAnimatedSceneGLB(bytes);
  const root = loaded.scene.getNode(0)!;
  const child = loaded.scene.getNode(1)!;

  assert.equal(loaded.animations.length, 1);
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances[0]!.node, child);
  assert.equal(loaded.animations[0]!.duration, 1);

  loaded.animations[0]!.update(0);
  assert.deepEqual(Array.from(child.worldMatrix.slice(12, 15)), [11, 0, 0]);
  loaded.animations[0]!.update(0.5);
  assert.deepEqual(Array.from(root.worldMatrix.slice(12, 15)), [10, 0, 0]);
  assert.deepEqual(Array.from(child.worldMatrix.slice(12, 15)), [16, 0, 0]);
  loaded.animations[0]!.update(1);
  assert.deepEqual(Array.from(child.worldMatrix.slice(12, 15)), [21, 0, 0]);
  loaded.animations[0]!.reset();
  assert.deepEqual(Array.from(child.worldMatrix.slice(12, 15)), [11, 0, 0]);
});

test('keeps static entry points rejecting animations and requires explicit external handling', () => {
  const bytes = makeAnimatedGlb();
  assert.throws(() => parseStaticSceneGLB(bytes), /animations are unsupported/);
  assert.throws(() => parseStaticGLB(bytes, { sceneHandling: 'external' }), /animations are unsupported/);

  const decoded = parseGLB(bytes);
  const external = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    animationHandling: 'external',
  });
  assert.equal(external.primitives.length, 1);
  assert.equal(decoded.json.animations instanceof Array, true);
});

test('static TRS import projects channels to the chosen scene and preserves skin/morph rejection', () => {
  const bytes = makeAnimatedGlb();
  const outsideScene = changeDocument(bytes, (document) => {
    document.nodes.push({ name: 'unselected animation target' });
    document.scenes.push({ nodes: [2] });
    document.animations[0].channels.push({ sampler: 0, target: { node: 2, path: 'translation' } });
    document.animations.push({ samplers: structuredClone(document.animations[0].samplers),
      channels: [{ sampler: 0, target: { node: 2, path: 'translation' } }] });
  });
  const first = parseAnimatedSceneGLB(outsideScene, 0);
  assert.equal(first.animations.length, 2);
  assert.deepEqual(first.animations.map(clip => [clip.animationIndex, clip.startTime, clip.duration]), [[0, 0, 1], [1, 0, 0]]);
  first.animations[0]!.update(0.5);
  assert.equal(first.scene.getNode(1)!.worldMatrix[12], 16);
  const beforeNoop = Array.from(first.scene.getNode(1)!.worldMatrix);
  first.animations[1]!.update(10, { loop: true });
  assert.deepEqual(Array.from(first.scene.getNode(1)!.worldMatrix), beforeNoop);
  const second = parseAnimatedSceneGLB(outsideScene, 1);
  second.animations[0]!.update(0.5);
  assert.equal(second.scene.getNode(2)!.worldMatrix[12], 6);
  const invalid = changeDocument(outsideScene, (document) => { document.animations[0].channels[1].target.node = 99; });
  assert.throws(() => parseAnimatedSceneGLB(invalid, 0), /existing node/);

  const skin = changeDocument(bytes, (document) => {
    document.skins = [{ joints: [0] }];
    document.nodes[1].skin = 0;
  });
  assert.throws(() => parseAnimatedSceneGLB(skin), /skin/);

  const morph = changeDocument(bytes, (document) => {
    document.meshes[0].primitives[0].targets = [{ POSITION: 0 }];
  });
  assert.throws(() => parseAnimatedSceneGLB(morph), /morph targets are unsupported/);
  assert.equal(
    parseStaticGLB(makeAnimatedGlb(), { animationHandling: 'external', sceneHandling: 'external' }).primitives.length,
    1,
  );
});

test('rejects additional or external core buffers in an animated GLB', () => {
  const bytes = makeAnimatedGlb();
  const extra = changeDocument(bytes, (document) => {
    document.buffers.push({ byteLength: 0, uri: 'extra.bin' });
  });
  assert.throws(() => parseAnimatedSceneGLB(extra), /at most one core buffer/);

  const external = changeDocument(bytes, (document) => {
    document.buffers[0].uri = 'mesh.bin';
  });
  assert.throws(() => parseAnimatedSceneGLB(external), /External or data-URI buffers are unsupported/);
});
