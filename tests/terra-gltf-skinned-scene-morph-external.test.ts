import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  GltfSkinnedSceneError,
  parseSkinnedSceneGLB,
} from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  createGltfMorphSkinPntSceneController,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-fixture.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';

function rebuildGlb(glb: Uint8Array, mutate: (document: Record<string, unknown>) => void): Uint8Array {
  const parsed = parseGLB(glb);
  if (!parsed.bin) throw new Error('fixture GLB has no BIN chunk');
  const document = JSON.parse(JSON.stringify(parsed.json)) as Record<string, unknown>;
  mutate(document);
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonChunk = new Uint8Array((jsonBytes.byteLength + 3) & ~3);
  jsonChunk.fill(0x20);
  jsonChunk.set(jsonBytes);
  const binChunk = new Uint8Array((parsed.bin.byteLength + 3) & ~3);
  binChunk.set(parsed.bin);
  const total = 12 + 8 + jsonChunk.byteLength + 8 + binChunk.byteLength;
  const result = new Uint8Array(total);
  const header = new DataView(result.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, total, true);
  header.setUint32(12, jsonChunk.byteLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  result.set(jsonChunk, 20);
  const binHeader = 20 + jsonChunk.byteLength;
  header.setUint32(binHeader, binChunk.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(binChunk, binHeader + 8);
  return result;
}

test('skinned-scene parser keeps default morph rejection and explicit external opt-in returns base streams', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  assert.throws(() => parseSkinnedSceneGLB(glb), GltfSkinnedSceneError);

  const imported = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
  assert.equal(imported.primitives.length, 1);
  assert.equal(imported.meshInstances.length, 1);
  assert.equal(imported.primitives[0]!.vertexCount, 3);
  assert.equal(imported.meshInstances[0]!.skin.joints.length, 1);
  assert.deepEqual(imported.primitives[0]!.positions, new Float32Array([
    -0.35, -0.3, 0, 0.35, -0.3, 0, 0, 0.35, 0,
  ]));
  assert.deepEqual(imported.animations.map((clip) => clip.animationIndex), [0, 1, 2]);

  const weightsOnly = rebuildGlb(glb, (document) => {
    const animations = document.animations as Array<Record<string, unknown>>;
    const first = animations[0]!;
    const channels = first.channels as Array<{ target: { path: string } }>;
    animations[0] = { ...first, channels: channels.filter((channel) => channel.target.path === 'weights') };
  });
  const weightsOnlySceneClip = parseSkinnedSceneGLB(weightsOnly, { morphHandling: 'external' });
  assert.deepEqual(weightsOnlySceneClip.animations.map((clip) => clip.animationIndex), [1, 2],
    'weights-only clip remains the external morph evaluator\'s responsibility');
});

test('external morph import filters weights channels from scene clips but preserves same-time joint TRS', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const imported = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  const morphSkin = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    const pairPose = morphSkin.selectClip(0);
    const weightsAtStart = pairPose.weights.slice();
    const startPalette = pairPose.jointMatrices.slice();

    imported.animations.find((clip) => clip.animationIndex === 0)!.update(0.5, { loop: true });
    const importedPalette = imported.computeJointMatrices(imported.meshInstances[0]!);
    const pairMidPose = morphSkin.sample(0.5);

    assert.notDeepEqual(pairMidPose.weights, weightsAtStart);
    assert.notDeepEqual(pairMidPose.jointMatrices, startPalette);
    assert.equal(importedPalette.length, pairMidPose.jointMatrices.length);
    for (let i = 0; i < importedPalette.length; i += 1) {
      assert.ok(Math.abs(importedPalette[i]! - pairMidPose.jointMatrices[i]!) < 1e-6,
        `joint matrix component ${i} diverged between external TRS and paired sample`);
    }
    assert.deepEqual(imported.primitives[0]!.positions, prepared.source.positions,
      'the importer exposes bind-pose/base streams; the external evaluator owns deformation');
  } finally {
    morphSkin.dispose();
  }
});

test('external opt-in rejects unsupported target semantics, malformed weights, and extensions', () => {
  assert.throws(
    () => parseSkinnedSceneGLB(buildMorphSkinPntGlb({ tangentMorph: true }), { morphHandling: 'external' }),
    /TANGENT is unsupported for external morph handling/,
  );

  const glb = buildMorphSkinPntAnimatedGlb();
  const badWeights = rebuildGlb(glb, (document) => {
    const nodes = document.nodes as Array<Record<string, unknown>>;
    nodes[0] = { ...nodes[0], weights: [0] };
  });
  assert.throws(
    () => parseSkinnedSceneGLB(badWeights, { morphHandling: 'external' }),
    /weights count must match morph target count/,
  );

  const withExtension = rebuildGlb(glb, (document) => { document.extensionsUsed = ['EXT_not_supported']; });
  assert.throws(
    () => parseSkinnedSceneGLB(withExtension, { morphHandling: 'external' }),
    /extensionsUsed are not supported/,
  );
});

test('external morph opt-in decodes target accessors, rejects invalid backing ranges, and applies aggregate decoded cap', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const invalidStorage = rebuildGlb(glb, (document) => {
    const meshes = document.meshes as Array<{ primitives: Array<{ targets: Array<{ POSITION: number }> }> }>;
    const accessors = document.accessors as Array<Record<string, unknown>>;
    const targetAccessor = meshes[0]!.primitives[0]!.targets[0]!.POSITION;
    accessors[targetAccessor] = { ...accessors[targetAccessor], bufferView: 999999 };
  });
  assert.throws(
    () => parseSkinnedSceneGLB(invalidStorage, { morphHandling: 'external' }),
    /external morph accessor .* could not be decoded/,
  );

  const parsed = parseGLB(glb);
  const document = parsed.json as {
    meshes: Array<{ primitives: Array<{ targets: Array<Record<string, number>> }> }>;
    accessors: Array<{ count: number }>;
  };
  const targetIndices = new Set<number>();
  for (const target of document.meshes[0]!.primitives[0]!.targets) {
    for (const accessorIndex of Object.values(target)) targetIndices.add(accessorIndex);
  }
  const targetDecodedBytes = Array.from(targetIndices).reduce(
    (total, accessorIndex) => total + document.accessors[accessorIndex]!.count * 3 * Float64Array.BYTES_PER_ELEMENT,
    0,
  );
  assert.ok(targetDecodedBytes > 1);
  assert.throws(
    () => parseSkinnedSceneGLB(glb, { morphHandling: 'external', maxDecodedBytes: targetDecodedBytes - 1 }),
    /external morph target accessors exceed aggregate maxDecodedBytes/,
  );
});

test('external morph opt-in rejects non-finite target delta bytes', () => {
  const corrupted = buildMorphSkinPntAnimatedGlb().slice();
  const parsed = parseGLB(corrupted);
  if (!parsed.bin) throw new Error('fixture GLB has no BIN chunk');
  const document = parsed.json as {
    meshes: Array<{ primitives: Array<{ targets: Array<{ POSITION: number }> }> }>;
    accessors: Array<{ bufferView: number; byteOffset?: number }>;
    bufferViews: Array<{ byteOffset?: number }>;
  };
  const accessorIndex = document.meshes[0]!.primitives[0]!.targets[0]!.POSITION;
  const accessor = document.accessors[accessorIndex]!;
  const view = document.bufferViews[accessor.bufferView]!;
  const absoluteOffset = corrupted.byteOffset + parsed.bin.byteOffset + (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
  new DataView(corrupted.buffer).setFloat32(absoluteOffset, Number.NaN, true);
  assert.throws(
    () => parseSkinnedSceneGLB(corrupted, { morphHandling: 'external' }),
    /must be finite and representable as FLOAT/,
  );
});
