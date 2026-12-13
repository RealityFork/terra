import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { skinMorphPntAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { planGltfMorphSkinPntViewerScene } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import { buildTerraMorphSkinPntCsmSampleGlb } from './support/terra/viewer/viewer-morph-skin-pnt-csm-sample.ts';

const samplePath = new URL('./fixtures/public/terra-test-morph-skin-csm.glb', import.meta.url);

test('loadable CSM sample imports as a two-clip OPAQUE morph+skin normal-map draw', async () => {
  const binary = new Uint8Array(await readFile(samplePath));
  const generated = buildTerraMorphSkinPntCsmSampleGlb();
  assert.deepEqual(binary, generated, 'the checked-in public GLB must match its deterministic builder');

  const parsed = parseGLB(binary);
  const json = parsed.json as {
    asset?: { generator?: string };
    animations?: unknown[];
    images?: unknown[];
    meshes?: Array<{ primitives?: Array<{ targets?: unknown[] }> }>;
  };
  assert.match(json.asset?.generator ?? '', /morph\+skin CSM sample/);
  assert.equal(json.animations?.length, 2, 'only continuously supported finite clips are included');
  assert.ok((json.images?.length ?? 0) > 0, 'normal-map image must be embedded in the GLB');
  assert.equal(json.meshes?.[0]?.primitives?.[0]?.targets?.length, 2);

  const scene = parseSkinnedSceneGLB(binary, { morphHandling: 'external' });
  const prepared = prepareGltfGpuMorphSkinPntGlb(binary, {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  const plan = planGltfMorphSkinPntViewerScene(scene, [prepared], [{
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
    renderPath: 'direct-pnt-normal-map',
  }], { maxSceneGpuBufferBytes: 4096 });
  assert.equal(plan.entries.length, 1);
  assert.equal(plan.entries[0]!.material.parameters.alphaMode, 'OPAQUE');
  assert.equal(plan.entries[0]!.normalMap.normalTexture.texCoord, 0);
  assert.ok(plan.entries[0]!.primitive.tangents);

  const controller = createGltfMorphSkinPntSceneController(binary, prepared);
  try {
    assert.equal(controller.clipCount, 2);
    for (const clipIndex of [0, 1]) {
      controller.selectClip(clipIndex);
      const pose0 = controller.sample(0);
      const pose1 = controller.sample(0.5);
      assert.equal(pose1.animationIndex, clipIndex);
      assert.ok([...pose1.weights, ...pose1.jointMatrices].every(Number.isFinite));
      const frame0 = skinMorphPntAttributesCpu(prepared, pose0.weights, pose0.jointMatrices);
      const frame1 = skinMorphPntAttributesCpu(prepared, pose1.weights, pose1.jointMatrices);
      assert.ok([...frame1.positions, ...frame1.normals, ...frame1.tangents].every(Number.isFinite));
      assert.notDeepEqual(
        [...frame1.positions],
        [...frame0.positions],
        'each selectable clip must move/deform the skinned mesh over time',
      );
    }
  } finally {
    controller.dispose();
  }
});
