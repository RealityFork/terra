import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { buildMorphSkinPntGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import {
  beginGltfMorphSkinPntViewerSceneFrame,
  planGltfMorphSkinPntViewerScene,
  type GltfMorphSkinPntViewerFrameItem,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import type { GltfGpuMorphSkinPntFrame, GltfGpuMorphSkinPntInstance } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';

function makeFixture() {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const scene = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const request = { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0, renderPath: 'direct-pnt-normal-map' as const };
  return { glb, scene, prepared, request };
}

test('generated animated GLB maps exactly to an OPAQUE UV0 tangent normal-map scene plan and exact GPU cap', () => {
  const { scene, prepared, request } = makeFixture();
  const fixedBytes = 836;
  const plan = planGltfMorphSkinPntViewerScene(scene, [prepared], [request], {
    maxPrimitiveGpuBufferBytes: fixedBytes,
    maxSceneGpuBufferBytes: fixedBytes,
  });
  assert.equal(plan.entries.length, 1);
  assert.equal(plan.fixedGpuBufferBytes, fixedBytes);
  assert.equal(plan.entries[0]!.normalMap.normalTexture.index, 0);
  assert.equal(plan.entries[0]!.normalMap.normalTexture.texCoord, 0);
  assert.equal(plan.entries[0]!.primitive.tangents?.length, 12);
  assert.equal(plan.entries[0]!.primitive.texcoords0?.length, 6);
  assert.equal(plan.entries[0]!.material.parameters.alphaMode, 'OPAQUE');
});

test('scene planner rejects incomplete/duplicate identity, unsupported draw routes, caps and incompatible materials', () => {
  const { scene, prepared, request } = makeFixture();
  assert.throws(() => planGltfMorphSkinPntViewerScene(scene, [prepared], [], {
    maxSceneGpuBufferBytes: 4096,
  }), /coverage/);
  assert.throws(() => planGltfMorphSkinPntViewerScene(scene, [prepared], [
    request, request,
  ], { maxSceneGpuBufferBytes: 4096 }), /coverage|duplicated/);
  assert.throws(() => planGltfMorphSkinPntViewerScene(scene, [prepared], [
    { ...request, renderPath: 'uv1' },
  ], { maxSceneGpuBufferBytes: 4096 }), /direct-pnt-normal-map/);
  assert.throws(() => planGltfMorphSkinPntViewerScene(scene, [prepared], [request], {
    maxPrimitiveGpuBufferBytes: 835,
    maxSceneGpuBufferBytes: 4096,
  }), /maxPrimitiveGpuBufferBytes/);
  assert.throws(() => planGltfMorphSkinPntViewerScene(scene, [prepared], [request], {
    maxPrimitiveGpuBufferBytes: 4096,
    maxSceneGpuBufferBytes: 835,
  }), /maxSceneGpuBufferBytes/);

  const blendGlb = buildMorphSkinPntGlb({ normalMap: true, alphaMode: 'BLEND' });
  const parsed = parseSkinnedSceneGLB(blendGlb, { morphHandling: 'external' });
  assert.throws(() => planGltfMorphSkinPntViewerScene(parsed, [prepared], [request], {
    maxSceneGpuBufferBytes: 4096,
  }), /OPAQUE/);
});

test('real imported timeline yields one paired weights+joint pose for the same absolute sample time', () => {
  const { glb, prepared } = makeFixture();
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    const first = controller.selectClip(0);
    const half = controller.sample(0.5);
    assert.equal(first.timeSeconds, 0);
    assert.equal(half.timeSeconds, 0.5);
    assert.equal(half.animationIndex, first.animationIndex);
    assert.equal(half.weights.length, 2);
    assert.equal(half.jointMatrices.length, 16);
    assert.notDeepEqual([...half.weights], [...first.weights]);
    assert.notDeepEqual([...half.jointMatrices], [...first.jointMatrices]);
    const alternate = controller.selectClip(1);
    assert.equal(alternate.animationIndex, 1);
    assert.equal(alternate.timeSeconds, 0);
    assert.ok([...alternate.weights, ...alternate.jointMatrices].every(Number.isFinite));
  } finally {
    controller.dispose();
  }
});

test('scene transaction samples before encoding, shares one timeline and cancels all reservations on record failure', () => {
  const { scene, prepared, request } = makeFixture();
  const plan = planGltfMorphSkinPntViewerScene(scene, [prepared], [request], {
    maxSceneGpuBufferBytes: 4096,
  });
  const events: string[] = [];
  const pose = {
    animationIndex: 0,
    timeSeconds: 0.25,
    targetCount: 2,
    weights: new Float32Array([0.25, 0.75]),
    jointMatrices: new Float32Array(16),
  };
  const makeItem = (label: string, failEncode = false): GltfMorphSkinPntViewerFrameItem => {
    const controller = { sample(time: number) { events.push(label + ':sample:' + time); return { ...pose, timeSeconds: time }; } };
    const instance = {
      targetCount: 2,
      beginFrame(weights: ArrayLike<number>, matrices: ArrayLike<number>) {
        events.push(label + ':begin:' + [...weights].join(','));
        assert.equal(matrices.length, 16);
        const frame: GltfGpuMorphSkinPntFrame = {
          encode() { events.push(label + ':encode'); if (failEncode) throw new Error('encode failed'); },
          draw() { events.push(label + ':draw'); },
          commit() { events.push(label + ':commit'); },
          cancel() { events.push(label + ':cancel'); },
        };
        return frame;
      },
    } as unknown as GltfGpuMorphSkinPntInstance;
    return { plan: plan.entries[0]!, instance, controller: controller as never, setupDrawState() {} };
  };

  const goodA = makeItem('A');
  const goodB = makeItem('B');
  const frame = beginGltfMorphSkinPntViewerSceneFrame([goodA, goodB], 0.25);
  assert.deepEqual(events.slice(0, 4), [
    'A:sample:0.25', 'A:begin:0.25,0.75', 'B:sample:0.25', 'B:begin:0.25,0.75',
  ]);
  frame.encode({} as GPUCommandEncoder);
  frame.draw({} as GPURenderPassEncoder);
  frame.commit();
  assert.equal(events.filter((event) => event.endsWith(':encode')).length, 2);
  assert.equal(events.filter((event) => event.endsWith(':draw')).length, 2);
  assert.equal(events.filter((event) => event.endsWith(':commit')).length, 2);

  events.length = 0;
  const failed = beginGltfMorphSkinPntViewerSceneFrame([makeItem('C'), makeItem('D', true)], 0.25);
  assert.throws(() => failed.encode({} as GPUCommandEncoder), /encode failed/);
  assert.throws(() => failed.commit(), /successful encode and draw/);
  failed.cancel();
  assert.equal(events.filter((event) => event.endsWith(':cancel')).length, 2);
});
