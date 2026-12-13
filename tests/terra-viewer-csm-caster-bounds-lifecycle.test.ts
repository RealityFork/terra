import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  ViewerCsmCasterBoundsLifecycle,
  type ViewerCsmCasterBoundsFrame,
} from '../src/terra/viewer/lighting/viewer-csm-caster-bounds-lifecycle.ts';
import type { ViewerCsmEligibilityInput } from '../src/terra/viewer/lighting/viewer-csm-eligibility.ts';
import type { ViewerCsmFramePlan } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';

const eligibility: ViewerCsmEligibilityInput = {
  resourcesReady: true,
  shadowsEnabled: true,
  animated: false,
  hasSingularInstances: false,
  skinned: false,
  morphed: false,
  ssao: false,
  specularIbl: false,
  cluster: false,
  compact: false,
  lod: false,
};

function sceneInput(materialIndex?: number) {
  const primitive: StaticPrimitive = {
    meshIndex: 0,
    primitiveIndex: 0,
    mode: 4,
    positions: new Float32Array([-1, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: null,
    indices: new Uint32Array([0, 1, 2]),
    attributes: {},
    ...(materialIndex === undefined ? {} : { materialIndex }),
  };
  return {
    scene: { meshInstances: [{ meshIndex: 0, node: new Node('caster') }] },
    primitives: [primitive],
    materials: [],
  };
}

test('prepares once per scene generation and passes the adapter records through unchanged', () => {
  const lifecycle = new ViewerCsmCasterBoundsLifecycle();
  const generation = lifecycle.beginScene();
  const prepared = lifecycle.prepare(generation, sceneInput());
  assert.equal(prepared.status, 'ready');
  const frame = lifecycle.resolveFrame(generation, eligibility);
  assert.equal(frame.status, 'ready');
  if (frame.status !== 'ready' || prepared.status !== 'ready') return;
  assert.equal(frame.bounds, prepared.records);
  assert.equal(frame.bounds.length, 1);
  assert.equal(lifecycle.prepare(generation, sceneInput()), prepared, 'same generation reuses its bounded scan');

  const status = lifecycle.describeFrame(frame, {
    casterBoundsStatus: 'applied',
  } as ViewerCsmFramePlan);
  assert.match(status, /included in this frame’s cascade fit/);
  assert.match(status, /does not guarantee visible shadow coverage/);
});

test('unsupported adapter input yields no partial bounds and explains baseline coverage limits', () => {
  const lifecycle = new ViewerCsmCasterBoundsLifecycle();
  const generation = lifecycle.beginScene();
  const result = lifecycle.prepare(generation, sceneInput(4));
  assert.equal(result.status, 'fallback');
  if (result.status === 'fallback') assert.deepEqual(result.records, []);

  const frame = lifecycle.resolveFrame(generation, eligibility);
  assert.equal(frame.status, 'baseline-fallback');
  assert.equal(frame.bounds, undefined);
  assert.match(lifecycle.describeFrame(frame), /does not guarantee off-camera shadow coverage/);
  assert.match(lifecycle.describeFrame(frame), /missing material/);
});

test('eligibility gate blocks bounds submission with the existing specific reason', () => {
  const lifecycle = new ViewerCsmCasterBoundsLifecycle();
  const generation = lifecycle.beginScene();
  lifecycle.prepare(generation, sceneInput());

  const frame = lifecycle.resolveFrame(generation, { ...eligibility, animated: true });
  assert.deepEqual(frame, {
    status: 'blocked',
    bounds: undefined,
    reason: 'animation is active',
  });
  assert.match(lifecycle.describeFrame(frame), /CSM is gated: animation is active/);
});

test('scene replacement and invalidation reject stale generations and require a new preparation', () => {
  const lifecycle = new ViewerCsmCasterBoundsLifecycle();
  const first = lifecycle.beginScene();
  lifecycle.prepare(first, sceneInput());
  const second = lifecycle.beginScene();

  const stalePrepare = lifecycle.prepare(first, sceneInput());
  assert.equal(stalePrepare.status, 'fallback');
  const staleFrame = lifecycle.resolveFrame(first, eligibility);
  assert.equal(staleFrame.status, 'baseline-fallback');
  assert.equal(staleFrame.bounds, undefined);
  assert.match(lifecycle.describeFrame(staleFrame), /scene changed/);

  const unprepared = lifecycle.resolveFrame(second, eligibility);
  assert.equal(unprepared.status, 'baseline-fallback');
  assert.match(lifecycle.describeFrame(unprepared), /not been prepared/);

  lifecycle.prepare(second, sceneInput());
  lifecycle.invalidate();
  const invalidated = lifecycle.resolveFrame(second, eligibility);
  assert.equal(invalidated.status, 'baseline-fallback');
  assert.match(lifecycle.describeFrame(invalidated), /scene changed/);
});

test('controller-side fit rejection is surfaced with its numeric reason and no coverage promise', () => {
  const lifecycle = new ViewerCsmCasterBoundsLifecycle();
  const generation = lifecycle.beginScene();
  lifecycle.prepare(generation, sceneInput());
  const frame: ViewerCsmCasterBoundsFrame = lifecycle.resolveFrame(generation, eligibility);
  const status = lifecycle.describeFrame(frame, {
    casterBoundsStatus: 'baseline-fallback',
    casterBoundsFallbackReason: 'expanded cascade Float32 matrix cannot conservatively represent receiver/caster clip bounds',
  } as ViewerCsmFramePlan);
  assert.match(status, /baseline cascade fit/);
  assert.match(status, /does not guarantee off-camera shadow coverage/);
  assert.match(status, /Float32 matrix/);

  const omitted = lifecycle.describeFrame(frame, {
    casterBoundsStatus: 'not-requested',
  } as ViewerCsmFramePlan);
  assert.match(omitted, /prepared bounds were not passed to the controller/);
  assert.match(omitted, /does not guarantee off-camera shadow coverage/);
});
