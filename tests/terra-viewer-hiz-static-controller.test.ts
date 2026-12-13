import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerHiZStaticController } from '../src/terra/viewer/geometry/viewer-hiz-static-controller.ts';

function fixture() {
  let recorded: any;
  const coordinator = { update(input: unknown) { recorded = input; return { mode: 'direct' }; },
    snapshot: () => ({ mode: 'direct', generation: 1 }) };
  const snapshot = { device: {}, sceneIdentity: {}, cluster: {}, clusterAdapter: {}, packedIndexBuffers: new Map(),
    drawItems: [{ instance: { visible: true }, material: { alphaMode: 'OPAQUE' } }],
    viewProjection: new Float32Array(16), width: 100, height: 50, requested: true, postprocessBlocked: false,
    animated: false, skinned: false, morphed: false, ssaoActive: false, shadowsActive: false,
    clusterActive: false, compactActive: false, lodActive: false };
  const controller = createViewerHiZStaticController({ coordinator, read: () => snapshot,
    pipelineFor() {}, bindGeometry() {}, encodeColor() {}, setStatus() {}, disableRequested() {} } as any);
  return { snapshot, controller, get recorded() { return recorded; } };
}
test('static Hi-Z gate reflects scene and effect compatibility', () => {
  const f = fixture();
  f.controller.gateSnapshot();
  assert.equal(f.recorded.gate.requested, true);
  assert.equal(f.recorded.gate.sceneReady, true);
  assert.equal(f.recorded.gate.allVisibleMaterialsOpaque, true);
  f.snapshot.postprocessBlocked = true;
  f.snapshot.drawItems[0]!.material.alphaMode = 'BLEND';
  f.snapshot.animated = true;
  f.controller.gateSnapshot();
  assert.equal(f.recorded.gate.requested, false);
  assert.equal(f.recorded.gate.allVisibleMaterialsOpaque, false);
  assert.equal(f.recorded.gate.hasAnimatedNodeTransforms, true);
});
test('missing required static resources prevents submission', () => {
  const f = fixture();
  f.snapshot.clusterAdapter = undefined as any;
  assert.equal(f.controller.render(), false);
});
