import assert from 'node:assert/strict';
import test from 'node:test';
import { viewerCsmBlockReason, type ViewerCsmEligibilityInput } from '../src/terra/viewer/lighting/viewer-csm-eligibility.ts';

const ready: ViewerCsmEligibilityInput = {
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

test('CSM permits only the prepared static direct subset', () => {
  assert.equal(viewerCsmBlockReason(ready), undefined);
});

test('CSM gates every incompatible render mode with a specific diagnostic', () => {
  assert.match(viewerCsmBlockReason({ ...ready, resourcesReady: false })!, /resources are not ready/);
  const blocked: Array<[keyof ViewerCsmEligibilityInput, string]> = [
    ['shadowsEnabled', 'Enable the directional-shadow checkbox'],
    ['animated', 'animation is active'],
    ['hasSingularInstances', 'singular transforms skipped'],
    ['skinned', 'GPU skinning is active'],
    ['morphed', 'GPU morphing is active'],
    ['ssao', 'SSAO is enabled'],
    ['specularIbl', 'specular IBL is enabled'],
    ['cluster', 'Cluster/Workgroup compact'],
    ['compact', 'Cluster/Workgroup compact'],
    ['lod', 'attribute-aware LOD is active'],
  ];
  for (const [key, message] of blocked) {
    assert.match(viewerCsmBlockReason({ ...ready, [key]: key === 'shadowsEnabled' ? false : true })!, new RegExp(message));
  }
});
