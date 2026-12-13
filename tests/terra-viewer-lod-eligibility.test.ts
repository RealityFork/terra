import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assessViewerLodEligibility,
  type ViewerLodEligibilityContext,
} from '../src/terra/viewer/geometry/viewer-lod-eligibility.ts';

const staticContext: ViewerLodEligibilityContext = {
  isStatic: true,
  hasSkin: false,
  hasMorphTargets: false,
};

function primitive(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    mode: 4,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
    normals: null,
    attributes: {
      POSITION: { count: 3, componentsPerElement: 3 },
    },
    ...overrides,
  };
}

test('accepts a well-formed static POSITION-only triangle primitive', () => {
  assert.deepEqual(
    assessViewerLodEligibility(primitive(), staticContext),
    { eligible: true, reason: null, positionCount: 3, triangleCount: 1 },
  );
});

test('returns explicit skips for dynamic, skinned, and morphed primitives', () => {
  assert.equal(
    assessViewerLodEligibility(primitive(), { ...staticContext, isStatic: false }).reason,
    'dynamic-primitive',
  );
  assert.equal(
    assessViewerLodEligibility(primitive(), { ...staticContext, hasSkin: true }).reason,
    'skinned-primitive',
  );
  assert.equal(
    assessViewerLodEligibility(primitive({
      attributes: {
        POSITION: { count: 3, componentsPerElement: 3 },
        JOINTS_0: { count: 3, componentsPerElement: 4 },
      },
    }), staticContext).reason,
    'skinned-primitive',
  );
  assert.equal(
    assessViewerLodEligibility(primitive(), { ...staticContext, hasMorphTargets: true }).reason,
    'morph-targets',
  );
  assert.equal(assessViewerLodEligibility(primitive({ targets: [] }), staticContext).reason, 'morph-targets');
});

test('skips non-triangle modes and supplied normals', () => {
  assert.equal(assessViewerLodEligibility(primitive({ mode: 5 }), staticContext).reason, 'non-triangle-mode');
  assert.equal(
    assessViewerLodEligibility(primitive({ normals: new Float32Array(9) }), staticContext).reason,
    'normals-present',
  );
});

test('skips any vertex attribute beyond POSITION', () => {
  const candidate = primitive({
    attributes: {
      POSITION: { count: 3, componentsPerElement: 3 },
      TEXCOORD_0: { count: 3, componentsPerElement: 2 },
    },
  });
  assert.equal(assessViewerLodEligibility(candidate, staticContext).reason, 'attributes-not-position-only');
});

test('reports malformed context and primitive input without throwing', () => {
  assert.equal(assessViewerLodEligibility(null, staticContext).reason, 'malformed-primitive');
  assert.equal(assessViewerLodEligibility(primitive(), null as unknown as ViewerLodEligibilityContext).reason, 'malformed-primitive');
  assert.equal(assessViewerLodEligibility({ ...primitive(), attributes: {} }, staticContext).reason, 'malformed-primitive');
  assert.equal(assessViewerLodEligibility(primitive({ positions: [0, 0, 0] }), staticContext).reason, 'invalid-position-data');
  assert.equal(
    assessViewerLodEligibility(primitive({ positions: new Float32Array([0, 0, 0, NaN, 0, 0, 0, 1, 0]) }), staticContext).reason,
    'invalid-position-data',
  );
  assert.equal(assessViewerLodEligibility(primitive({ indices: new Uint32Array([0, 1]) }), staticContext).reason, 'invalid-index-data');
  assert.equal(assessViewerLodEligibility(primitive({ indices: new Uint32Array([0, 1, 3]) }), staticContext).reason, 'invalid-index-data');
});

test('treats throwing property access as malformed input', () => {
  const value = primitive();
  Object.defineProperty(value, 'positions', {
    get() { throw new Error('unexpected getter'); },
  });
  assert.equal(assessViewerLodEligibility(value, staticContext).reason, 'malformed-primitive');
});
