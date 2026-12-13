import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AttributeAwareLodPreparationError,
  MAX_ATTRIBUTE_AWARE_LOD_LEVELS,
  prepareAttributeAwareLods,
} from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';
import { AttributeAwareUnsupportedTopologyError, AttributeAwareWorkBudget } from '../src/terra/geometry/mesh-simplify-attributes.ts';

function fixture() { return createAttributeAwareLodFixture(12); }

test('prepares deterministic reduced levels with monotonic bounds and supported attributes', () => {
  const mesh = fixture();
  const options = { targetTriangleCounts: [60, 180, 120, 180, 100] };
  const prepared = prepareAttributeAwareLods(mesh.input, options);
  assert.equal(prepared.status, 'prepared');
  assert.equal(prepared.levels[0]!.kind, 'source');
  assert.equal(prepared.levels[0]!.triangleCount, mesh.sourceTriangleCount);
  assert.equal(prepared.levels[0]!.objectSpaceErrorBound, 0);
  assert.ok(prepared.levels.length > 1);

  for (let i = 1; i < prepared.levels.length; i += 1) {
    const previous = prepared.levels[i - 1]!, current = prepared.levels[i]!;
    assert.equal(current.kind, 'reduced');
    assert.ok(current.triangleCount < previous.triangleCount);
    assert.ok(current.objectSpaceErrorBound >= previous.objectSpaceErrorBound);
    assert.ok(Number.isFinite(current.objectSpaceErrorBound));
    const diagnostic = prepared.diagnostics.find((entry) =>
      entry.requestedTargetTriangleCount === current.requestedTargetTriangleCount && entry.status === 'added');
    assert.ok(diagnostic, 'each reduced level retains its preparation diagnostic');
    assert.ok(diagnostic.rawObjectSpaceErrorBound !== null);
    const representativeBound = diagnostic.representativeObjectSpaceErrorBound;
    assert.ok(representativeBound !== null && representativeBound !== undefined);
    assert.ok(representativeBound <= diagnostic.rawObjectSpaceErrorBound);
    assert.equal(diagnostic.conservativeObjectSpaceErrorBound, current.objectSpaceErrorBound);
    assert.match(diagnostic.detail, /representative/);
    assert.equal(current.objectSpaceErrorBound, Math.max(
      previous.objectSpaceErrorBound,
      Math.min(diagnostic.rawObjectSpaceErrorBound, representativeBound),
    ));
    assert.equal(current.indices.length / 3, current.triangleCount);
    assert.equal(current.attributes.NORMAL!.length, current.positions.length);
    assert.equal(current.attributes.TEXCOORD_0!.length, current.positions.length / 3 * 2);
    assert.equal(current.attributes.COLOR_0!.length, current.positions.length / 3 * 4);
    for (let vertex = 0; vertex < current.positions.length / 3; vertex += 1) {
      const p = vertex * 3, n = current.attributes.NORMAL!;
      assert.ok(Math.abs(Math.hypot(n[p]!, n[p + 1]!, n[p + 2]!) - 1) < 1e-5);
    }
  }
  assert.equal(prepared.diagnostics.filter((d) => d.status === 'duplicate-target').length, 1);
  assert.ok(prepared.diagnostics.some((d) => d.status === 'added'));
  assert.ok(prepared.levels.every((level) => level.triangleCount < mesh.sourceTriangleCount || level.kind === 'source'));
});

test('repeated preparation returns identical level data and ordered diagnostics', () => {
  const mesh = fixture();
  const options = { targetTriangleCounts: [180, 120, 60] };
  const a = prepareAttributeAwareLods(mesh.input, options);
  const b = prepareAttributeAwareLods(mesh.input, options);
  assert.deepEqual(a.diagnostics, b.diagnostics);
  assert.equal(a.levels.length, b.levels.length);
  for (let i = 0; i < a.levels.length; i += 1) {
    assert.deepEqual(a.levels[i]!.positions, b.levels[i]!.positions);
    assert.deepEqual(a.levels[i]!.indices, b.levels[i]!.indices);
    assert.deepEqual(a.levels[i]!.attributes.NORMAL, b.levels[i]!.attributes.NORMAL);
    assert.deepEqual(a.levels[i]!.attributes.TEXCOORD_0, b.levels[i]!.attributes.TEXCOORD_0);
    assert.deepEqual(a.levels[i]!.attributes.COLOR_0, b.levels[i]!.attributes.COLOR_0);
    assert.equal(a.levels[i]!.objectSpaceErrorBound, b.levels[i]!.objectSpaceErrorBound);
  }
});

test('unexpected runtime failure after an accepted target aborts the whole preparation', () => {
  const baseline = fixture();
  assert.ok(prepareAttributeAwareLods(baseline.input, { targetTriangleCounts: [180] }).levels.length > 1);
  for (const failure of [new RangeError('injected allocation failure'), new Error('injected runtime failure')]) {
    const mesh = fixture(), snapshotCharge = 32 * (mesh.input.positions.length / 3 + mesh.input.indices.length);
    let snapshots = 0;
    class FailingBudget extends AttributeAwareWorkBudget {
      override charge(units: number): void {
        if (units === snapshotCharge && ++snapshots === 2) throw failure;
        super.charge(units);
      }
    }
    assert.throws(() => prepareAttributeAwareLods(mesh.input, { targetTriangleCounts: [180, 120], workBudget:new FailingBudget() }),
      (error: unknown) => error === failure);
    assert.equal(snapshots, 2, 'failure occurs after the first reduced snapshot');
  }
});

test('typed unsupported topology at one target retains prior level and restarts safely', () => {
  const mesh = fixture(), snapshotCharge = 32 * (mesh.input.positions.length / 3 + mesh.input.indices.length);
  let snapshots = 0;
  class FailingBudget extends AttributeAwareWorkBudget {
    override charge(units: number): void {
      if (units === snapshotCharge && ++snapshots === 2) throw new AttributeAwareUnsupportedTopologyError('injected unsupported topology');
      super.charge(units);
    }
  }
  const result = prepareAttributeAwareLods(mesh.input, { targetTriangleCounts: [180, 120, 60], workBudget:new FailingBudget() });
  assert.ok(result.levels.length > 1);
  assert.equal(result.diagnostics[1]?.status, 'failed');
  assert.equal(result.diagnostics[2]?.requestedTargetTriangleCount, 60);
});

test('retains a source-only fallback and diagnoses targets that do not reduce triangles', () => {
  const singleTriangle = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
    attributes: {},
  };
  const prepared = prepareAttributeAwareLods(singleTriangle, { targetTriangleCounts: [1] });
  assert.equal(prepared.status, 'source-only');
  assert.equal(prepared.levels.length, 1);
  assert.equal(prepared.levels[0]!.positions, singleTriangle.positions);
  assert.equal(prepared.levels[0]!.indices, singleTriangle.indices);
  assert.deepEqual(prepared.diagnostics, [{
    requestedTargetTriangleCount: 1,
    status: 'no-reduction',
    actualTriangleCount: 1,
    rawObjectSpaceErrorBound: 0,
    detail: 'target produced no reduction; source fallback remains available',
  }]);
});

test('source-only preparation validates topology without an unused compact snapshot', () => {
  const mesh = fixture();
  const snapshotCharge = 32 * (mesh.input.positions.length / 3 + mesh.input.indices.length);
  const charges: number[] = [];
  class RecordingBudget extends AttributeAwareWorkBudget {
    override charge(units: number): void { charges.push(units); super.charge(units); }
  }
  const result = prepareAttributeAwareLods(mesh.input, { targetTriangleCounts: [], workBudget: new RecordingBudget() });
  assert.equal(result.status, 'source-only');
  assert.equal(result.levels[0]!.positions, mesh.input.positions);
  assert.equal(result.levels[0]!.indices, mesh.input.indices);
  assert.ok(!charges.includes(snapshotCharge), 'source validation does not compact an unused snapshot');
  for (const indices of [new Uint32Array([0, 0, 1]), new Uint32Array([0, 1, 2])]) {
    const input = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]), indices, attributes: {} };
    assert.throws(() => prepareAttributeAwareLods(input, { targetTriangleCounts: [] }), /source mesh is not supported/);
  }
});

test('rejects unsupported attributes and invalid/beyond-budget requests explicitly', () => {
  const mesh = fixture();
  const unsupported = {
    ...mesh.input,
    attributes: { ...mesh.input.attributes, JOINTS_0: new Float32Array(mesh.input.positions.length / 3 * 4) },
  };
  assert.throws(
    () => prepareAttributeAwareLods(unsupported as never, { targetTriangleCounts: [100] }),
    (error: unknown) => error instanceof AttributeAwareLodPreparationError && /unsupported vertex attribute JOINTS_0/.test(error.message),
  );
  assert.throws(() => prepareAttributeAwareLods(mesh.input, { targetTriangleCounts: Array(MAX_ATTRIBUTE_AWARE_LOD_LEVELS + 1).fill(100) }), /at most/);
  assert.throws(() => prepareAttributeAwareLods(mesh.input, { targetTriangleCounts: [0] }), /integer in/);
  assert.throws(() => prepareAttributeAwareLods(mesh.input, { targetTriangleCounts: [mesh.sourceTriangleCount + 1] }), /integer in/);

  // Exercise the public limit with a compact allocation just over the vertex budget.
  const largeInput = {
    positions: new Float32Array(32_769 * 3),
    indices: new Uint32Array([0, 1, 2]),
    attributes: {},
  };
  assert.throws(() => prepareAttributeAwareLods(largeInput, { targetTriangleCounts: [] }), /exceeds/);
});
