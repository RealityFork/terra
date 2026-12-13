import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { AttributeAwareWorkBudget, AttributeAwareWorkBudgetExceededError } from '../src/terra/geometry/mesh-simplify-attributes.ts';

function grid(n: number) {
  const positions: number[] = [], normals: number[] = [], uvs: number[] = [], indices: number[] = [];
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    positions.push(x, y, 0); normals.push(0, 0, 1); uvs.push(x / n, y / n);
  }
  for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) {
    const a = y * n + x; indices.push(a, a + 1, a + n + 1, a, a + n + 1, a + n);
  }
  return { positions: new Float32Array(positions), indices: new Uint32Array(indices),
    attributes: { NORMAL: new Float32Array(normals), TEXCOORD_0: new Float32Array(uvs) } };
}

test('default request budget preserves four levels on a 5000 triangle grid', () => {
  const input = grid(51);
  const result = prepareAttributeAwareLods(input, { targetTriangleCounts: [4750, 4000, 2500, 1250] });
  assert.equal(result.sourceTriangleCount, 5000);
  assert.equal(result.levels.length, 5);
  assert.ok(result.levels.at(-1)!.triangleCount < 2500);
});

test('budget exhaustion after a completed level aborts the whole request', () => {
  const input = grid(12);
  const snapshotCharge = 32 * (input.positions.length / 3 + input.indices.length);
  let snapshots = 0, boundScans = 0;
  class FaultBudget extends AttributeAwareWorkBudget {
    override charge(units: number): void {
      if (units === 16 * (input.positions.length / 3 + input.indices.length)) boundScans++;
      if (units === snapshotCharge && ++snapshots === 2) throw new AttributeAwareWorkBudgetExceededError();
      super.charge(units);
    }
  }
  assert.throws(() => prepareAttributeAwareLods(input, {
    targetTriangleCounts: [180, 100], workBudget: new FaultBudget(),
  }), AttributeAwareWorkBudgetExceededError);
  assert.equal(boundScans, 1, 'first reduced level completed before the next level exhausted the budget');
});

test('high-valence fan deterministically exhausts bounded work', () => {
  const n = 300, positions = [0, 0, 0], indices: number[] = [];
  for (let i = 0; i < n; i++) { const a = 2 * Math.PI * i / n; positions.push(Math.cos(a), Math.sin(a), 0); }
  for (let i = 0; i < n; i++) indices.push(0, i + 1, (i + 1) % n + 1);
  const input = { positions: new Float32Array(positions), indices: new Uint32Array(indices), attributes: {} };
  for (let i = 0; i < 2; i++) assert.throws(() => prepareAttributeAwareLods(input, {
    targetTriangleCounts: [120], workBudget: new AttributeAwareWorkBudget(600_000),
  }), AttributeAwareWorkBudgetExceededError);
});
