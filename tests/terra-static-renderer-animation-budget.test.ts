import test from 'node:test';
import assert from 'node:assert/strict';
import { estimateTerraTrsAnimationBytes } from '../src/terra/renderer/static/static-renderer-animation-budget.ts';

test('animation estimates count duplicated channel decoding and node snapshots', () => {
  const document = { nodes: [{}, {}], accessors: [{ count: 2, type: 'SCALAR' }, { count: 2, type: 'VEC3' }],
    animations: [{ samplers: [{ input: 0, output: 1 }], channels: [{ sampler: 0 }, { sampler: 0 }] }] };
  assert.equal(estimateTerraTrsAnimationBytes(document), 2 * 256 + 2 * (2 * 32 + 2 * 3 * 32));
});
test('animation preflight rejects excessive clips, node count and payload', () => {
  assert.throws(() => estimateTerraTrsAnimationBytes({ animations: Array.from({ length: 65 }, () => ({})) }), /64 clips/);
  assert.throws(() => estimateTerraTrsAnimationBytes({ nodes: Array(100001), animations: [{}] }), /100000 nodes/);
  assert.throws(() => estimateTerraTrsAnimationBytes({ nodes: [], accessors: [{ count: 3_000_000, type: 'SCALAR' }],
    animations: [{ channels: [{ sampler: 0 }], samplers: [{ input: 0, output: 0 }] }] }), /64 MiB/);
});
