import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareWorldGiBounceSamples } from '../src/terra/renderer/static/static-renderer-world-gi-samples.ts';

test('world GI sample records use normalized cosine hemisphere directions and detached outputs', () => {
  const records = prepareWorldGiBounceSamples([
    {position:[1,2,3],normal:[0,2,0]},
    {position:[0,0,0],normal:[0,0,-3]},
  ], [0.25,0.5,1]);
  assert.equal(records.length, 40);
  for (let i = 0; i < 2; i++) {
    const o = i * 20;
    const n = records.slice(o + 4, o + 7), d = records.slice(o + 12, o + 15);
    assert.ok(Math.abs(Math.hypot(...d) - 1) < 1e-6);
    assert.ok(n[0]! * d[0]! + n[1]! * d[1]! + n[2]! * d[2]! > 0);
    assert.deepEqual([...records.slice(o + 8, o + 11)], [0.25,0.5,1]);
    assert.deepEqual([...records.slice(o + 16, o + 20)], [0,0,0,0]);
  }
});
test('world GI samples reject degenerate and out-of-budget inputs', () => {
  assert.throws(() => prepareWorldGiBounceSamples([], [1,1,1]), /Invalid/);
  assert.throws(() => prepareWorldGiBounceSamples([{position:[0,0,0],normal:[0,0,0]}], [1,1,1]), /degenerate/);
  assert.throws(() => prepareWorldGiBounceSamples([{position:[10001,0,0],normal:[0,1,0]}], [1,1,1]), /Invalid/);
  assert.throws(() => prepareWorldGiBounceSamples([{position:[0,0,0],normal:[0,1,0]}], [2,1,1]), /Invalid/);
});
