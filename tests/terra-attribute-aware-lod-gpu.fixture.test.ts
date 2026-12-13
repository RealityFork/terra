import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyAttributeAwareMesh } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

test('WebGPU comparison fixture prepares a reduced mesh and preserves every chart seam pair', () => {
  const fixture = createAttributeAwareLodFixture(12);
  const result = simplifyAttributeAwareMesh(fixture.input, { targetTriangleCount: 100 });
  assert.equal(fixture.sourceTriangleCount, result.inputTriangleCount);
  assert.ok(result.outputTriangleCount < result.inputTriangleCount);
  assert.ok(result.outputTriangleCount >= 100);
  assert.ok(Number.isFinite(result.objectSpaceErrorBound) && result.objectSpaceErrorBound >= 0);
  const uv = result.attributes.TEXCOORD_0!;
  for (const [leftSource, rightSource] of fixture.seamVertexPairs) {
    const left = result.sourceVertexToOutputVertex[leftSource]!;
    const right = result.sourceVertexToOutputVertex[rightSource]!;
    assert.notEqual(left, 0xffff_ffff);
    assert.notEqual(right, 0xffff_ffff);
    assert.notEqual(left, right);
    assert.deepEqual(
      Array.from(result.positions.slice(left * 3, left * 3 + 3)),
      Array.from(result.positions.slice(right * 3, right * 3 + 3)),
    );
    assert.ok(Math.abs((uv[right * 2]! - uv[left * 2]!) - 0.45) < 1e-5);
  }
});
