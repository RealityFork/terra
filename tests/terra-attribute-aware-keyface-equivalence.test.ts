import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { simplifyAttributeAwareMesh } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

const baseline = [
  { size: 8, fraction: 1, sha256: 'f688d64302531686b6f7c6cb657484f365f1ca7873fd5d9a7272660ded21477f' },
  { size: 8, fraction: 0.8, sha256: 'f5d41f70bf01edbb383e10e13f9c6f8e46261ca0cf812e73a2e25f2d3b1b63ca' },
  { size: 8, fraction: 0.4, sha256: '49bff1ba9c2e5f391f3f901c231241f0f05e44a9c05fdbd690aaf7a21b1bd285' },
  { size: 12, fraction: 1, sha256: 'b9e92ee8dae2706b29296ebb8349cbb8dbeb33dfcc4aaa75024e862e59def703' },
  { size: 12, fraction: 0.8, sha256: '2184cc7cd133529a85bd27f20c9e729a3029cf189b5ca29a0b335a9962509322' },
  { size: 12, fraction: 0.4, sha256: '409373930a4d0740c0b54d3f5df2e5ea5e43eef53e9bdd27c15821359f0e8808' },
  { size: 16, fraction: 1, sha256: 'ed3b8f187ff053f25239721e1398c1c134222eb0b001da0edee2679ef8604f71' },
  { size: 16, fraction: 0.8, sha256: '943dcff85a3b160a45029bc81f9158edfc4dc18fc46d79296a5c516b180d0be5' },
  { size: 16, fraction: 0.4, sha256: '673bae684b57df415c0786a27b8f5d6b2f5ae1b61b91c63884d66fb8790f63bf' },
  { size: 32, fraction: 1, sha256: '8fc7e2b520d361debcde6575833671c04795e11a077ad3dac4717e672590b4c9' },
  { size: 32, fraction: 0.8, sha256: 'cf201ab4a46b010ebc4fa7d72227c93ccea7e1dc19be107f4075d0b0dbb9036a' },
  { size: 32, fraction: 0.4, sha256: '379819852d752f310d2dcfcf6edcdc321fa0b36e58902e581db09cdf2a4b0231' },
] as const;

function fingerprint(input: ReturnType<typeof createAttributeAwareLodFixture>['input'], target: number): string {
  const result = simplifyAttributeAwareMesh(input, { targetTriangleCount: target });
  const canonical = {
    positions: Array.from(result.positions),
    indices: Array.from(result.indices),
    attributes: Object.fromEntries(
      Object.entries(result.attributes)
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([name, values]) => [name, Array.from(values)]),
    ),
    map: Array.from(result.sourceVertexToOutputVertex),
    input: result.inputTriangleCount,
    output: result.outputTriangleCount,
    target: result.targetTriangleCount,
    collapses: result.collapseCount,
    reached: result.targetReached,
    bound: result.objectSpaceErrorBound,
    seams: result.protectedSeamVertexCount,
  };
  return createHash('sha256').update(JSON.stringify(canonical)).digest('hex');
}

test('allocation-light face keys preserve exact simplifier output across mesh sizes and collapse targets', () => {
  for (const entry of baseline) {
    const fixture = createAttributeAwareLodFixture(entry.size);
    const target = Math.floor(fixture.sourceTriangleCount * entry.fraction);
    assert.equal(
      fingerprint(fixture.input, target),
      entry.sha256,
      `mesh size=${entry.size}, target fraction=${entry.fraction}`,
    );
  }
});
