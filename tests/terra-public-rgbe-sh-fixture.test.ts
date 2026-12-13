import test from 'node:test';
import assert from 'node:assert/strict';
import { projectTerraRgbeDiffuseEnvironment } from '../src/terra/index.ts';
import { syntheticRgbe, referenceRgbeSh } from './terra-public-rgbe-sh-fixture.ts';

test('synthetic RGBE file agrees with independently calculated SH reference', () => {
  const result = projectTerraRgbeDiffuseEnvironment(syntheticRgbe());
  const expected = referenceRgbeSh();
  assert.equal(result.sourceWidth, 8); assert.equal(result.sourceHeight, 4);
  assert.ok(result.coefficients instanceof Float64Array);
  assert.equal(expected.length, 27);
  for (let i = 0; i < expected.length; i++) assert.ok(Math.abs(result.coefficients[i]! - expected[i]!) < 1e-5, 'coefficient ' + i);
  assert.ok(expected[0]! > 0.1);
});
