import assert from 'node:assert/strict';
import test from 'node:test';
import { terraPunctualMaterialCompatibilityReason } from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';

test('punctual direct route accepts OPAQUE materials only when sidedness matches', () => {
  assert.equal(terraPunctualMaterialCompatibilityReason([]), undefined);
  assert.equal(terraPunctualMaterialCompatibilityReason([
    { alphaMode: 'OPAQUE', doubleSided: false },
    { alphaMode: 'OPAQUE', doubleSided: false },
  ]), undefined);
  assert.equal(terraPunctualMaterialCompatibilityReason(
    [{ alphaMode: 'OPAQUE', doubleSided: true }],
    'OPAQUE',
    true,
  ), undefined);
});

test('MASK and BLEND materials fail closed instead of losing alpha semantics', () => {
  assert.match(
    terraPunctualMaterialCompatibilityReason([{ alphaMode: 'MASK', doubleSided: false }]) ?? '',
    /MASK.*requires all materials to be OPAQUE/,
  );
  assert.match(
    terraPunctualMaterialCompatibilityReason([{ alphaMode: 'BLEND', doubleSided: false }]) ?? '',
    /BLEND.*requires all materials to be OPAQUE/,
  );
  assert.match(
    terraPunctualMaterialCompatibilityReason(
      [{ alphaMode: 'OPAQUE', doubleSided: false }],
      'BLEND',
      false,
    ) ?? '',
    /only supports an OPAQUE renderer pipeline/,
  );
});

test('mixed or mismatched sidedness fails closed for a single pipeline', () => {
  assert.match(
    terraPunctualMaterialCompatibilityReason([
      { alphaMode: 'OPAQUE', doubleSided: false },
      { alphaMode: 'OPAQUE', doubleSided: true },
    ]) ?? '',
    /material 1 sidedness does not match/,
  );
  assert.match(
    terraPunctualMaterialCompatibilityReason(
      [{ alphaMode: 'OPAQUE', doubleSided: true }],
      'OPAQUE',
      false,
    ) ?? '',
    /sidedness does not match/,
  );
  assert.match(
    terraPunctualMaterialCompatibilityReason(
      [{ alphaMode: 'OPAQUE', doubleSided: true }],
      'OPAQUE',
      true,
      true,
    ) ?? '',
    /implicit default OPAQUE material sidedness/,
  );
});
