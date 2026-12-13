import assert from 'node:assert/strict';
import test from 'node:test';
import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { packTerraStaticDiffuseSh, TERRA_STATIC_DIFFUSE_SH_MAX_ABS_COEFFICIENT } from '../src/terra/renderer/static/static-renderer-diffuse-sh.ts';
import { packTerraSpecularIblViewerDiffuseUniforms } from '../src/terra/lighting/environment/specular-ibl-viewer-runtime.ts';

test('packs a snapshot of nine signed RGB radiance coefficients in the shared uniform ABI', () => {
  const input = Float32Array.from({ length: 27 }, (_, index) => index % 2 ? -index : index);
  input[0] = -TERRA_STATIC_DIFFUSE_SH_MAX_ABS_COEFFICIENT;
  input[26] = TERRA_STATIC_DIFFUSE_SH_MAX_ABS_COEFFICIENT;
  const expected = packTerraSpecularIblViewerDiffuseUniforms(input, true);
  const payload = packTerraStaticDiffuseSh(input);
  assert.equal(payload.byteLength, 160);
  assert.deepEqual(payload, expected);
  assert.equal(payload[36], 1);
  for (let index = 0; index < 9; index++) assert.equal(payload[index * 4 + 3], 0);
  input.fill(0);
  assert.notEqual(payload[0], input[0], 'input changes cannot mutate the packed snapshot');
});

test('null disables IBL and rejects malformed or out-of-range coefficients', () => {
  const off = packTerraStaticDiffuseSh(null);
  assert.equal(off.byteLength, 160);
  assert.ok(off.every(value => value === 0));
  for (const invalid of [new Float32Array(26), new Float32Array(28), []]) {
    assert.throws(() => packTerraStaticDiffuseSh(invalid as Float32Array), /exactly 27/);
  }
  for (const invalid of [NaN, Infinity, -Infinity, 65505, -65505]) {
    const input = new Float32Array(27); input[12] = invalid;
    assert.throws(() => packTerraStaticDiffuseSh(input), /finite and within/);
  }
});

test('accepts projected Float64 radiance SH and validates before conversion to f32', () => {
  const rgb = new Float32Array(4 * 2 * 3).fill(0.25);
  const { coefficients } = projectDiffuseEnvironmentSH(rgb, 4, 2);
  const original = coefficients.slice();
  const packed = packTerraStaticDiffuseSh(coefficients);
  assert.equal(packed[36], 1);
  for (let i = 0; i < 9; i++) for (let c = 0; c < 3; c++)
    assert.equal(packed[i * 4 + c], Math.fround(original[i * 3 + c]!));
  coefficients.fill(0);
  assert.notEqual(packed[0], coefficients[0], 'packed snapshot does not alias the source');
  for (const invalid of [65504 + 0.00001, -65504 - 0.00001, NaN, Infinity, -Infinity]) {
    const values = new Float64Array(27); values[4] = invalid;
    assert.throws(() => packTerraStaticDiffuseSh(values), /finite and within/);
  }
  const bounds = new Float64Array(27); bounds[0] = -65504; bounds[1] = 65504;
  const accepted = packTerraStaticDiffuseSh(bounds);
  assert.equal(accepted[0], -65504); assert.equal(accepted[1], 65504);
  assert.throws(() => packTerraStaticDiffuseSh(new Float64Array(26)), /exactly 27/);
});
