import assert from 'node:assert/strict';
import test from 'node:test';
import { projectTerraRgbeDiffuseEnvironment } from '../src/terra/index.ts';
import { applyLocalRgbeDiffuse } from '../packages/terra-experimental/consumer-smoke/fixtures/local-rgbe-diffuse.ts';

function fixture(height = 4): Uint8Array {
  const bytes = [...new TextEncoder().encode(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X 8\n`)];
  for (let y = 0; y < height; y++) {
    bytes.push(2, 2, 0, 8);
    for (const value of [64, 96, 128, 128]) bytes.push(136, value);
  }
  return new Uint8Array(bytes);
}

test('public RGBE adapter and local example pass projected Float64 SH to renderer', async () => {
  const bytes = fixture();
  const expected = projectTerraRgbeDiffuseEnvironment(bytes, { yawRadians: 0.3,
    limits: { maxInputBytes: 16 * 1024 * 1024, maxPixels: 1_048_576 } });
  let uploaded: Float64Array | undefined;
  const renderer = { async setDiffuseEnvironmentSH(value: Float64Array) { uploaded = value; } } as any;
  await applyLocalRgbeDiffuse(renderer, new Blob([bytes]), 0.3);
  assert.ok(uploaded instanceof Float64Array);
  assert.deepEqual([...uploaded], [...expected.coefficients]);
  assert.ok([...uploaded].some(value => value > 0));
});

test('invalid HDR and oversized file leave the renderer untouched', async () => {
  let updates = 0, reads = 0;
  const renderer = { async setDiffuseEnvironmentSH() { updates++; } } as any;
  await assert.rejects(applyLocalRgbeDiffuse(renderer, new Blob([fixture(2)])), /2:1/);
  class Oversized extends Blob {
    override get size() { return 16 * 1024 * 1024 + 1; }
    override async arrayBuffer() { reads++; return new ArrayBuffer(0); }
  }
  await assert.rejects(applyLocalRgbeDiffuse(renderer, new Oversized()), /16 MiB/);
  assert.equal(reads, 0);
  assert.equal(updates, 0);
});
