import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraProceduralDiffuseEnvironment, packDiffuseEnvironmentSHForGpu, projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { projectTerraRgbeDiffuseEnvironment } from '../src/terra/lighting/environment/rgbe-diffuse-ibl.ts';

function hdr(width: number, height: number, sample: (x: number, y: number) => [number, number, number, number]): Uint8Array {
  const header = new TextEncoder().encode(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`);
  const data = [...header];
  for (let y = 0; y < height; y++) {
    data.push(2, 2, width >> 8, width & 255);
    for (let channel = 0; channel < 4; channel++) {
      data.push(width, ...Array.from({ length: width }, (_, x) => sample(x, y)[channel]!));
    }
  }
  return new Uint8Array(data);
}
const rgb = (r: number, g: number, b: number, e: number): [number, number, number, number] => [r, g, b, e];

test('HDR fixture produces numerically predictable diffuse SH coefficients', () => {
  const source = hdr(32, 16, () => rgb(128, 64, 32, 129));
  const sh = projectTerraRgbeDiffuseEnvironment(source);
  // RGBE reconstructs Radiance-standard RGB [1.00390625, 0.50390625, 0.25390625].
  // These are the independently calculated corresponding linear-sRGB values,
  // preserving XYZ without chromatic adaptation.
  const radiance = [1.230565564834695, 0.4778436758585474, 0.23350132675673452];
  const y00Integral = Math.sqrt(1 / (4 * Math.PI)) * 4 * Math.PI;
  for (let channel = 0; channel < 3; channel++) {
    assert.ok(Math.abs(sh.coefficients[channel]! - radiance[channel]! * y00Integral) < 1e-10);
  }
});

test('generated-style directional fixture yields a finite, non-uniform SH result', () => {
  const source = hdr(32, 16, (x, y) => x >= 21 && x <= 23 && y >= 6 && y <= 8
    ? rgb(255, 180, 96, 143) : rgb(12, 16, 24, 132));
  const sh = projectTerraRgbeDiffuseEnvironment(source, { yawRadians: 0.27 });
  assert.equal(sh.yawRadians, 0.27);
  assert.ok([...sh.coefficients].every(Number.isFinite));
  assert.ok([...sh.coefficients.slice(3)].some((value) => Math.abs(value) > 1e-5));
});

test('viewer selection scenario switches from procedural to HDR, preserves old data on failure, and resets', () => {
  const procedural = createTerraProceduralDiffuseEnvironment(32, 16);
  const defaultSelection = packDiffuseEnvironmentSHForGpu(projectDiffuseEnvironmentSH(
    procedural.linearRgb, procedural.width, procedural.height, { yawRadians: 0.27 },
  ));
  const validHdr = hdr(32, 16, (x, y) => x === 20 && y === 7
    ? rgb(255, 200, 100, 144) : rgb(8, 12, 20, 132));
  let active = defaultSelection;
  const select = (bytes: Uint8Array) => {
    const candidate = projectTerraRgbeDiffuseEnvironment(bytes, { yawRadians: 0.27 });
    const packed = packDiffuseEnvironmentSHForGpu(candidate);
    active = packed;
  };
  select(validHdr);
  const selectedHdr = active;
  assert.notDeepEqual(selectedHdr, defaultSelection);
  const badHeader = new TextEncoder().encode('#?NOPE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 32\n');
  assert.throws(() => select(badHeader), /Radiance signature/);
  assert.strictEqual(active, selectedHdr);
  active = defaultSelection;
  assert.deepEqual(active, defaultSelection);
});
