import assert from 'node:assert/strict';
import test from 'node:test';
import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../src/terra/lighting/environment/radiance-color.ts';
import { decodeTerraRgbe } from '../src/terra/lighting/environment/rgbe.ts';
import {
  estimateTerraEnvironmentGeneration,
  normalizeTerraEnvironmentYawRadians,
} from '../src/terra/lighting/environment/environment-generation-contract.ts';
import { runTerraEnvironmentGenerationRequest } from '../src/terra/lighting/environment/environment-generation-core.ts';
import {
  createTerraEnvironmentGenerationWorker,
  type TerraEnvironmentGenerationWorkerLike,
} from '../src/terra/lighting/environment/environment-generation-worker.ts';

function makeHdr(): Uint8Array {
  const width = 8;
  const height = 4;
  const header = new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ' + height + ' +X ' + width + '\n',
  );
  const bytes: number[] = Array.from(header);
  for (let row = 0; row < height; row += 1) {
    bytes.push(2, 2, 0, width);
    for (let channel = 0; channel < 4; channel += 1) {
      bytes.push(width);
      for (let column = 0; column < width; column += 1) {
        const left = [0, 48, 0, 128];
        const right = [0, 220, 0, 128];
        bytes.push((column < width / 2 ? left : right)[channel]!);
      }
    }
  }
  return new Uint8Array(bytes);
}

const profile = {
  faceSize: 4,
  prefilterSamples: 4,
  mipCount: 3,
  lutWidth: 2,
  lutHeight: 2,
  lutSamples: 4,
};

test('yaw canonicalization is f32-stable at both pi boundaries and for large out-of-UI values', () => {
  const inputs = [
    Math.PI,
    -Math.PI,
    Math.fround(Math.PI),
    -Math.fround(Math.PI),
    2 * Math.PI + 0.25,
    -8 * Math.PI - 0.5,
    10_000_000.3,
    1e12,
    1e100,
    Number.MAX_VALUE,
  ];
  const piBitsView = new DataView(new ArrayBuffer(4));
  piBitsView.setFloat32(0, Math.PI, true);
  const piBits = piBitsView.getUint32(0, true);
  for (const adjacentBits of [piBits - 1, piBits + 1]) {
    const adjacentView = new DataView(new ArrayBuffer(4));
    adjacentView.setUint32(0, adjacentBits, true);
    const adjacent = adjacentView.getFloat32(0, true);
    inputs.push(adjacent, -adjacent);
  }
  for (const input of inputs) {
    const canonical = normalizeTerraEnvironmentYawRadians(input);
    assert.ok(Number.isFinite(canonical), 'canonical yaw remains finite for ' + input);
    assert.equal(Math.fround(canonical), canonical, 'canonical yaw is exactly representable as f32');
    assert.ok(Math.abs(canonical) <= Math.fround(Math.PI), 'canonical yaw stays in the principal interval');
    const phaseError = Math.hypot(
      Math.cos(input) - Math.cos(canonical),
      Math.sin(input) - Math.sin(canonical),
    );
    assert.ok(phaseError <= 2e-7, 'canonical yaw preserves the input phase for ' + input + ': ' + phaseError);
    assert.equal(
      normalizeTerraEnvironmentYawRadians(canonical),
      canonical,
      'normalization is idempotent at ' + input,
    );
  }
  assert.equal(normalizeTerraEnvironmentYawRadians(2 * Math.PI + 0.25), 0.25);
  assert.equal(normalizeTerraEnvironmentYawRadians(-8 * Math.PI - 0.5), -0.5);
  assert.throws(() => normalizeTerraEnvironmentYawRadians(Infinity), /finite/);
});

test('worker core applies the same canonical yaw to SH and result metadata', () => {
  const hdr = makeHdr();
  const decoded = decodeTerraRgbe(hdr, {
    maxInputBytes: 1024,
    maxDimension: 32767,
    maxPixels: 512 * 1024,
    maxOutputBytes: 512 * 1024 * 12,
  });
  for (const [generation, inputYaw] of [[1, Math.PI], [2, 10_000_000.3]] as const) {
    const canonicalYaw = normalizeTerraEnvironmentYawRadians(inputYaw);
    const estimate = estimateTerraEnvironmentGeneration(hdr.byteLength, 8, 4, {
      yawRadians: inputYaw,
      prefilter: {
        faceSize: profile.faceSize,
        sampleCount: profile.prefilterSamples,
        mipCount: profile.mipCount,
      },
      lut: {
        width: profile.lutWidth,
        height: profile.lutHeight,
        sampleCount: profile.lutSamples,
      },
    });
    const owned = hdr.slice();
    const result = runTerraEnvironmentGenerationRequest({
      type: 'generate',
      requestId: generation,
      generation,
      width: 8,
      height: 4,
      yawRadians: inputYaw,
      encodedHdr: owned.buffer,
      profile: estimate.profile,
    });
    assert.equal(result.yawRadians, canonicalYaw);
    const expected = Float32Array.from(convertRadianceStandardRgbToLinearSrgb(
      projectDiffuseEnvironmentSH(decoded.pixels, decoded.width, decoded.height, {
        yawRadians: canonicalYaw,
      }).coefficients,
    ));
    assert.deepEqual(Array.from(result.diffuseCoefficients), Array.from(expected));
  }
});

test('worker client and core preserve canonical metadata through repeated pi-boundary normalization', async () => {
  const postedYaws: number[] = [];
  class ImmediateWorker implements TerraEnvironmentGenerationWorkerLike {
    onmessage: ((event: { readonly data: unknown }) => void) | null = null;
    onerror: ((event: { readonly message?: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    postMessage(message: unknown): void {
      const request = message as Parameters<typeof runTerraEnvironmentGenerationRequest>[0];
      postedYaws.push(request.yawRadians);
      const result = runTerraEnvironmentGenerationRequest(request);
      queueMicrotask(() => this.onmessage?.({ data: result }));
    }
    terminate(): void {}
  }

  const client = createTerraEnvironmentGenerationWorker({
    workerFactory: () => new ImmediateWorker(),
  });
  try {
    for (const [index, yawRadians] of [Math.PI, -Math.PI].entries()) {
      const result = await client.prepare({
        hdr: makeHdr(),
        yawRadians,
        prefilter: { faceSize: 4, sampleCount: 4, mipCount: 3 },
        lut: { width: 2, height: 2, sampleCount: 4 },
      });
      const canonical = normalizeTerraEnvironmentYawRadians(yawRadians);
      assert.equal(postedYaws[index], canonical);
      assert.equal(result.yawRadians, canonical);
      assert.equal(normalizeTerraEnvironmentYawRadians(result.yawRadians), canonical);
    }
  } finally {
    client.dispose();
  }
});
