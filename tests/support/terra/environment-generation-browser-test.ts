import { projectDiffuseEnvironmentSH } from '../../../src/terra/lighting/environment/diffuse-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../../../src/terra/lighting/environment/radiance-color.ts';
import { decodeTerraRgbe } from '../../../src/terra/lighting/environment/rgbe.ts';
import {
  createTerraEnvironmentGenerationWorker,
  normalizeTerraEnvironmentYawRadians,
  type TerraEnvironmentGenerationResult,
} from '../../../src/terra/lighting/environment/environment-generation-worker.ts';

const status = document.querySelector<HTMLPreElement>('#environment-status');
if (!status) throw new Error('Unified environment Worker fixture is missing its status element.');

const lines: string[] = [];
function report(message: string): void {
  lines.push(message);
  status!.textContent = lines.join('\n');
}
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function assertNear(actual: number, expected: number, tolerance: number, message: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(message + ': expected ' + expected + ', got ' + actual);
  }
}
function makeAsymmetricHdr(): Uint8Array {
  const width = 8;
  const height = 4;
  const header = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n');
  const bytes = new Uint8Array(header.byteLength + height * (4 + 4 * (1 + width)));
  bytes.set(header);
  let cursor = header.byteLength;
  for (let row = 0; row < height; row += 1) {
    bytes.set([2, 2, 0, width], cursor);
    cursor += 4;
    for (let channel = 0; channel < 4; channel += 1) {
      bytes[cursor++] = width;
      for (let column = 0; column < width; column += 1) {
        const pixel: readonly [number, number, number, number] =
          column < width / 2 ? [0, 64, 0, 128] : [0, 255, 0, 128];
        bytes[cursor++] = pixel[channel]!;
      }
    }
  }
  return bytes;
}
function compareCubeFaces(a: TerraEnvironmentGenerationResult, b: TerraEnvironmentGenerationResult): void {
  assert(a.specular.prefilter.levels.length === b.specular.prefilter.levels.length, 'mip count mismatch');
  for (let mip = 0; mip < a.specular.prefilter.levels.length; mip += 1) {
    for (let face = 0; face < 6; face += 1) {
      const first = a.specular.prefilter.levels[mip]!.faces[face]!;
      const second = b.specular.prefilter.levels[mip]!.faces[face]!;
      assert(first.length === second.length, 'cube face size mismatch');
      for (let index = 0; index < first.length; index += 1) {
        assertNear(second[index]!, first[index]!, 0, 'yaw-neutral cube sample mismatch');
      }
    }
  }
}

async function run(): Promise<void> {
  const hdr = makeAsymmetricHdr();
  const originalBytes = Array.from(hdr);
  const client = createTerraEnvironmentGenerationWorker();
  try {
    const prefilter = { faceSize: 4, sampleCount: 4, mipCount: 3 };
    const lut = { width: 2, height: 2, sampleCount: 4 };
    const zeroYaw = await client.prepare({ hdr, yawRadians: 0, prefilter, lut });
    assert(hdr.byteLength === originalBytes.length, 'original HDR was detached');
    assert(originalBytes.every((value, index) => hdr[index] === value), 'original HDR bytes changed');
    assert(zeroYaw.sourceColorSpace === 'Radiance-standard-RGB', 'unexpected source primaries');
    assert(zeroYaw.specularColorSpace === 'Radiance-standard-RGB', 'cube must remain Radiance RGB');
    assert(zeroYaw.diffuseColorSpace === 'linear-sRGB', 'diffuse SH must be linear sRGB');
    assert(zeroYaw.diffuseCoefficients.length === 27, 'expected nine RGB SH coefficients');

    const decoded = decodeTerraRgbe(hdr, {
      maxInputBytes: 1024,
      maxDimension: 32767,
      maxPixels: 512 * 1024,
      maxOutputBytes: 512 * 1024 * 12,
    });
    const expectedSh = convertRadianceStandardRgbToLinearSrgb(
      projectDiffuseEnvironmentSH(decoded.pixels, decoded.width, decoded.height, { yawRadians: 0 }).coefficients,
    );
    for (let index = 0; index < 27; index += 1) {
      assertNear(zeroYaw.diffuseCoefficients[index]!, expectedSh[index]!, 1e-6, 'worker SH mismatch');
    }
    assert(zeroYaw.diffuseCoefficients[0]! < 0, 'out-of-gamut signed SH response should remain negative');
    report('PASS real module Worker: one RGBE input returns matched SH + raw-Radiance cube.');

    const quarterTurn = await client.prepare({ hdr, yawRadians: Math.PI / 2, prefilter, lut });
    assert(quarterTurn.yawRadians === normalizeTerraEnvironmentYawRadians(Math.PI / 2), 'generation yaw metadata mismatch');
    compareCubeFaces(zeroYaw, quarterTurn);
    assert(
      zeroYaw.diffuseCoefficients.some((value, index) => Math.abs(value - quarterTurn.diffuseCoefficients[index]!) > 1e-5),
      'asymmetric environment SH did not change with yaw',
    );
    report('PASS yaw coherence: SH follows +yaw; cube stays neutral for inverse-yaw sampling.');

    let staleCommitCount = 0;
    let discardCount = 0;
    const staleAccepted = client.commitIfCurrent(
      zeroYaw.generation,
      zeroYaw,
      () => { staleCommitCount += 1; },
      () => { discardCount += 1; },
    );
    assert(!staleAccepted && staleCommitCount === 0 && discardCount === 1, 'stale generation was committed');
    const currentAccepted = client.commitIfCurrent(
      quarterTurn.generation,
      quarterTurn,
      () => { staleCommitCount += 1; },
      () => { discardCount += 1; },
    );
    assert(currentAccepted && Number(staleCommitCount) === 1, 'current generation did not commit');
    report('PASS stale-generation gate rejects old SH/cube and accepts matching yaw generation.');
    report(
      'Work=' + quarterTurn.operationWorkUnits +
      ' units; bounded typed-array peak=' + quarterTurn.peakTypedArrayBytes + ' bytes.',
    );
    report('PASS. CPU Worker only; no GPU or viewer integration is exercised.');
  } finally {
    client.dispose();
  }
}

void run().catch((error: unknown) => {
  report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error)));
});
