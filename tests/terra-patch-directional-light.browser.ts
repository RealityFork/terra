import {
  evaluateTerraDirectionalPatchLightCpu,
  type TerraDirectionalPatchLight,
} from '../src/terra/gi/patch/patch-directional-light.ts';
import { createTerraDirectionalPatchLightGpuPass } from '../src/terra/gi/patch/patch-directional-light.ts';
import type { TerraDiffusePatch, TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const TOLERANCE = 3e-5;

const surfaces: TerraDiffusePatch[] = [
  { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0.5, 1, 0.25], radiance: [0, 0, 0] },
  { center: [2, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0.25, 0.5, 0.75], radiance: [0, 0, 0] },
  { center: [4, 0, 0], area: 1, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
];
const blocker: TerraGiTriangle = { a: [1, -1, 1], b: [3, -1, 1], c: [2, 1, 1] };
const daylight: TerraDirectionalPatchLight = {
  directionToLight: [0, 0, 1],
  irradiance: [Math.PI, Math.PI / 2, Math.PI * 4],
};
const cases: readonly {
  readonly name: string;
  readonly triangles: readonly TerraGiTriangle[];
  readonly light: TerraDirectionalPatchLight;
  readonly patches?: readonly TerraDiffusePatch[];
}[] = [
  { name: 'visible Lambert direct term', triangles: [], light: daylight },
  { name: 'triangle blocks one patch ray', triangles: [blocker], light: daylight },
  { name: 'back-facing patch response', triangles: [], light: { ...daylight, directionToLight: [0, 0, -1] } },
  {
    name: 'angled normal cosine response',
    patches: [{ center: [0, 0, 0], area: 1, normal: [1, 1, 0], albedo: [0.5, 1, 0.25], radiance: [0, 0, 0] }],
    triangles: [],
    light: { directionToLight: [1, 0, 0], irradiance: [Math.PI, Math.PI, Math.PI] },
  },
  {
    name: 'maximum coordinate-span blocker stays within bounded ray',
    patches: [{ center: [-10_000, -10_000, -10_000], area: 1, normal: [1, 1, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] }],
    triangles: [{ a: [10_000, 9_998, 9_999], b: [9_998, 10_000, 9_999], c: [9_999, 9_999, 10_000] }],
    light: { directionToLight: [1, 1, 1], irradiance: [Math.PI, Math.PI, Math.PI] },
  },
  {
    name: 'blocker inside origin epsilon is ignored by contract',
    patches: [surfaces[0]!],
    triangles: [{ a: [-1, -1, 0.00015], b: [1, -1, 0.00015], c: [0, 1, 0.00015] }],
    light: daylight,
  },
];

function bufferBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

async function readGpuOutput(device: GPUDevice, source: GPUBuffer, patchCount: number): Promise<Float32Array> {
  const readback = device.createBuffer({
    label: 'directional light fixture only readback',
    size: patchCount * 16,
    usage: COPY_DST | MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'directional direct light fixture readback' });
    encoder.copyBufferToBuffer(source, 0, readback, 0, patchCount * 16);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0));
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

export async function runTerraDirectionalPatchLightBrowserFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable: this GPU fixture requires navigator.gpu');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let pass: Awaited<ReturnType<typeof createTerraDirectionalPatchLightGpuPass>> | undefined;
  try {
    pass = await createTerraDirectionalPatchLightGpuPass(device, surfaces.length, 1);
    const lines: string[] = [];
    for (const sample of cases) {
      const samplePatches = sample.patches ?? surfaces;
      const output = pass.evaluate(samplePatches, sample.triangles, sample.light);
      const gpu = await readGpuOutput(device, output, samplePatches.length);
      const cpu = evaluateTerraDirectionalPatchLightCpu(samplePatches, sample.triangles, sample.light);
      let maximumError = 0;
      for (let patch = 0; patch < samplePatches.length; patch += 1) {
        for (let channel = 0; channel < 3; channel += 1) {
          const actual = gpu[patch * 4 + channel]!;
          const expected = cpu[patch * 3 + channel]!;
          const error = Math.abs(actual - expected);
          maximumError = Math.max(maximumError, error);
          if (!Number.isFinite(actual) || error > TOLERANCE * Math.max(1, Math.abs(expected))) {
            throw new Error(sample.name + ' mismatch at patch ' + patch + ', channel ' + channel +
              ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' +
              TOLERANCE * Math.max(1, Math.abs(expected)));
          }
        }
      }
      lines.push('PASS ' + sample.name + ' · max CPU/GPU delta ' + maximumError.toExponential(2));
    }
    return lines.join('\n') + '\nSetup-only readbacks; helper computes direct directional Lambert radiance with triangle visibility, not GI.';
  } finally {
    pass?.dispose();
    try { device.destroy(); } catch { /* loss cleanup */ }
  }
}
