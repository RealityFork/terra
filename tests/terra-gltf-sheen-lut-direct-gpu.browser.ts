import {
  createTerraGltfSheenDirectionalAlbedoLut,
} from '../src/terra/gltf/materials/gltf-sheen-directional-albedo-lut.ts';
import {
  createTerraGltfSheenLutDirectGpuPass,
} from '../src/terra/gltf/materials/gltf-sheen-lut-direct-gpu.ts';
import {
  evaluateTerraGltfSheenDirectWithDirectionalAlbedos,
  type TerraGltfSheenInput,
} from '../src/terra/gltf/materials/gltf-sheen.ts';

const COPY_DST = 0x08;
const MAP_READ = 0x01;
const TOLERANCE = 2e-5;
const SAMPLE_COORDINATES: readonly (readonly [number, number, number])[] = [
  [0, 0.15, 0],
  [2e-6, 0.03, 0.1],
  [0.025, 0.2, 0.25],
  [0.25, 0.55, 0.4],
  [0.5, 0.35, 0.5],
  [0.9, 0.8, 0.67],
  [0.999, 0.95, 0.85],
  [1, 0.4, 1],
];

function fail(message: string): never { throw new Error(message); }

function makeInputs(): TerraGltfSheenInput[] {
  return SAMPLE_COORDINATES.map(([noV, noL, roughness]) => ({
    baseLayerRadiance: [0.24, 0.18, 0.11],
    incidentRadiance: [1.2, 0.8, 0.5],
    sheenColor: [0.72, 0.35, 0.18],
    sheenRoughness: roughness,
    normal: [0, 0, 1],
    viewDirection: [Math.sqrt(1 - noV * noV), 0, noV],
    lightDirection: [Math.sqrt(1 - noL * noL), 0, noL],
  }));
}

function normalize(value: readonly [number, number, number]): readonly [number, number, number] {
  const length = Math.hypot(value[0], value[1], value[2]);
  return [value[0] / length, value[1] / length, value[2] / length];
}

function dot(a: readonly [number, number, number], b: readonly [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function unpackInput(packed: Float32Array, index: number): TerraGltfSheenInput {
  const offset = index * 24;
  return {
    baseLayerRadiance: [packed[offset]!, packed[offset + 1]!, packed[offset + 2]!],
    incidentRadiance: [packed[offset + 4]!, packed[offset + 5]!, packed[offset + 6]!],
    sheenColor: [packed[offset + 8]!, packed[offset + 9]!, packed[offset + 10]!],
    sheenRoughness: packed[offset + 11]!,
    normal: [packed[offset + 12]!, packed[offset + 13]!, packed[offset + 14]!],
    viewDirection: [packed[offset + 16]!, packed[offset + 17]!, packed[offset + 18]!],
    lightDirection: [packed[offset + 20]!, packed[offset + 21]!, packed[offset + 22]!],
  };
}

export async function runTerraGltfSheenLutDirectGpuFixture(): Promise<string> {
  if (!navigator.gpu) fail('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) fail('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let pass: Awaited<ReturnType<typeof createTerraGltfSheenLutDirectGpuPass>> | undefined;
  let readback: GPUBuffer | undefined;
  try {
    const lut = createTerraGltfSheenDirectionalAlbedoLut();
    const inputs = makeInputs();
    pass = await createTerraGltfSheenLutDirectGpuPass(device, lut, { capacity: inputs.length });
    const packed = new Float32Array(new ArrayBuffer(inputs.length * 24 * 4));
    // Serialize exactly as the helper does so CPU oracle consumes the same Float32 inputs.
    inputs.forEach((record, index) => {
      const offset = index * 24;
      packed.set([...record.baseLayerRadiance, 0], offset);
      packed.set([...record.incidentRadiance, 0], offset + 4);
      packed.set([...record.sheenColor, record.sheenRoughness], offset + 8);
      packed.set([...record.normal, 0], offset + 12);
      packed.set([...record.viewDirection, 0], offset + 16);
      packed.set([...record.lightDirection, 0], offset + 20);
    });
    const count = pass.setInputs(inputs);
    if (count !== SAMPLE_COORDINATES.length) fail('unexpected active sample count');

    const outputBytes = count * 32;
    readback = device.createBuffer({
      label: 'single final sheen LUT direct fixture readback',
      size: outputBytes,
      usage: COPY_DST | MAP_READ,
    });
    const encoder = device.createCommandEncoder({ label: 'sheen LUT direct parity fixture' });
    pass.encode(encoder);
    encoder.copyBufferToBuffer(pass.outputBuffer, 0, readback, 0, outputBytes);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu = new Float32Array(readback.getMappedRange().slice(0));

    let maximumError = 0;
    let worst = '';
    for (let index = 0; index < count; index += 1) {
      const input = unpackInput(packed, index);
      const normal = normalize(input.normal);
      const view = normalize(input.viewDirection);
      const light = normalize(input.lightDirection);
      const noV = Math.max(dot(normal, view), 0);
      const noL = Math.max(dot(normal, light), 0);
      const eView = lut.sample(noV, input.sheenRoughness);
      const eLight = lut.sample(noL, input.sheenRoughness);
      const expected = evaluateTerraGltfSheenDirectWithDirectionalAlbedos(input, eView, eLight);
      const expectedValues = [
        expected.radiance[0], expected.radiance[1], expected.radiance[2], eView,
        eLight, noV, noL, 1,
      ];
      for (let component = 0; component < 8; component += 1) {
        const actual = gpu[index * 8 + component]!;
        const reference = expectedValues[component]!;
        if (!Number.isFinite(actual) || !Number.isFinite(reference)) {
          fail('non-finite GPU/CPU output at case ' + index + ', component ' + component);
        }
        const error = Math.abs(actual - reference);
        if (error > maximumError) {
          maximumError = error;
          worst = 'case ' + index + ', component ' + component;
        }
        if (error > TOLERANCE) {
          fail('LUT→sheen mismatch ' + worst + ': GPU=' + actual + ', CPU=' + reference + ', delta=' + error);
        }
      }
    }
    return 'PASS: one-device R32Float LUT/axis upload → WGSL bilinear E(N·V)/E(N·L) → existing glTF sheen direct helper; ' +
      count + ' angle/roughness records; max delta=' + maximumError.toExponential(3) +
      ' (' + worst + '). CPU and GPU share LUT interpolation; no claim is made about source quadrature accuracy or rendered quality.';
  } finally {
    if (readback?.mapState === 'mapped') readback.unmap();
    try { readback?.destroy(); } catch { /* device loss */ }
    try { pass?.dispose(); } catch { /* device loss cleanup */ }
    try { device.destroy(); } catch { /* device loss */ }
  }
}
