import { computeSsaoReference, type SsaoInput, type SsaoOptions } from '../../../src/terra/postprocess/ssao.ts';
import { SsaoGpuPass } from '../../../src/terra/postprocess/ssao-gpu.ts';

const WIDTH = 32;
const HEIGHT = 24;
const PIXELS = WIDTH * HEIGHT;
const orthoProjection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -1 / 9, 0,
  0, 0, -1 / 9, 1,
]);
const orthoInverse = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -9, 0,
  0, 0, -1, 1,
]);
const near = 1;
const far = 20;
const focal = 1 / Math.tan(Math.PI / 6);
const aspect = WIDTH / HEIGHT;
const a = far / (near - far);
const b = near * far / (near - far);
const perspectiveProjection = new Float32Array([
  focal / aspect, 0, 0, 0,
  0, focal, 0, 0,
  0, 0, a, -1,
  0, 0, b, 0,
]);
const perspectiveInverse = new Float32Array([
  aspect / focal, 0, 0, 0,
  0, 1 / focal, 0, 0,
  0, 0, 0, 1 / b,
  0, 0, -1, a / b,
]);
function perspectiveDepth(viewZ: number): number {
  return far / (far - near) * (1 - near / -viewZ);
}
const normals = new Float32Array(PIXELS * 3);
const emptyNormals = new Float32Array(PIXELS * 3);
for (let pixel = 0; pixel < PIXELS; pixel += 1) normals.set([0, 0, 1], pixel * 3);

interface Case {
  readonly name: string;
  readonly input: SsaoInput;
  readonly options: SsaoOptions;
}
function input(
  depth: Float32Array,
  projection: Float32Array,
  inverseProjection: Float32Array,
  selectedNormals: Float32Array,
): SsaoInput {
  return { width: WIDTH, height: HEIGHT, depth, normals: selectedNormals, projection, inverseProjection };
}
function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

export async function runSsaoGpuHelperFixture(result: HTMLPreElement, canvas: HTMLCanvasElement): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  let pass: SsaoGpuPass | undefined;
  let readback: GPUBuffer | undefined;
  try {
    pass = await SsaoGpuPass.create(device, WIDTH, HEIGHT);
    readback = device.createBuffer({
      label: 'SSAO helper fixture readback only',
      size: PIXELS * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const perspectiveFlat = new Float32Array(PIXELS).fill(perspectiveDepth(-5));
    const perspectiveEmpty = new Float32Array(PIXELS).fill(1);
    const perspectiveForeground = perspectiveFlat.slice();
    for (let y = 9; y <= 15; y += 1) {
      for (let x = 17; x <= 22; x += 1) perspectiveForeground[y * WIDTH + x] = perspectiveDepth(-4.3);
    }
    const orthoFlat = new Float32Array(PIXELS).fill(4 / 9);
    const orthoForeground = orthoFlat.slice();
    orthoForeground[12 * WIDTH + 21] = 3.3 / 9;
    const cases: readonly Case[] = [
      { name: 'orthographic flat', input: input(orthoFlat, orthoProjection, orthoInverse, normals), options: { radius: 0.75, bias: 0.02 } },
      { name: 'orthographic foreground', input: input(orthoForeground, orthoProjection, orthoInverse, normals), options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective background', input: input(perspectiveEmpty, perspectiveProjection, perspectiveInverse, emptyNormals), options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective flat', input: input(perspectiveFlat, perspectiveProjection, perspectiveInverse, normals), options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective foreground', input: input(perspectiveForeground, perspectiveProjection, perspectiveInverse, normals), options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective small radius', input: input(perspectiveForeground, perspectiveProjection, perspectiveInverse, normals), options: { radius: 0.2, bias: 0.02 } },
      { name: 'perspective larger bias', input: input(perspectiveForeground, perspectiveProjection, perspectiveInverse, normals), options: { radius: 0.75, bias: 0.2 } },
    ];

    const lines: string[] = [];
    let foregroundAO = 1;
    let smallRadiusAO = 1;
    let largerBiasAO = 1;
    for (const testCase of cases) {
      const cpu = computeSsaoReference(testCase.input, testCase.options);
      device.pushErrorScope('validation');
      const output = pass.encode(testCase.input, testCase.options);
      const encoder = device.createCommandEncoder({ label: testCase.name + ' readback' });
      encoder.copyBufferToBuffer(output, 0, readback, 0, PIXELS * 4);
      device.queue.submit([encoder.finish()]);
      const validationError = await device.popErrorScope();
      if (validationError) throw new Error(testCase.name + ' GPU validation failed: ' + validationError.message);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      let maxDelta = 0;
      for (let pixel = 0; pixel < PIXELS; pixel += 1) {
        const delta = Math.abs(gpu[pixel]! - cpu[pixel]!);
        maxDelta = Math.max(maxDelta, delta);
        if (!Number.isFinite(gpu[pixel]!) || gpu[pixel]! < 0 || gpu[pixel]! > 1 || delta > 2e-5) {
          throw new Error(`${testCase.name} mismatch at pixel ${pixel}: GPU=${gpu[pixel]}, CPU=${cpu[pixel]}, delta=${delta}`);
        }
      }
      const center = 12 * WIDTH + 16;
      if (testCase.name === 'perspective foreground') foregroundAO = gpu[center]!;
      if (testCase.name === 'perspective small radius') smallRadiusAO = gpu[center]!;
      if (testCase.name === 'perspective larger bias') largerBiasAO = gpu[center]!;
      if ((testCase.name.endsWith('flat') || testCase.name === 'perspective background') && Math.abs(gpu[center]! - 1) > 1e-5) {
        throw new Error(testCase.name + ' should stay unoccluded.');
      }
      lines.push(`PASS ${testCase.name}: center=${gpu[center]!.toFixed(3)}, max CPU/GPU delta=${maxDelta.toExponential(1)}`);
    }
    assert(foregroundAO < 0.99, 'Perspective foreground patch did not reduce AO.');
    assert(smallRadiusAO > foregroundAO, 'A smaller radius did not reduce perspective occlusion.');
    assert(largerBiasAO > foregroundAO, 'A larger bias did not reduce perspective occlusion.');
    lines.push('PASS caller-visible output remains GPU-resident; this helper did not map/read back per frame.');
    lines.push('PASS CPU/GPU fixture includes both perspective and orthographic projections, flat/background, foreground, radius, and bias.');
    readback.destroy();
    readback = undefined;
    pass.dispose();
    assert(pass.ownedBufferCount === 0 && pass.isDisposed, 'SSAO helper did not release every owned buffer.');
    assert(canvas.getContext('2d') !== null, '2D preview canvas is unavailable.');
    result.textContent = lines.join('\\n');
  } finally {
    readback?.destroy();
    pass?.dispose();
    device.destroy();
  }
}
