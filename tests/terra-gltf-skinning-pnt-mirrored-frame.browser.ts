import {
  TERRA_MIRRORED_PNT_FRAME_WGSL,
  TerraMirroredPntFrameError,
  transformTerraMirroredPntFrameCpu,
  type TerraMirroredPntFrameInput,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-mirrored-frame.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing status element');
const check: (condition: unknown, message: string) => asserts condition = (condition, message) => {
  if (!condition) throw new Error(message);
};
const close = (actual: number, expected: number, label: string): void => {
  check(Number.isFinite(actual) && Math.abs(actual - expected) <= 2e-5,
    label + ': expected ' + expected + ', got ' + actual);
};
const scaleMatrix = (x: number, y: number, z: number): Float32Array =>
  new Float32Array([
    x, 0, 0, 0,
    0, y, 0, 0,
    0, 0, z, 0,
    0, 0, 0, 1,
  ]);
const identity = scaleMatrix(1, 1, 1);
const mirror = scaleMatrix(-1, 1, 1);

interface Case {
  readonly label: string;
  readonly input: TerraMirroredPntFrameInput;
  readonly reject: boolean;
}
function makeCase(
  label: string,
  first: Float32Array,
  second: Float32Array,
  weights: readonly [number, number],
  reject = false,
): Case {
  return {
    label,
    input: {
      jointMatrices: new Float32Array([...first, ...second]),
      weights: new Float32Array(weights),
      normal: new Float32Array([0, 1, 0]),
      tangent: new Float32Array([1, 0, 0, 1]),
    },
    reject,
  };
}

const cases: Case[] = [
  makeCase('positive nonuniform', scaleMatrix(2, 3, 4), scaleMatrix(2, 3, 4), [1, 0]),
  makeCase('uniform mirror', scaleMatrix(-2, 3, 4), scaleMatrix(-2, 3, 4), [1, 0]),
  makeCase('mixed joints positive blend', identity, mirror, [0.75, 0.25]),
  makeCase('mixed joints mirrored blend', identity, mirror, [0.25, 0.75]),
  makeCase('mixed joints singular blend', identity, mirror, [0.5, 0.5], true),
];

function packInput(input: TerraMirroredPntFrameInput): Float32Array<ArrayBuffer> {
  const packed = new Float32Array(new ArrayBuffer(44 * 4));
  packed.set(input.jointMatrices, 0);
  packed.set(input.weights, 32);
  packed.set(input.normal, 36);
  packed.set(input.tangent, 40);
  return packed;
}

function assertCpuRejects(input: TerraMirroredPntFrameInput, label: string): void {
  let rejected = false;
  try {
    transformTerraMirroredPntFrameCpu(input);
  } catch (error) {
    if (!(error instanceof TerraMirroredPntFrameError)) throw error;
    rejected = true;
  }
  check(rejected, label + ': CPU oracle should reject');
}

async function run(): Promise<void> {
  status!.textContent = 'Running mirrored PNT frame GPU checks…';
  check('gpu' in navigator, 'WebGPU is unavailable; fixture cannot run');
  const adapter = await navigator.gpu.requestAdapter();
  check(adapter, 'No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  try {
    const shader = device.createShaderModule({ label: 'mirrored PNT frame validation shader', code: TERRA_MIRRORED_PNT_FRAME_WGSL });
    const compilation = await shader.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    check(errors.length === 0, 'WGSL compilation failed: ' + errors.map((message) => message.message).join('; '));
    const pipeline = device.createComputePipeline({
      label: 'mirrored PNT frame compute',
      layout: 'auto',
      compute: { module: shader, entryPoint: 'main' },
    });
    const encoder = device.createCommandEncoder({ label: 'mirrored PNT frame cases' });
    const readbacks: GPUBuffer[] = [];

    for (const testCase of cases) {
      let expected: ReturnType<typeof transformTerraMirroredPntFrameCpu> | undefined;
      if (testCase.reject) assertCpuRejects(testCase.input, testCase.label);
      else expected = transformTerraMirroredPntFrameCpu(testCase.input);

      const inputBuffer = device.createBuffer({
        label: testCase.label + ' input',
        size: 176,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const outputBuffer = device.createBuffer({
        label: testCase.label + ' output',
        size: 48,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const readback = device.createBuffer({
        label: testCase.label + ' setup readback',
        size: 48,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      buffers.push(inputBuffer, outputBuffer, readback);
      readbacks.push(readback);
      device.queue.writeBuffer(inputBuffer, 0, packInput(testCase.input));
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuffer } },
          { binding: 1, resource: { buffer: outputBuffer } },
        ],
      });
      const pass = encoder.beginComputePass({ label: testCase.label });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, 48);
      if (testCase.reject) continue;
      const expectedFrame = expected!;
      // Store the CPU expected values alongside readback records for validation after one submit.
      expectedByBuffer.set(readback, {
        label: testCase.label,
        normal: expectedFrame.normal,
        tangent: expectedFrame.tangent,
        parity: expectedFrame.parity,
      });
    }

    device.queue.submit([encoder.finish()]);
    await Promise.all(readbacks.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    for (const readback of readbacks) {
      const bytes = readback.getMappedRange().slice(0);
      const meta = new Uint32Array(bytes, 32, 4);
      const expected = expectedByBuffer.get(readback);
      if (!expected) {
        check(meta[3] === 1, 'singular mixed-parity blend must fail closed on GPU');
      } else {
        const values = new Float32Array(bytes);
        close(values[0]!, expected.normal[0]!, expected.label + ' normal.x');
        close(values[1]!, expected.normal[1]!, expected.label + ' normal.y');
        close(values[2]!, expected.normal[2]!, expected.label + ' normal.z');
        close(values[4]!, expected.tangent[0]!, expected.label + ' tangent.x');
        close(values[5]!, expected.tangent[1]!, expected.label + ' tangent.y');
        close(values[6]!, expected.tangent[2]!, expected.label + ' tangent.z');
        close(values[7]!, expected.tangent[3]!, expected.label + ' handedness');
        check(meta[0] === (expected.parity < 0 ? 1 : 0), expected.label + ': parity metadata mismatch');
        check(meta[3] === 0, expected.label + ': GPU rejected a valid frame');
      }
      readback.unmap();
    }

    status!.textContent = 'PASS: mirrored frame handedness, two mixed-parity blends, and singular fail-closed match CPU.';
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* Best-effort fixture cleanup. */ }
    }
    device.destroy();
  }
}

const expectedByBuffer = new Map<GPUBuffer, {
  label: string;
  normal: Float32Array;
  tangent: Float32Array;
  parity: -1 | 1;
}>();

void run().catch((error: unknown) => {
  if (status) status.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
