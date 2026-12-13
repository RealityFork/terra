import { prepareGltfAnimation } from '../src/terra/gltf/animation/gltf-animation.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

type RotationFixture = {
  readonly gltf: unknown;
  readonly buffers: readonly Uint8Array[];
  readonly outputComponentType: 5120 | 5122;
  readonly outputValues: readonly number[];
  readonly interpolation: 'LINEAR' | 'CUBICSPLINE';
};

const POINTS_PER_CASE = 3;
const CASE_COUNT = 2;
const TOTAL_POINTS = POINTS_PER_CASE * CASE_COUNT;
const POINTS = new Float32Array([
  1, 0, 0, 1,
  0, 1, 0, 1,
  0.25, -0.5, 1, 1,
  1, 0, 0, 1,
  0, 1, 0, 1,
  0.25, -0.5, 1, 1,
]);

function makeFixture(
  outputComponentType: 5120 | 5122,
  outputValues: readonly number[],
  interpolation: 'LINEAR' | 'CUBICSPLINE',
): RotationFixture {
  const input = new Uint8Array(8);
  const inputView = new DataView(input.buffer);
  inputView.setFloat32(0, 0, true);
  inputView.setFloat32(4, 2, true);

  const componentBytes = outputComponentType === 5120 ? 1 : 2;
  const output = new Uint8Array(outputValues.length * componentBytes);
  const outputView = new DataView(output.buffer);
  outputValues.forEach((value, index) => {
    if (outputComponentType === 5120) outputView.setInt8(index, value);
    else outputView.setInt16(index * 2, value, true);
  });

  const binary = new Uint8Array(input.length + output.length);
  binary.set(input, 0);
  binary.set(output, input.length);
  return {
    gltf: {
      asset: { version: '2.0' },
      buffers: [{ byteLength: binary.length }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: input.length },
        { buffer: 0, byteOffset: input.length, byteLength: output.length },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [2] },
        {
          bufferView: 1,
          componentType: outputComponentType,
          normalized: true,
          count: outputValues.length / 4,
          type: 'VEC4',
        },
      ],
      nodes: [{ translation: [0.25, -0.5, 0.75], children: [1] }, {}],
      scenes: [{ nodes: [0] }],
      scene: 0,
      animations: [{
        samplers: [{ input: 0, output: 1, interpolation }],
        channels: [{ sampler: 0, target: { node: 1, path: 'rotation' } }],
      }],
    },
    buffers: [binary],
    outputComponentType,
    outputValues,
    interpolation,
  };
}

function identityToAntipodalRotation(): RotationFixture {
  return makeFixture(5120, [
    0, 0, 0, 127,
    0, 0, 0, -127,
  ], 'LINEAR');
}

function cubicRotationWithTangents(): RotationFixture {
  return makeFixture(5122, [
    0, 0, 0, 0,
    0, 0, 0, 32767,
    0, 0, 16384, 0,
    0, 0, -16384, 0,
    0, 0, 23170, 23170,
    0, 0, 0, 0,
  ], 'CUBICSPLINE');
}

function translation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function makeWorldMatrix(fixture: RotationFixture, label: string): Float32Array {
  const root = new Node(label + ' root', translation(0.25, -0.5, 0.75));
  const animated = new Node(label + ' animated');
  root.add(animated);
  const clip = prepareGltfAnimation(
    fixture.gltf,
    fixture.buffers,
    new Map([[0, root], [1, animated]]),
  );
  clip.update(1);
  return animated.worldMatrix;
}

function transformPoint(matrix: ArrayLike<number>, point: ArrayLike<number>): [number, number, number, number] {
  const x = point[0]!, y = point[1]!, z = point[2]!, w = point[3]!;
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]! * w,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]! * w,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]! * w,
    matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]! * w,
  ];
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string): number {
  if (actual.length !== expected.length) throw new Error(label + ': readback length mismatch');
  let maxError = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const error = Math.abs(actual[i]! - expected[i]!);
    if (!Number.isFinite(actual[i]) || error > 3e-5) {
      throw new Error(label + ' mismatch at component ' + i + ': GPU=' + actual[i] + ', CPU=' + expected[i]);
    }
    maxError = Math.max(maxError, error);
  }
  return maxError;
}

function bufferWithData(device: GPUDevice, label: string, values: Float32Array): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: values.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  });
  new Float32Array(buffer.getMappedRange()).set(values);
  buffer.unmap();
  return buffer;
}

const TRANSFORM_WGSL = [
  'struct MatrixBuffer { values: array<mat4x4<f32>> };',
  'struct PointBuffer { values: array<vec4<f32>> };',
  '@group(0) @binding(0) var<storage, read> matrices: MatrixBuffer;',
  '@group(0) @binding(1) var<storage, read> points: PointBuffer;',
  '@group(0) @binding(2) var<storage, read_write> output: PointBuffer;',
  '@compute @workgroup_size(64)',
  'fn transformPoints(@builtin(global_invocation_id) invocation: vec3<u32>) {',
  '  let index = invocation.x;',
  '  if (index >= 6u) { return; }',
  '  let caseIndex = index / 3u;',
  '  output.values[index] = matrices.values[caseIndex] * points.values[index];',
  '}',
].join('\n');

export async function runQuantizedRotationGpuBrowserTest(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();

  const fixtures = [identityToAntipodalRotation(), cubicRotationWithTangents()];
  const matrices = new Float32Array(CASE_COUNT * 16);
  for (let caseIndex = 0; caseIndex < fixtures.length; caseIndex += 1) {
    matrices.set(makeWorldMatrix(fixtures[caseIndex]!, 'case ' + caseIndex), caseIndex * 16);
  }

  const expected = new Float32Array(TOTAL_POINTS * 4);
  for (let pointIndex = 0; pointIndex < TOTAL_POINTS; pointIndex += 1) {
    const caseIndex = Math.floor(pointIndex / POINTS_PER_CASE);
    const pointOffset = pointIndex * 4;
    expected.set(
      transformPoint(
        matrices.subarray(caseIndex * 16, (caseIndex + 1) * 16),
        POINTS.subarray(pointOffset, pointOffset + 4),
      ),
      pointOffset,
    );
  }

  const buffers: GPUBuffer[] = [];
  let scopeOpen = false;
  try {
    device.pushErrorScope('validation');
    scopeOpen = true;
    const module = device.createShaderModule({ label: 'quantized rotation transform shader', code: TRANSFORM_WGSL });
    const compilation = await module.getCompilationInfo();
    const compilationErrors = compilation.messages.filter((message) => message.type === 'error');
    if (compilationErrors.length > 0) {
      throw new Error('WGSL compilation failed: ' + compilationErrors.map((message) => message.message).join('; '));
    }

    const pipeline = device.createComputePipeline({
      label: 'quantized rotation transform pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'transformPoints' },
    });
    const matrixBuffer = bufferWithData(device, 'quantized rotation world matrices', matrices);
    buffers.push(matrixBuffer);
    const pointBuffer = bufferWithData(device, 'quantized rotation test points', POINTS);
    buffers.push(pointBuffer);
    const outputBuffer = device.createBuffer({
      label: 'quantized rotation transformed points',
      size: expected.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    buffers.push(outputBuffer);
    const readback = device.createBuffer({
      label: 'quantized rotation readback',
      size: expected.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(readback);

    const bindGroup = device.createBindGroup({
      label: 'quantized rotation transform bindings',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: matrixBuffer } },
        { binding: 1, resource: { buffer: pointBuffer } },
        { binding: 2, resource: { buffer: outputBuffer } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: 'quantized rotation transform frame' });
    const pass = encoder.beginComputePass({ label: 'transform CPU-sampled world matrices' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, expected.byteLength);
    device.queue.submit([encoder.finish()]);
    const validationError = await device.popErrorScope();
    scopeOpen = false;
    if (validationError) throw new Error('WebGPU validation failed: ' + validationError.message);

    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const maxError = compare(actual, expected, 'WGSL transformed world positions');
    return 'PASS: normalized signed integer LINEAR antipodal and SHORT CUBICSPLINE rotations passed through prepareGltfAnimation and Node world transforms; GPU readback matched CPU for ' +
      TOTAL_POINTS + ' points (max error ' + maxError.toExponential(2) + ').';
  } finally {
    if (scopeOpen) await device.popErrorScope();
    for (const buffer of buffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    device.destroy();
  }
}
