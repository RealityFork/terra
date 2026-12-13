import { createGltfGpuMorphDeformer, GltfGpuMorphStatus } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import { prepareGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';
import { prepareGltfMorphWeightsChannel } from '../src/terra/gltf/animation/gltf-morph-weights-animation.ts';
import { morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';

type IntegerComponentType = 5120 | 5121 | 5122 | 5123;

interface Case {
  readonly name: string;
  readonly componentType: IntegerComponentType;
  readonly interpolation: 'STEP' | 'LINEAR' | 'CUBICSPLINE';
  readonly values: readonly number[];
}

interface Fixture {
  readonly document: Record<string, unknown>;
  readonly binary: Uint8Array;
  readonly baseAccessors: {
    readonly position: number;
    readonly normal: number;
    readonly targets: readonly { readonly position: number; readonly normal: number }[];
  };
}

function align4(value: number): number {
  return (value + 3) & ~3;
}

function buildFixture(): { fixture: Fixture; cases: readonly Case[] } {
  const cases: readonly Case[] = [
    {
      name: 'BYTE STEP signed minimum',
      componentType: 5120,
      interpolation: 'STEP',
      values: [-128, 127, 127, -128],
    },
    {
      name: 'UNSIGNED_BYTE LINEAR full range',
      componentType: 5121,
      interpolation: 'LINEAR',
      values: [0, 255, 255, 0],
    },
    {
      name: 'SHORT LINEAR signed minimum',
      componentType: 5122,
      interpolation: 'LINEAR',
      values: [-32768, 32767, 32767, -32768],
    },
    {
      name: 'UNSIGNED_SHORT CUBICSPLINE nonzero tangents',
      componentType: 5123,
      interpolation: 'CUBICSPLINE',
      values: [0, 0, 0, 65535, 16384, 32768, 0, 0, 65535, 0, 0, 0],
    },
  ];

  const chunks: Uint8Array[] = [];
  const bufferViews: Array<Record<string, unknown>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let byteLength = 0;

  const addView = (bytes: Uint8Array): number => {
    const byteOffset = align4(byteLength);
    if (byteOffset > byteLength) chunks.push(new Uint8Array(byteOffset - byteLength));
    chunks.push(bytes);
    byteLength = byteOffset + bytes.byteLength;
    const index = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
    return index;
  };

  const addFloatVec3 = (values: readonly number[], bounds = false): number => {
    const data = new Float32Array(values);
    const view = addView(new Uint8Array(data.buffer.slice(0)));
    const accessor: Record<string, unknown> = {
      bufferView: view,
      componentType: 5126,
      count: data.length / 3,
      type: 'VEC3',
    };
    if (bounds) {
      accessor.min = [0, 1, 2].map((axis) =>
        Math.min(...Array.from({ length: data.length / 3 }, (_, vertex) => data[vertex * 3 + axis]!)));
      accessor.max = [0, 1, 2].map((axis) =>
        Math.max(...Array.from({ length: data.length / 3 }, (_, vertex) => data[vertex * 3 + axis]!)));
    }
    const index = accessors.length;
    accessors.push(accessor);
    return index;
  };

  const addFloatTimes = (values: readonly number[]): number => {
    const data = new Float32Array(values);
    const view = addView(new Uint8Array(data.buffer.slice(0)));
    const index = accessors.length;
    accessors.push({
      bufferView: view,
      componentType: 5126,
      count: data.length,
      type: 'SCALAR',
      min: [Math.min(...values)],
      max: [Math.max(...values)],
    });
    return index;
  };

  const addNormalizedOutput = (testCase: Case, keyCount: number): number => {
    const bytesPerComponent = testCase.componentType === 5122 || testCase.componentType === 5123 ? 2 : 1;
    const bytes = new Uint8Array(testCase.values.length * bytesPerComponent);
    const view = new DataView(bytes.buffer);
    testCase.values.forEach((value, index) => {
      const offset = index * bytesPerComponent;
      switch (testCase.componentType) {
        case 5120: view.setInt8(offset, value); break;
        case 5121: view.setUint8(offset, value); break;
        case 5122: view.setInt16(offset, value, true); break;
        case 5123: view.setUint16(offset, value, true); break;
      }
    });
    const bufferView = addView(bytes);
    const index = accessors.length;
    accessors.push({
      bufferView,
      componentType: testCase.componentType,
      normalized: true,
      count: testCase.values.length,
      type: 'SCALAR',
    });
    const expectedCount = keyCount * 2 * (testCase.interpolation === 'CUBICSPLINE' ? 3 : 1);
    if (testCase.values.length !== expectedCount) {
      throw new Error(`${testCase.name}: expected ${expectedCount} output scalars, got ${testCase.values.length}`);
    }
    return index;
  };

  const position = addFloatVec3([0, 0, 0, 1, 0, 0, 0, 1, 0], true);
  const normal = addFloatVec3([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const targets = [
    {
      position: addFloatVec3([0.5, 0.1, 0, 0.5, 0.1, 0, 0.5, 0.1, 0], true),
      normal: addFloatVec3([0, 0, 0.1, 0, 0, 0.1, 0, 0, 0.1]),
    },
    {
      position: addFloatVec3([-0.2, 0, 0.3, -0.2, 0, 0.3, -0.2, 0, 0.3], true),
      normal: addFloatVec3([0, 0, -0.05, 0, 0, -0.05, 0, 0, -0.05]),
    },
  ];
  const input = addFloatTimes([0, 2]);

  const animations: Array<Record<string, unknown>> = [];
  for (const testCase of cases) {
    const output = addNormalizedOutput(testCase, 2);
    animations.push({
      samplers: [{ input, output, interpolation: testCase.interpolation }],
      channels: [{ sampler: 0, target: { node: 0, path: 'weights' } }],
    });
  }

  const binary = new Uint8Array(byteLength);
  let cursor = 0;
  for (const chunk of chunks) {
    binary.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const document: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'Terra normalized morph animation GPU regression' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
    meshes: [{
      primitives: [{
        attributes: { POSITION: position, NORMAL: normal },
        targets: targets.map((target) => ({ POSITION: target.position, NORMAL: target.normal })),
      }],
    }],
    nodes: [{ mesh: 0 }],
    animations,
  };
  return {
    fixture: {
      document,
      binary,
      baseAccessors: { position, normal, targets },
    },
    cases,
  };
}

function unpackVec4(values: Float32Array, vertexCount: number): Float32Array {
  const result = new Float32Array(vertexCount * 3);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    result[vertex * 3] = values[vertex * 4]!;
    result[vertex * 3 + 1] = values[vertex * 4 + 1]!;
    result[vertex * 3 + 2] = values[vertex * 4 + 2]!;
  }
  return result;
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string): void {
  if (actual.length !== expected.length) throw new Error(`${label}: length mismatch`);
  for (let index = 0; index < actual.length; index += 1) {
    const gpu = actual[index]!;
    const cpu = expected[index]!;
    if (!Number.isFinite(gpu) || !Number.isFinite(cpu) || Math.abs(gpu - cpu) > 2e-4) {
      throw new Error(`${label} component ${index}: GPU ${gpu}, CPU ${cpu}`);
    }
  }
}

async function checkPose(
  device: GPUDevice,
  deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>>,
  positionsStage: GPUBuffer,
  normalsStage: GPUBuffer,
  statusStage: GPUBuffer,
  weights: Float32Array,
  expected: { readonly positions: Float32Array; readonly normals: Float32Array | undefined },
  label: string,
): Promise<void> {
  deformer.updateWeights(weights);
  const encoder = device.createCommandEncoder({ label: `normalized morph weights ${label}` });
  deformer.encode(encoder);
  const outputBytes = deformer.vertexCount * 16;
  encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, positionsStage, 0, outputBytes);
  encoder.copyBufferToBuffer(deformer.normalsBuffer, 0, normalsStage, 0, outputBytes);
  deformer.copyValidationStatus(encoder, statusStage);
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    positionsStage.mapAsync(GPUMapMode.READ),
    normalsStage.mapAsync(GPUMapMode.READ),
    statusStage.mapAsync(GPUMapMode.READ),
  ]);
  const positions = unpackVec4(new Float32Array(positionsStage.getMappedRange().slice(0)), deformer.vertexCount);
  const normals = unpackVec4(new Float32Array(normalsStage.getMappedRange().slice(0)), deformer.vertexCount);
  const status = new Uint32Array(statusStage.getMappedRange().slice(0))[0]!;
  positionsStage.unmap();
  normalsStage.unmap();
  statusStage.unmap();
  if (status !== 0) {
    throw new Error(`${label}: morph GPU status is ${status}; expected ${GltfGpuMorphStatus.NonFiniteOrOverflow | GltfGpuMorphStatus.InvalidNormal} to remain clear`);
  }
  compare(positions, expected.positions, `${label} POSITION`);
  if (expected.normals === undefined) throw new Error(`${label}: CPU oracle returned no normals`);
  compare(normals, expected.normals, `${label} NORMAL`);
}

export async function runNormalizedMorphWeightsGpuRegression(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const { fixture, cases } = buildFixture();
  const stages: GPUBuffer[] = [];
  let deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  try {
    const prepared = prepareGltfGpuMorphPrimitive(fixture.document, [fixture.binary], {
      meshIndex: 0,
      primitiveIndex: 0,
      nodeIndex: 0,
    });
    deformer = await createGltfGpuMorphDeformer(device, prepared.source);
    stages.push(
      device.createBuffer({
        label: 'normalized morph position readback',
        size: deformer.vertexCount * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      device.createBuffer({
        label: 'normalized morph normal readback',
        size: deformer.vertexCount * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      device.createBuffer({
        label: 'normalized morph status readback',
        size: 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
    );

    let poses = 0;
    const sampleTimes = [0, 1, 2];
    for (let animationIndex = 0; animationIndex < cases.length; animationIndex += 1) {
      const testCase = cases[animationIndex]!;
      const channel = prepareGltfMorphWeightsChannel(fixture.document, [fixture.binary], {
        animationIndex,
        nodeIndex: 0,
        meshIndex: 0,
      });
      if (channel.targetCount !== prepared.targetCount) {
        throw new Error(`${testCase.name}: animation target count does not match the GPU primitive`);
      }
      for (const time of sampleTimes) {
        const weights = channel.sample(time);
        const cpu = morphVertexAttributesCpu(
          fixture.document,
          [fixture.binary],
          fixture.baseAccessors,
          weights,
        );
        await checkPose(
          device,
          deformer,
          stages[0]!,
          stages[1]!,
          stages[2]!,
          weights,
          cpu,
          `${testCase.name} t=${time}`,
        );
        poses += 1;
      }
    }
    return `PASS: ${cases.length} normalized integer weight samplers (BYTE/UBYTE/SHORT/USHORT), STEP/LINEAR/CUBICSPLINE; ${poses} GPU readbacks match CPU morph output, including signed minimum decoding.`;
  } finally {
    for (const buffer of stages) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer?.dispose();
    device.destroy();
  }
}
