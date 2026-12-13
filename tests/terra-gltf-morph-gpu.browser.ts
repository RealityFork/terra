import { createGltfGpuMorphDeformer, GltfGpuMorphStatus, type GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import { prepareGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';
import { prepareGltfMorphWeightsChannel } from '../src/terra/gltf/animation/gltf-morph-weights-animation.ts';
import { morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';

interface Readback {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly status: number;
}

function cpuOracle(source: GltfGpuMorphSource, weights: readonly number[]): { positions: Float32Array; normals: Float32Array } {
  const vertexCount = source.positions.length / 3;
  const positions = new Float32Array(source.positions.length);
  const normals = new Float32Array(source.normals.length);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const offset = vertex * 3;
    let nx = source.normals[offset]!;
    let ny = source.normals[offset + 1]!;
    let nz = source.normals[offset + 2]!;
    for (let targetIndex = 0; targetIndex < source.targets.length; targetIndex += 1) {
      const target = source.targets[targetIndex]!;
      const positionDelta = target.positionDeltas;
      const normalDelta = target.normalDeltas;
      const weight = weights[targetIndex]!;
      if (positionDelta) {
        positions[offset] += positionDelta[offset]! * weight;
        positions[offset + 1] += positionDelta[offset + 1]! * weight;
        positions[offset + 2] += positionDelta[offset + 2]! * weight;
      }
      if (normalDelta) {
        nx += normalDelta[offset]! * weight;
        ny += normalDelta[offset + 1]! * weight;
        nz += normalDelta[offset + 2]! * weight;
      }
    }
    positions[offset] += source.positions[offset]!;
    positions[offset + 1] += source.positions[offset + 1]!;
    positions[offset + 2] += source.positions[offset + 2]!;
    const length = Math.hypot(nx, ny, nz);
    if (!(length > 1e-20) || !Number.isFinite(length)) throw new Error(`CPU oracle encountered invalid normal at vertex ${vertex}`);
    normals[offset] = nx / length;
    normals[offset + 1] = ny / length;
    normals[offset + 2] = nz / length;
  }
  return { positions, normals };
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, tolerance = 2e-4): void {
  if (actual.length !== expected.length) throw new Error(`${label} length mismatch`);
  for (let index = 0; index < actual.length; index += 1) {
    const a = actual[index]!;
    const e = expected[index]!;
    if (!Number.isFinite(a) || Math.abs(a - e) > tolerance) {
      throw new Error(`${label} component ${index}: GPU ${a}, CPU ${e}`);
    }
  }
}

function unpackVec4(values: Float32Array, vertexCount: number): Float32Array {
  const xyz = new Float32Array(vertexCount * 3);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    xyz[vertex * 3] = values[vertex * 4]!;
    xyz[vertex * 3 + 1] = values[vertex * 4 + 1]!;
    xyz[vertex * 3 + 2] = values[vertex * 4 + 2]!;
  }
  return xyz;
}

async function readPose(
  device: GPUDevice,
  deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>>,
  positionsStage: GPUBuffer,
  normalsStage: GPUBuffer,
  statusStage: GPUBuffer,
): Promise<Readback> {
  const encoder = device.createCommandEncoder({ label: 'morph compute CPU-reference readback' });
  deformer.encode(encoder);
  encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, positionsStage, 0, deformer.vertexCount * 16);
  encoder.copyBufferToBuffer(deformer.normalsBuffer, 0, normalsStage, 0, deformer.vertexCount * 16);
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
  return { positions, normals, status };
}

function fixture(): GltfGpuMorphSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    targets: [
      {
        positionDeltas: new Float32Array([0.4, -0.2, 0.1, 0.4, -0.2, 0.1, 0.4, -0.2, 0.1]),
        normalDeltas: new Float32Array([0, 1, -1, 0, 1, -1, 0, 1, -1]),
      },
      {
        positionDeltas: new Float32Array([-0.1, 0.3, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.2]),
        normalDeltas: new Float32Array([0, -1, -1, 0, -1, -1, 0, -1, -1]),
      },
    ],
  };
}

function buildGeneratedMorphGlb(): Uint8Array {
  const attributes = [
    new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    new Float32Array([0.2, 0, 0, 0.2, 0, 0, 0.2, 0, 0]),
    new Float32Array([0, 0.5, 0, 0, 0.5, 0, 0, 0.5, 0]),
    new Float32Array([0, 0.3, 0, 0, 0.3, 0, 0, 0.3, 0]),
    new Float32Array([0.25, 0, 0, 0.25, 0, 0, 0.25, 0, 0]),
    new Float32Array([0, 1, 2]),
    new Float32Array([-0.5, 0.25, 0.5, 0.75, 1, -0.25]),
  ];
  const binaryLength = attributes.reduce((sum, values) => sum + values.byteLength, 0);
  const binary = new Uint8Array(binaryLength);
  const bufferViews = attributes.map((values, index) => {
    const byteOffset = attributes.slice(0, index).reduce((sum, previous) => sum + previous.byteLength, 0);
    binary.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), byteOffset);
    return { buffer: 0, byteOffset, byteLength: values.byteLength };
  });
  const accessors = attributes.map((values, bufferView) => {
    if (bufferView < 6) {
      const min = [0, 1, 2].map((axis) => Math.min(...Array.from({ length: 3 }, (_, vertex) => values[vertex * 3 + axis]!)));
      const max = [0, 1, 2].map((axis) => Math.max(...Array.from({ length: 3 }, (_, vertex) => values[vertex * 3 + axis]!)));
      return { bufferView, componentType: 5126, count: 3, type: 'VEC3', min, max };
    }
    return bufferView === 6
      ? { bufferView, componentType: 5126, count: 3, type: 'SCALAR', min: [0], max: [2] }
      : { bufferView, componentType: 5126, count: 6, type: 'SCALAR' };
  });
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
    meshes: [{
      weights: [0.25, 0.5],
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1 },
        targets: [
          { POSITION: 2, NORMAL: 3 },
          { POSITION: 4, NORMAL: 5 },
        ],
      }],
    }],
    nodes: [{ mesh: 0, weights: [-0.5, 0.25] }],
    animations: [{
      samplers: [{ input: 6, output: 7, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 0, path: 'weights' } }],
    }],
  }
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonPaddedLength = (json.byteLength + 3) & ~3;
  const binaryPaddedLength = (binary.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonPaddedLength + 8 + binaryPaddedLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonPaddedLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonPaddedLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonPaddedLength;
  view.setUint32(binHeader, binaryPaddedLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function parseGeneratedGlb(glb: Uint8Array): { document: unknown; binary: Uint8Array } {
  const view = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2) {
    throw new Error('generated GLB header is invalid');
  }
  const jsonLength = view.getUint32(12, true);
  if (view.getUint32(16, true) !== 0x4e4f534a) throw new Error('generated GLB is missing its JSON chunk');
  const document = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jsonLength))) as unknown;
  const binaryHeader = 20 + jsonLength;
  const binaryLength = view.getUint32(binaryHeader, true);
  if (view.getUint32(binaryHeader + 4, true) !== 0x004e4942) throw new Error('generated GLB is missing its BIN chunk');
  const binary = glb.slice(binaryHeader + 8, binaryHeader + 8 + binaryLength);
  return { document, binary };
}

export async function runGpuMorphReadbackTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const source = fixture();
  let deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  let emptyDeformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  let zeroNormalDeformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  let overflowDeformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  let glbDeformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  const stages = [
    device.createBuffer({ label: 'morph readback positions', size: 3 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
    device.createBuffer({ label: 'morph readback normals', size: 3 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
    device.createBuffer({ label: 'morph readback status', size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
  ];
  try {
    deformer = await createGltfGpuMorphDeformer(device, source);
    const initialPositions = deformer.positionsBuffer;
    const initialNormals = deformer.normalsBuffer;
    const poses = [new Float32Array([0, 0]), new Float32Array([0.5, 0.25]), new Float32Array([-0.5, 0.25]), new Float32Array([0, 0])];
    for (let index = 0; index < poses.length; index += 1) {
      const weights = poses[index]!;
      deformer.updateWeights(weights);
      const gpu = await readPose(device, deformer, stages[0]!, stages[1]!, stages[2]!);
      if (gpu.status !== 0) throw new Error(`valid pose ${index} set status ${gpu.status}`);
      const cpu = cpuOracle(source, [...weights]);
      compare(gpu.positions, cpu.positions, `pose ${index} POSITION`);
      compare(gpu.normals, cpu.normals, `pose ${index} NORMAL`);
      if (deformer.positionsBuffer !== initialPositions || deformer.normalsBuffer !== initialNormals) {
        throw new Error('morph update replaced an output buffer');
      }
    }

    emptyDeformer = await createGltfGpuMorphDeformer(device, {
      positions: source.positions,
      normals: source.normals,
      targets: [],
    });
    emptyDeformer.updateWeights([]);
    const empty = await readPose(device, emptyDeformer, stages[0]!, stages[1]!, stages[2]!);
    if (empty.status !== 0) throw new Error(`empty-target path set status ${empty.status}`);
    const emptyCpu = cpuOracle({ positions: source.positions, normals: source.normals, targets: [] }, []);
    compare(empty.positions, emptyCpu.positions, 'empty target POSITION');
    compare(empty.normals, emptyCpu.normals, 'empty target NORMAL');

    const zeroNormalSource: GltfGpuMorphSource = {
      positions: source.positions,
      normals: source.normals,
      targets: [{
        normalDeltas: new Float32Array([0, 0, -1, 0, 0, -1, 0, 0, -1]),
      }],
    };
    zeroNormalDeformer = await createGltfGpuMorphDeformer(device, zeroNormalSource);
    zeroNormalDeformer.updateWeights([1]);
    const zeroNormal = await readPose(device, zeroNormalDeformer, stages[0]!, stages[1]!, stages[2]!);
    if ((zeroNormal.status & GltfGpuMorphStatus.InvalidNormal) === 0) {
      throw new Error(`zero normal did not report InvalidNormal status: ${zeroNormal.status}`);
    }
    if ([...zeroNormal.positions, ...zeroNormal.normals].some((value) => !Number.isFinite(value) || value !== 0)) {
      throw new Error('invalid normal output was not the safe zero value');
    }

    const huge = new Float32Array([2e38, 0, 0, 2e38, 0, 0, 2e38, 0, 0]);
    overflowDeformer = await createGltfGpuMorphDeformer(device, {
      positions: huge,
      normals: source.normals,
      targets: [{ positionDeltas: huge }],
    });
    overflowDeformer.updateWeights([2]);
    const overflow = await readPose(device, overflowDeformer, stages[0]!, stages[1]!, stages[2]!);
    if ((overflow.status & GltfGpuMorphStatus.NonFiniteOrOverflow) === 0) {
      throw new Error(`overflow did not report NonFiniteOrOverflow status: ${overflow.status}`);
    }
    if ([...overflow.positions, ...overflow.normals].some((value) => !Number.isFinite(value) || value !== 0)) {
      throw new Error('overflow output was not the safe zero value');
    }

    const parsedGlb = parseGeneratedGlb(buildGeneratedMorphGlb());
    const prepared = prepareGltfGpuMorphPrimitive(parsedGlb.document, [parsedGlb.binary], {
      meshIndex: 0, primitiveIndex: 0, nodeIndex: 0,
    });
    if (prepared.initialWeights[0] !== Math.fround(-0.5) || prepared.initialWeights[1] !== Math.fround(0.25)) {
      throw new Error(`adapter did not prefer node weights over mesh defaults: ${[...prepared.initialWeights]}`);
    }
    const weightAnimation = prepareGltfMorphWeightsChannel(parsedGlb.document, [parsedGlb.binary], {
      animationIndex: 0, nodeIndex: 0, meshIndex: 0,
    });
    if (weightAnimation.targetCount !== prepared.targetCount || weightAnimation.duration !== 2) {
      throw new Error('prepared GLB weights channel has incorrect target count or duration');
    }
    glbDeformer = await createGltfGpuMorphDeformer(device, prepared.source);
    let previousAnimatedPositions: Float32Array | undefined;
    for (const time of [0, 1]) {
      const weights = weightAnimation.sample(time);
      if (time === 0 && (weights[0] !== prepared.initialWeights[0] || weights[1] !== prepared.initialWeights[1])) {
        throw new Error('animation first key does not match node weights override in the generated GLB');
      }
      glbDeformer.updateWeights(weights);
      const adapterGpu = await readPose(device, glbDeformer, stages[0]!, stages[1]!, stages[2]!);
      if (adapterGpu.status !== 0) throw new Error(`adapter→weights animation→GPU path set status ${adapterGpu.status} at t=${time}`);
      const adapterCpu = morphVertexAttributesCpu(
        parsedGlb.document,
        [parsedGlb.binary],
        { position: 0, normal: 1, targets: [{ position: 2, normal: 3 }, { position: 4, normal: 5 }] },
        weights,
      );
      compare(adapterGpu.positions, adapterCpu.positions, `GLB animated POSITION t=${time}`);
      compare(adapterGpu.normals, adapterCpu.normals!, `GLB animated NORMAL t=${time}`);
      if (previousAnimatedPositions !== undefined) {
        let maximumMotion = 0;
        for (let i = 0; i < previousAnimatedPositions.length; i += 1) {
          maximumMotion = Math.max(maximumMotion, Math.abs(previousAnimatedPositions[i]! - adapterGpu.positions[i]!));
        }
        if (maximumMotion < 0.1) throw new Error('two GLB weight animation times did not produce distinct morphed positions');
      }
      previousAnimatedPositions = adapterGpu.positions;
    }

    return `PASS: ${poses.length} valid GPU morph poses (including zero/negative/mixed weights and reset), empty-target path, zero-normal and f32-overflow status/fallback, plus generated GLB adapter + weights-animation→GPU readbacks at t=0 and t=1; CPU/GPU positions and normals match, node weights override mesh defaults; no draw suppression or viewer playback is provided.`;
  } finally {
    for (const buffer of stages) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer?.dispose();
    emptyDeformer?.dispose();
    zeroNormalDeformer?.dispose();
    overflowDeformer?.dispose();
    glbDeformer?.dispose();
    device.destroy();
  }
}
