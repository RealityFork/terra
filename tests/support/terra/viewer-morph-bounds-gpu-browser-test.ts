import { createGltfGpuMorphDeformer, type GltfGpuMorphSource } from '../../../src/terra/gltf/animation/gltf-morph-gpu.ts';
import { createViewerMorphBoundsUpdater } from '../../../src/terra/viewer/animation/viewer-morph-bounds.ts';

const MORPH_SOURCE: GltfGpuMorphSource = {
  positions: new Float32Array([
    -1, 0, 0,
    2, 1, -0.5,
    0.25, -2, 1,
  ]),
  normals: new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]),
  targets: [
    {
      positionDeltas: new Float32Array([
        1_000_000, -200_000, 300_000,
        1_000_000, -200_000, 300_000,
        1_000_000, -200_000, 300_000,
      ]),
    },
    {
      positionDeltas: new Float32Array([
        -999_999, 199_999, -300_000,
        -999_999, 199_999, -300_000,
        -999_999, 199_999, -300_000,
      ]),
    },
    {
      positionDeltas: new Float32Array([
        0.5, 1.25, -0.75,
        -1, 0.25, 0.5,
        2, -0.5, 0.125,
      ]),
    },
  ],
};

const WORLD = new Float32Array([
  -1.5, 0.1, 0.05, 0,
  0.2, 2, 0.1, 0,
  -0.1, 0.25, 0.75, 0,
  3, -4, 2, 1,
]);

function transformPoint(matrix: Float32Array, x: number, y: number, z: number): [number, number, number] {
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function assertInside(box: { min: Float64Array; max: Float64Array }, point: readonly number[], label: string): void {
  for (let axis = 0; axis < 3; axis += 1) {
    if (!Number.isFinite(point[axis]) || point[axis]! < box.min[axis]! || point[axis]! > box.max[axis]!) {
      throw new Error(`${label} outside bound on axis ${axis}: point=${point[axis]}, range=[${box.min[axis]}, ${box.max[axis]}]`);
    }
  }
}

async function runCase(
  device: GPUDevice,
  deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>>,
  positionsStage: GPUBuffer,
  statusStage: GPUBuffer,
  weights: Float32Array,
  label: string,
): Promise<number> {
  const updater = createViewerMorphBoundsUpdater({
    positions: MORPH_SOURCE.positions,
    targets: MORPH_SOURCE.targets.map((target) => target.positionDeltas!),
  });
  const bounds = updater.update(weights, WORLD);
  deformer.updateWeights(weights);
  const encoder = device.createCommandEncoder({ label: `viewer morph bounds ${label}` });
  deformer.encode(encoder);
  encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, positionsStage, 0, deformer.vertexCount * 16);
  deformer.copyValidationStatus(encoder, statusStage);
  device.queue.submit([encoder.finish()]);
  await Promise.all([positionsStage.mapAsync(GPUMapMode.READ), statusStage.mapAsync(GPUMapMode.READ)]);
  try {
    const packed = new Float32Array(positionsStage.getMappedRange().slice(0));
    const status = new Uint32Array(statusStage.getMappedRange().slice(0))[0]!;
    if (status !== 0) throw new Error(`${label} deformer reported status ${status}`);
    for (let vertex = 0; vertex < deformer.vertexCount; vertex += 1) {
      const offset = vertex * 4;
      const local: [number, number, number] = [packed[offset]!, packed[offset + 1]!, packed[offset + 2]!];
      assertInside(bounds.local, local, `${label} vertex ${vertex} local`);
      assertInside(bounds.world, transformPoint(WORLD, ...local), `${label} vertex ${vertex} world`);
    }
    return deformer.vertexCount;
  } finally {
    positionsStage.unmap();
    statusStage.unmap();
  }
}

/** Browser-only selective test: actual production morph compute output vs CPU bounds helper. */
export async function runViewerMorphBoundsGpuBrowserTest(): Promise<string> {
  if (!('gpu' in navigator)) return 'SKIP: navigator.gpu is unavailable.';
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return 'SKIP: no WebGPU adapter is available.';
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  let deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  try {
    deformer = await createGltfGpuMorphDeformer(device, MORPH_SOURCE);
    const positionsStage = device.createBuffer({
      label: 'morph bounds fixture positions readback',
      size: deformer.vertexCount * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(positionsStage);
    const statusStage = device.createBuffer({
      label: 'morph bounds fixture status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(statusStage);

    const poses = [
      { label: 'positive', weights: new Float32Array([0.5, 0, 0.75]) },
      { label: 'negative', weights: new Float32Array([0, -0.5, -1.25]) },
      { label: 'mixed large cancellation', weights: new Float32Array([1, 1, 0.5]) },
    ];
    let checked = 0;
    for (const pose of poses) {
      checked += await runCase(device, deformer, positionsStage, statusStage, pose.weights, pose.label);
    }
    return `PASS: ${poses.length} actual GPU morph poses (${checked} vertices) stayed inside local and transformed world AABBs; positive, negative and mixed ±1e6 cancellation weights checked with a translated, reflected, nonuniform/sheared affine transform. Selective synthetic fixture only: it checks three generated vertices, not general meshes or viewer culling/framing; readback is fixture-only, and morph+skinning bounds are outside this helper's contract.`;
  } finally {
    for (const buffer of ownedBuffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer?.dispose();
    device.destroy();
  }
}
