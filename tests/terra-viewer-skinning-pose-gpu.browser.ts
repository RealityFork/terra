import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createGltfGpuSkinningDeformer, type GltfGpuSkinningSource } from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';
import type { GltfSkin } from '../src/terra/gltf/animation/gltf-skinning.ts';

function translation(x: number, y = 0, z = 0): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 2e-4): void {
  if (actual.length !== expected.length) {
    throw new Error(`${label}: length mismatch ${actual.length} !== ${expected.length}`);
  }
  for (let index = 0; index < actual.length; index += 1) {
    if (!Number.isFinite(actual[index]) || Math.abs(actual[index]! - expected[index]!) > epsilon) {
      throw new Error(`${label} component ${index}: expected ${expected[index]}, got ${actual[index]}`);
    }
  }
}

function unpackVec4(packed: Float32Array, vertexCount: number): Float32Array {
  const values = new Float32Array(vertexCount * 3);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    values[vertex * 3] = packed[vertex * 4]!;
    values[vertex * 3 + 1] = packed[vertex * 4 + 1]!;
    values[vertex * 3 + 2] = packed[vertex * 4 + 2]!;
  }
  return values;
}

async function runFrame(
  device: GPUDevice,
  deformer: Awaited<ReturnType<typeof createGltfGpuSkinningDeformer>>,
  palette: Float32Array,
  expectedPalette: Float32Array,
  expectedPositions: Float32Array,
  frameIndex: number,
  staging: readonly [GPUBuffer, GPUBuffer, GPUBuffer],
): Promise<void> {
  compare(palette, expectedPalette, `frame ${frameIndex} mesh-relative palette`);
  deformer.updatePose(palette);
  const encoder = device.createCommandEncoder({ label: `viewer skin pose frame ${frameIndex} readback` });
  deformer.encode(encoder);
  encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, staging[0], 0, deformer.vertexCount * 16);
  encoder.copyBufferToBuffer(deformer.normalsBuffer, 0, staging[1], 0, deformer.vertexCount * 16);
  deformer.copyValidationStatus(encoder, staging[2]);
  device.queue.submit([encoder.finish()]);

  try {
    await Promise.all(staging.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    const positions = unpackVec4(new Float32Array(staging[0].getMappedRange().slice(0)), deformer.vertexCount);
    const normals = unpackVec4(new Float32Array(staging[1].getMappedRange().slice(0)), deformer.vertexCount);
    const status = new Uint32Array(staging[2].getMappedRange().slice(0))[0]!;
    if (status !== 0) throw new Error(`GPU validation status for frame ${frameIndex}: ${status}`);
    compare(positions, expectedPositions, `frame ${frameIndex} GPU positions`);
    compare(normals, new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), `frame ${frameIndex} GPU normals`);
  } finally {
    for (const buffer of staging) {
      if (buffer.mapState === 'mapped') buffer.unmap();
    }
  }
}

export async function runViewerSkinPoseGpuReadbackTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  let deformer: Awaited<ReturnType<typeof createGltfGpuSkinningDeformer>> | undefined;

  try {
    const meshNode = new Node('mesh instance', translation(10, 0, 0));
    const joint = new Node('joint', translation(12, 0, 0));
    const root = new Node('root');
    root.add(meshNode);
    root.add(joint);
    const skin: GltfSkin = {
      skinIndex: 0,
      name: 'viewer palette fixture',
      jointNodeIndices: [1],
      joints: [joint],
      skeletonNodeIndex: 0,
      skeleton: root,
      inverseBindMatrices: [translation(-1, 0, 0)],
    };
    const pose = createViewerSkinPose(skin, meshNode, {
      maxMatrixBytes: device.limits.maxStorageBufferBindingSize,
    });

    const source: GltfGpuSkinningSource = {
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
      jointCount: pose.jointCount,
    };
    deformer = await createGltfGpuSkinningDeformer(device, source);
    const stagingPositions = device.createBuffer({
      label: 'skin pose position readback',
      size: deformer.vertexCount * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(stagingPositions);
    const stagingNormals = device.createBuffer({
      label: 'skin pose normal readback',
      size: deformer.vertexCount * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(stagingNormals);
    const stagingStatus = device.createBuffer({
      label: 'skin pose validation readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(stagingStatus);
    const staging = [stagingPositions, stagingNormals, stagingStatus] as const;

    const committedPalette = pose.matrices;
    await runFrame(
      device,
      deformer,
      pose.update(),
      translation(1, 0, 0),
      new Float32Array([1, 0, 0, 2, 0, 0, 1, 1, 0]),
      0,
      staging,
    );

    joint.setLocalMatrix(translation(14, 2, 0));
    const nextPalette = pose.update();
    if (nextPalette !== committedPalette) {
      throw new Error('pose helper replaced its committed matrix palette');
    }
    await runFrame(
      device,
      deformer,
      nextPalette,
      translation(3, 2, 0),
      new Float32Array([3, 2, 0, 4, 2, 0, 3, 3, 0]),
      1,
      staging,
    );

    return 'PASS: helper produced mesh-relative palettes [1,0,0] then [3,2,0]; the GPU deformer readback matched independent position and normal expectations for both joint poses.';
  } finally {
    for (const buffer of ownedBuffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer?.dispose();
    device.destroy();
  }
}
