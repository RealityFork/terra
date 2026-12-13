import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningShowcaseGlbFixture } from './support/terra/fixtures/viewer-skinning-showcase-fixture.ts';
import { createGltfIndirectSkinningDeformer, type GltfIndirectSkinningDeformer } from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

interface Staging {
  readonly positions: GPUBuffer;
  readonly normals: GPUBuffer;
  readonly status: GPUBuffer;
  readonly args: GPUBuffer;
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 3e-4): void {
  if (actual.length !== expected.length) throw new Error(`${label}: length ${actual.length} !== ${expected.length}`);
  for (let index = 0; index < actual.length; index += 1) {
    if (!Number.isFinite(actual[index]) || Math.abs(actual[index]! - expected[index]!) > epsilon) {
      throw new Error(`${label} component ${index}: expected ${expected[index]}, got ${actual[index]}`);
    }
  }
}

function identity(): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

function translation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function expectedPositions(side: 'left' | 'right', animated: boolean): Float32Array {
  if (side === 'left') {
    return new Float32Array([
      -0.55, 0, 0,
      0.55, 0, 0,
      -0.55, animated ? 1.5 : 1, 0,
      0.55, animated ? 1.5 : 1, 0,
    ]);
  }
  return new Float32Array([
    -0.42, 0, 0,
    0.42, 0, 0,
    animated ? -0.02 : -0.42, 1.2, 0,
    animated ? 0.82 : 0.42, 1.2, 0,
  ]);
}

function palette(side: 'left' | 'right', animated: boolean): Float32Array {
  if (!animated) return new Float32Array([...identity(), ...identity()]);
  return side === 'left'
    ? new Float32Array([...identity(), ...translation(0, 0.5, 0)])
    : new Float32Array([...identity(), ...translation(0.4, 0, 0)]);
}

function makeStaging(device: GPUDevice, label: string): Staging {
  const read = (name: string, size: number) => device.createBuffer({
    label: `${label} ${name} readback`,
    size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  return {
    positions: read('positions', 4 * 16),
    normals: read('normals', 4 * 16),
    status: read('validation status', 4),
    args: read('indexed indirect arguments', 20),
  };
}

function buffersOf(staging: Staging): GPUBuffer[] {
  return [staging.positions, staging.normals, staging.status, staging.args];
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

async function runGpuFrame(
  device: GPUDevice,
  instances: readonly {
    readonly name: 'left' | 'right';
    readonly pose: ReturnType<typeof createViewerSkinPose>;
    readonly deformer: GltfIndirectSkinningDeformer;
    readonly staging: Staging;
  }[],
  animated: boolean,
): Promise<void> {
  const encoder = device.createCommandEncoder({
    label: animated ? 'two independent skin poses t1 compute and readback' : 'two independent skin poses t0 compute and readback',
  });
  for (const instance of instances) {
    const matrices = instance.pose.update();
    compare(matrices, palette(instance.name, animated), `${instance.name} palette ${animated ? 't1' : 't0'}`);
    instance.deformer.updatePose(matrices);
    instance.deformer.encodeFrame(encoder);
    instance.deformer.copyValidationStatus(encoder, instance.staging.status);
    encoder.copyBufferToBuffer(
      instance.deformer.positionsBuffer, 0, instance.staging.positions, 0, instance.deformer.vertexCount * 16,
    );
    encoder.copyBufferToBuffer(
      instance.deformer.normalsBuffer, 0, instance.staging.normals, 0, instance.deformer.vertexCount * 16,
    );
    encoder.copyBufferToBuffer(
      instance.deformer.drawIndirectBuffer, 0, instance.staging.args, 0, 20,
    );
  }
  device.queue.submit([encoder.finish()]);

  const readbacks = instances.flatMap((instance) => buffersOf(instance.staging));
  try {
    await Promise.all(readbacks.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    for (const instance of instances) {
      const packedPositions = new Float32Array(instance.staging.positions.getMappedRange().slice(0));
      const packedNormals = new Float32Array(instance.staging.normals.getMappedRange().slice(0));
      const status = new Uint32Array(instance.staging.status.getMappedRange().slice(0))[0]!;
      const args = new Uint32Array(instance.staging.args.getMappedRange().slice(0));
      const label = `${instance.name} ${animated ? 't1' : 't0'}`;
      if (status !== 0) throw new Error(`${label}: GPU skin validation status ${status}`);
      compare(args, new Uint32Array([6, 1, 0, 0, 0]), `${label} indexed indirect args`);
      compare(unpackVec4(packedPositions, 4), expectedPositions(instance.name, animated), `${label} GPU positions`);
      compare(unpackVec4(packedNormals, 4), new Float32Array([
        0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
      ]), `${label} GPU normals`);
    }
  } finally {
    for (const buffer of readbacks) {
      if (buffer.mapState === 'mapped') buffer.unmap();
    }
  }
}

export async function runViewerSkinningShowcaseGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const deformers: GltfIndirectSkinningDeformer[] = [];
  const staging: Staging[] = [];
  try {
    const imported = parseSkinnedSceneGLB(createViewerSkinningShowcaseGlbFixture());
    if (imported.meshInstances.length !== 2 || imported.primitives.length !== 2 || imported.animations.length !== 1) {
      throw new Error('Expected two distinct skinned mesh instances/primitives and one two-channel animation');
    }
    const left = imported.meshInstances.find((instance) => instance.nodeIndex === 1);
    const right = imported.meshInstances.find((instance) => instance.nodeIndex === 4);
    if (!left || !right || left.primitives[0] === right.primitives[0] || left.skin === right.skin) {
      throw new Error('Showcase meshes must have distinct primitives and skin definitions');
    }
    if (left.primitives[0]!.vertexCount !== 4 || right.primitives[0]!.vertexCount !== 4 ||
        left.skin.joints.length !== 2 || right.skin.joints.length !== 2) {
      throw new Error('Showcase geometry or joint counts differ from fixed expectations');
    }

    const leftPose = createViewerSkinPose(left.skin, left.node, {
      maxMatrixBytes: device.limits.maxStorageBufferBindingSize,
    });
    const rightPose = createViewerSkinPose(right.skin, right.node, {
      maxMatrixBytes: device.limits.maxStorageBufferBindingSize,
    });
    const leftDeformer = await createGltfIndirectSkinningDeformer(device, {
      positions: left.primitives[0]!.positions,
      normals: left.primitives[0]!.normals,
      jointIndices0: left.primitives[0]!.jointIndices0,
      weights0: left.primitives[0]!.weights0,
      indices: left.primitives[0]!.indices,
      jointCount: leftPose.jointCount,
    }, { maxCpuSnapshotBytes: 1024 * 1024 });
    deformers.push(leftDeformer);
    const rightDeformer = await createGltfIndirectSkinningDeformer(device, {
      positions: right.primitives[0]!.positions,
      normals: right.primitives[0]!.normals,
      jointIndices0: right.primitives[0]!.jointIndices0,
      weights0: right.primitives[0]!.weights0,
      indices: right.primitives[0]!.indices,
      jointCount: rightPose.jointCount,
    }, { maxCpuSnapshotBytes: 1024 * 1024 });
    deformers.push(rightDeformer);

    const leftStaging = makeStaging(device, 'left independent skin');
    staging.push(leftStaging);
    const rightStaging = makeStaging(device, 'right independent skin');
    staging.push(rightStaging);
    const frameInstances = [
      { name: 'left' as const, pose: leftPose, deformer: leftDeformer, staging: leftStaging },
      { name: 'right' as const, pose: rightPose, deformer: rightDeformer, staging: rightStaging },
    ];

    imported.animations[0]!.update(0);
    await runGpuFrame(device, frameInstances, false);
    imported.animations[0]!.update(1);
    await runGpuFrame(device, frameInstances, true);

    return 'PASS: imported two-mesh GLB used two distinct skins and two per-instance indirect deformers. At t0/t1, both indexed-indirect arg blocks were [6,1,0,0,0], validation status stayed zero, and GPU positions/normals matched the fixed independent expectations (left top +0.5Y; right top +0.4X).';
  } finally {
    for (const group of staging) {
      for (const buffer of buffersOf(group)) {
        if (buffer.mapState === 'mapped') buffer.unmap();
        buffer.destroy();
      }
    }
    for (const deformer of deformers) deformer.dispose();
    device.destroy();
  }
}
