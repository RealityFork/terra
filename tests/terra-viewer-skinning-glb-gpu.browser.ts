import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';
import { createGltfIndirectSkinningDeformer } from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

function matrixTranslation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 3e-4): void {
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

async function runReadback(
  device: GPUDevice,
  deformer: Awaited<ReturnType<typeof createGltfIndirectSkinningDeformer>>,
  palette: Float32Array,
  expectedPalette: Float32Array,
  expectedPositions: Float32Array,
  label: string,
  staging: readonly [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer],
): Promise<void> {
  compare(palette, expectedPalette, `${label} palette`);
  deformer.updatePose(palette);
  const encoder = device.createCommandEncoder({ label: `${label} imported GLB skinning` });
  deformer.encodeFrame(encoder);
  encoder.copyBufferToBuffer(deformer.drawIndirectBuffer, 0, staging[3], 0, 20);
  encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, staging[0], 0, deformer.vertexCount * 16);
  encoder.copyBufferToBuffer(deformer.normalsBuffer, 0, staging[1], 0, deformer.vertexCount * 16);
  deformer.copyValidationStatus(encoder, staging[2]);
  device.queue.submit([encoder.finish()]);

  try {
    await Promise.all(staging.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    const positions = unpackVec4(new Float32Array(staging[0].getMappedRange().slice(0)), deformer.vertexCount);
    const normals = unpackVec4(new Float32Array(staging[1].getMappedRange().slice(0)), deformer.vertexCount);
    const status = new Uint32Array(staging[2].getMappedRange().slice(0))[0]!;
    const drawArgs = new Uint32Array(staging[3].getMappedRange().slice(0));
    if (status !== 0) throw new Error(`${label}: GPU validation status is ${status}`);
    const expectedArgs = [6, 1, 0, 0, 0];
    for (let index = 0; index < expectedArgs.length; index += 1) {
      if (drawArgs[index] !== expectedArgs[index]) {
        throw new Error(`${label}: indirect arg ${index} expected ${expectedArgs[index]}, got ${drawArgs[index]}`);
      }
    }
    compare(positions, expectedPositions, `${label} GPU positions`);
    compare(normals, new Float32Array([
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
      0, 0, 1,
    ]), `${label} GPU normals`);
  } finally {
    for (const buffer of staging) {
      if (buffer.mapState === 'mapped') buffer.unmap();
    }
  }
}

export async function runViewerSkinningGlbGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  let deformer: Awaited<ReturnType<typeof createGltfIndirectSkinningDeformer>> | undefined;

  try {
    const imported = parseSkinnedSceneGLB(createViewerSkinningGlbFixture());
    if (imported.meshInstances.length !== 2 || imported.primitives.length !== 1 || imported.animations.length !== 1) {
      throw new Error('Imported fixture did not contain two instances, one shared primitive, and one animation');
    }
    const [near, far] = imported.meshInstances;
    const primitive = imported.primitives[0]!;
    if (!near || !far || near.primitives[0] !== primitive || far.primitives[0] !== primitive) {
      throw new Error('Imported mesh instances do not share the fixture primitive');
    }
    if (near.skin !== far.skin || near.skin.jointNodeIndices.length !== 2) {
      throw new Error('Imported instances do not share the expected two-joint skin');
    }
    if (primitive.vertexCount !== 4 || primitive.triangleCount !== 2) {
      throw new Error('Imported fixture geometry has unexpected dimensions');
    }

    const nearPose = createViewerSkinPose(near.skin, near.node, {
      maxMatrixBytes: device.limits.maxStorageBufferBindingSize,
    });
    const farPose = createViewerSkinPose(far.skin, far.node, {
      maxMatrixBytes: device.limits.maxStorageBufferBindingSize,
    });
    deformer = await createGltfIndirectSkinningDeformer(device, {
      positions: primitive.positions,
      normals: primitive.normals,
      jointIndices0: primitive.jointIndices0,
      weights0: primitive.weights0,
      indices: primitive.indices,
      jointCount: nearPose.jointCount,
    });

    const positionReadback = device.createBuffer({
      label: 'imported skin position readback',
      size: deformer.vertexCount * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(positionReadback);
    const normalReadback = device.createBuffer({
      label: 'imported skin normal readback',
      size: deformer.vertexCount * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(normalReadback);
    const statusReadback = device.createBuffer({
      label: 'imported skin status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(statusReadback);
    const indirectArgsReadback = device.createBuffer({
      label: 'imported skin indexed-indirect args readback',
      size: 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(indirectArgsReadback);
    const staging = [positionReadback, normalReadback, statusReadback, indirectArgsReadback] as const;

    imported.animations[0]!.update(0);
    await runReadback(
      device,
      deformer,
      nearPose.update(),
      new Float32Array([...matrixTranslation(0, 0, 0), ...matrixTranslation(0, 0, 0)]),
      new Float32Array([
        0, 0, 0,
        1, 0, 0,
        0, 1, 0,
        1, 1, 0,
      ]),
      't=0 near instance',
      staging,
    );
    await runReadback(
      device,
      deformer,
      farPose.update(),
      new Float32Array([...matrixTranslation(-10, 0, 0), ...matrixTranslation(-10, 0, 0)]),
      new Float32Array([
        -10, 0, 0,
        -9, 0, 0,
        -10, 1, 0,
        -9, 1, 0,
      ]),
      't=0 far instance',
      staging,
    );

    imported.animations[0]!.update(1);
    await runReadback(
      device,
      deformer,
      nearPose.update(),
      new Float32Array([
        ...matrixTranslation(0, 0, 0),
        ...matrixTranslation(0, 1, 0),
      ]),
      new Float32Array([
        0, 0, 0,
        1, 0.5, 0,
        0, 2, 0,
        1, 2, 0,
      ]),
      't=1 near instance',
      staging,
    );
    await runReadback(
      device,
      deformer,
      farPose.update(),
      new Float32Array([
        ...matrixTranslation(-10, 0, 0),
        ...matrixTranslation(-10, 1, 0),
      ]),
      new Float32Array([
        -10, 0, 0,
        -9, 0.5, 0,
        -10, 2, 0,
        -9, 2, 0,
      ]),
      't=1 far instance',
      staging,
    );

    return 'PASS: imported self-authored GLB shared one two-joint skin and quad across two mesh instances. At t=0 and t=1, the indirect deformer produced [indexCount=6, instanceCount=1, firstIndex=0, baseVertex=0, firstInstance=0] plus matching four-vertex GPU position/normal readbacks for both per-instance palettes.';
  } finally {
    for (const buffer of ownedBuffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer?.dispose();
    device.destroy();
  }
}
