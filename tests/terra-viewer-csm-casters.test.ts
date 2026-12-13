import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import type { StaticMaterial, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  prepareViewerCsmCasters,
  uploadViewerCsmCasters,
  VIEWER_CSM_MAX_PRIMITIVE_INSTANCE_VISITS,
} from '../src/terra/viewer/lighting/viewer-csm-casters.ts';

function primitive(
  meshIndex: number,
  positions: Float32Array,
  indices = new Uint32Array([0, 1, 2]),
  materialIndex?: number,
): StaticPrimitive {
  return {
    meshIndex, primitiveIndex: 0, mode: 4, positions, normals: null, indices, attributes: {},
    ...(materialIndex === undefined ? {} : { materialIndex }),
  };
}
function material(alphaMode: StaticMaterial['alphaMode']): StaticMaterial {
  return {
    alphaMode, baseColorFactor: new Float32Array([1, 1, 1, 1]),
    metallicFactor: 0, roughnessFactor: 1, emissiveFactor: new Float32Array(3),
    alphaCutoff: 0.5, doubleSided: false,
  };
}
function matrix(values: number[]): Node {
  return new Node('mesh', new Float32Array(values));
}
const identity = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
function scene(primitives: StaticPrimitive[], materials: StaticMaterial[], instances: Array<{ meshIndex: number; nodeIndex: number; node?: Node }>): StaticSceneGLB {
  return {
    primitives, materials,
    scene: {
      sceneIndex: 0, roots: [], nodes: [],
      meshInstances: instances.map(item => ({
        meshIndex: item.meshIndex, nodeIndex: item.nodeIndex, node: item.node ?? matrix(identity),
      })),
      getNode: () => undefined,
    },
  };
}

test('expands indexed OPAQUE triangles for every selected-scene instance and transforms them to world space', () => {
  const positions = new Float32Array([0,0,0, 1,0,0, 0,1,0, 90,90,90]);
  const sourceIndices = new Uint32Array([2, 0, 1]);
  const beforePositions = positions.slice();
  const beforeIndices = sourceIndices.slice();
  const translateScale = [2,0,0,0, 0,3,0,0, 0,0,1,0, 10,-2,4,1];
  const result = prepareViewerCsmCasters(scene(
    [primitive(0, positions, sourceIndices)],
    [],
    [{ meshIndex: 0, nodeIndex: 0, node: matrix(identity) }, { meshIndex: 0, nodeIndex: 1, node: matrix(translateScale) }],
  ));
  assert.equal(result.casterCount, 2);
  assert.equal(result.vertexCount, 6);
  assert.equal(result.byteLength, 72);
  assert.deepEqual([...result.positions], [
    0,1,0, 0,0,0, 1,0,0,
    10,1,4, 10,-2,4, 12,-2,4,
  ]);
  assert.deepEqual(positions, beforePositions);
  assert.deepEqual(sourceIndices, beforeIndices);
  assert.equal(result.omittedMaskCount, 0);
  assert.equal(result.omittedBlendCount, 0);
});

test('skips and counts MASK/BLEND per scene instance while default material remains OPAQUE', () => {
  const geometry = new Float32Array([0,0,0, 1,0,0, 0,1,0]);
  const prepared = scene(
    [primitive(0, geometry, undefined, 0), primitive(1, geometry, undefined, 1), primitive(2, geometry)],
    [material('MASK'), material('BLEND')],
    [
      { meshIndex: 0, nodeIndex: 0 },
      { meshIndex: 1, nodeIndex: 1 },
      { meshIndex: 2, nodeIndex: 2 },
      { meshIndex: 2, nodeIndex: 3, node: matrix([1,0,0,0,0,1,0,0,0,0,1,0,5,0,0,1]) },
    ],
  );
  const result = prepareViewerCsmCasters(prepared);
  assert.equal(result.casterCount, 2);
  assert.equal(result.omittedMaskCount, 1);
  assert.equal(result.omittedBlendCount, 1);
  assert.deepEqual([...result.positions], [
    0,0,0, 1,0,0, 0,1,0,
    5,0,0, 6,0,0, 5,1,0,
  ]);
});

test('MASK-only scene uploads a bounded no-draw OPAQUE placeholder for controller input', async () => {
  const geometry = new Float32Array([0,0,0, 1,0,0, 0,1,0]);
  const result = prepareViewerCsmCasters(scene(
    [primitive(0, geometry, undefined, 0)],
    [material('MASK')],
    [{ meshIndex: 0, nodeIndex: 0 }],
  ));
  assert.equal(result.positions.length, 0);
  assert.equal(result.vertexCount, 0);
  assert.equal(result.casterCount, 0);
  assert.equal(result.omittedMaskCount, 1);

  const previous = installGpuGlobals();
  try {
    const upload = mockUpload();
    const buffer = await uploadViewerCsmCasters(upload.device, result);
    assert.equal(buffer, upload.buffer);
    assert.equal(buffer.size, 12);
    assert.deepEqual(upload.events.slice(0, 7), [
      'push:validation', 'push:out-of-memory', 'create', 'map', 'unmap', 'pop:out-of-memory', 'pop:validation',
    ]);
  } finally {
    restoreGpuGlobals(previous);
  }
});

test('fails closed for bad indices, nonfinite transformed data, projective matrices and nonstatic scenes', () => {
  const geometry = new Float32Array([0,0,0, 1,0,0, 0,1,0]);
  assert.throws(() => prepareViewerCsmCasters(scene(
    [primitive(0, geometry, new Uint32Array([0, 1, 3]))], [], [{ meshIndex: 0, nodeIndex: 0 }],
  )), /index exceeds/);
  const nonfinite = new Float32Array([0,0,0, 1,0,0, 0,Number.NaN,0]);
  assert.throws(() => prepareViewerCsmCasters(scene(
    [primitive(0, nonfinite)], [], [{ meshIndex: 0, nodeIndex: 0 }],
  )), /finite coordinates/);
  const projective = identity.slice(); projective[3] = 0.25;
  assert.throws(() => prepareViewerCsmCasters(scene(
    [primitive(0, geometry)], [], [{ meshIndex: 0, nodeIndex: 0, node: matrix(projective) }],
  )), /projective/);
  const animated = scene([primitive(0, geometry)], [], [{ meshIndex: 0, nodeIndex: 0 }]) as StaticSceneGLB & { animations: unknown[] };
  animated.animations = [{}];
  assert.throws(() => prepareViewerCsmCasters(animated), /static unskinned/);
  assert.throws(() => prepareViewerCsmCasters(scene(
    [primitive(0, geometry, undefined, 4)], [material('OPAQUE')], [{ meshIndex: 0, nodeIndex: 0 }],
  )), /materialIndex/);
  const invalidMode = primitive(0, geometry);
  (invalidMode as unknown as { mode: number }).mode = 1;
  assert.throws(() => prepareViewerCsmCasters(scene(
    [invalidMode], [], [{ meshIndex: 0, nodeIndex: 0 }],
  )), /TRIANGLES mode/);
  const invalidAlpha = material('OPAQUE');
  (invalidAlpha as unknown as { alphaMode: string }).alphaMode = 'CUSTOM';
  assert.throws(() => prepareViewerCsmCasters(scene(
    [primitive(0, geometry, undefined, 0)], [invalidAlpha], [{ meshIndex: 0, nodeIndex: 0 }],
  )), /alphaMode is unsupported/);
});

test('checks expanded vertex cap before allocating the bounded output array', () => {
  const largeIndices = new Uint32Array(1_000_002);
  const input = scene(
    [primitive(0, new Float32Array([0,0,0, 1,0,0, 0,1,0]), largeIndices)],
    [], [{ meshIndex: 0, nodeIndex: 0 }],
  );
  assert.throws(() => prepareViewerCsmCasters(input), /12,000,000-byte staging limit/);
});

function installGpuGlobals(): { old: typeof globalThis.GPUBufferUsage | undefined } {
  const old = globalThis.GPUBufferUsage;
  Object.assign(globalThis, { GPUBufferUsage: { VERTEX: 32 } });
  return { old };
}
function restoreGpuGlobals(previous: { old: typeof globalThis.GPUBufferUsage | undefined }): void {
  Object.assign(globalThis, { GPUBufferUsage: previous.old });
}
function mockUpload(options: { failMap?: boolean; oom?: boolean } = {}) {
  const events: string[] = [];
  const scopes: GPUErrorFilter[] = [];
  let destroyed = 0;
  let mapped = false;
  let allocatedSize = 1024;
  const backing = new ArrayBuffer(1024);
  const buffer = {
    get size() { return allocatedSize; }, usage: 32,
    getMappedRange() { events.push('map'); if (options.failMap) throw new Error('map failed'); mapped = true; return backing; },
    unmap() { events.push('unmap'); mapped = false; },
    destroy() { events.push('destroy'); destroyed += 1; },
  } as unknown as GPUBuffer;
  const device = {
    limits: { maxBufferSize: 2048 },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); events.push('push:' + filter); },
    popErrorScope() {
      const filter = scopes.pop();
      events.push('pop:' + filter);
      return Promise.resolve(options.oom && filter === 'out-of-memory' ? ({ message: 'simulated OOM' } as GPUOutOfMemoryError) : null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      events.push('create');
      assert.equal(descriptor.mappedAtCreation, true);
      assert.equal(descriptor.usage, 32);
      allocatedSize = descriptor.size;
      return buffer;
    },
  } as unknown as GPUDevice;
  return { device, buffer, events, get destroyed() { return destroyed; }, get mapped() { return mapped; } };
}

test('uploads packed world triangles under synchronous LIFO scopes and destroys a failed candidate', async () => {
  const previous = installGpuGlobals();
  try {
    const prepared = prepareViewerCsmCasters(scene(
      [primitive(0, new Float32Array([0,0,0, 1,0,0, 0,1,0]))], [], [{ meshIndex: 0, nodeIndex: 0 }],
    ));
    const upload = mockUpload();
    const buffer = await uploadViewerCsmCasters(upload.device, prepared);
    assert.equal(buffer, upload.buffer);
    assert.deepEqual(upload.events.slice(0, 7), [
      'push:validation', 'push:out-of-memory', 'create', 'map', 'unmap', 'pop:out-of-memory', 'pop:validation',
    ]);
    assert.equal(upload.destroyed, 0);
    assert.equal(upload.mapped, false);
    assert.deepEqual([...new Float32Array((upload.buffer as unknown as { getMappedRange: () => ArrayBuffer }).getMappedRange()).slice(0, 9)],
      [...prepared.positions]);
  } finally {
    restoreGpuGlobals(previous);
  }

  const globals = installGpuGlobals();
  try {
    const prepared = prepareViewerCsmCasters(scene(
      [primitive(0, new Float32Array([0,0,0, 1,0,0, 0,1,0]))], [], [{ meshIndex: 0, nodeIndex: 0 }],
    ));
    const failed = mockUpload({ failMap: true });
    await assert.rejects(uploadViewerCsmCasters(failed.device, prepared), /map failed/);
    assert.equal(failed.destroyed, 1);
    assert.deepEqual(failed.events.slice(-3), ['pop:out-of-memory', 'pop:validation', 'destroy']);

    const oom = mockUpload({ oom: true });
    await assert.rejects(uploadViewerCsmCasters(oom.device, prepared), /simulated OOM/);
    assert.equal(oom.destroyed, 1);
    assert.deepEqual(oom.events.slice(-3), ['pop:out-of-memory', 'pop:validation', 'destroy']);

    prepared.positions[0] = Number.NaN;
    const noAllocation = mockUpload();
    await assert.rejects(uploadViewerCsmCasters(noAllocation.device, prepared), /finite Float32 values/);
    assert.equal(noAllocation.events.length, 0);
  } finally {
    restoreGpuGlobals(globals);
  }
});

test('rejects over-limit device buffers before error scopes or allocation', async () => {
  const previous = installGpuGlobals();
  try {
    const prepared = prepareViewerCsmCasters(scene(
      [primitive(0, new Float32Array([0,0,0, 1,0,0, 0,1,0]))], [], [{ meshIndex: 0, nodeIndex: 0 }],
    ));
    let allocations = 0;
    const device = { limits: { maxBufferSize: 4 }, createBuffer() { allocations += 1; } } as unknown as GPUDevice;
    await assert.rejects(uploadViewerCsmCasters(device, prepared), /maxBufferSize/);
    assert.equal(allocations, 0);
  } finally {
    restoreGpuGlobals(previous);
  }
});

test('exposes explicit complexity limits for scene traversal', () => {
  assert.equal(VIEWER_CSM_MAX_PRIMITIVE_INSTANCE_VISITS, 262_144);
});
