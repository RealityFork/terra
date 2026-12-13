import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { ViewerAttributeAwareLodWorkerClient, type ViewerAttributeAwareLodWorkerLike } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import type { AttributeAwareMeshInput } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

interface WorkerRequest {
  readonly type: 'prepare';
  readonly id: number;
  readonly positions: ArrayBuffer;
  readonly indices: ArrayBuffer;
  readonly attributes: Readonly<Record<string, ArrayBuffer>>;
  readonly targetTriangleCounts: readonly number[];
}

class PreparationWorkerHarness implements ViewerAttributeAwareLodWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  terminated = false;

  postMessage(message: unknown): void {
    const request = message as WorkerRequest;
    setTimeout(() => {
      if (this.terminated) return;
      try {
        const attributes: Record<string, Float32Array> = {};
        for (const [name, buffer] of Object.entries(request.attributes)) {
          attributes[name] = new Float32Array(buffer);
        }
        const input: AttributeAwareMeshInput = {
          positions: new Float32Array(request.positions),
          indices: new Uint32Array(request.indices),
          attributes,
        };
        const prepared = prepareAttributeAwareLods(input, {
          targetTriangleCounts: request.targetTriangleCounts,
        });
        const repacked = repackAttributeAwareLodSetForViewer(prepared);
        this.onmessage?.({ data: { type: 'result', id: request.id, prepared, repacked } });
      } catch (error) {
        this.onmessage?.({
          data: {
            type: 'error',
            id: request.id,
            message: error instanceof Error ? error.message : String(error),
          },
        });
      }
    }, 0);
  }

  terminate(): void {
    this.terminated = true;
  }
}

function bytes(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer, view.byteOffset, view.byteLength).slice();
}

function snapshotPrimitive(primitive: {
  positions: Float32Array;
  indices: Uint32Array;
  attributes: Record<string, { values: Float64Array | Float32Array | Uint8Array | Uint16Array | Uint32Array }>;
}): { positions: Float32Array; indices: Uint32Array; attributes: Record<string, ArrayBufferView> } {
  return {
    positions: primitive.positions.slice(),
    indices: primitive.indices.slice(),
    attributes: Object.fromEntries(
      Object.entries(primitive.attributes).map(([name, attribute]) => [name, attribute.values.slice()]),
    ),
  };
}

function snapshotInput(input: AttributeAwareMeshInput): AttributeAwareMeshInput {
  return {
    positions: input.positions.slice(),
    indices: input.indices.slice(),
    attributes: Object.fromEntries(
      Object.entries(input.attributes).map(([name, values]) => [name, values.slice()]),
    ),
  };
}

test('production GLB loader → worker client → prepared/repacked bytes match CPU oracle without mutating imported source', async () => {
  const loaded = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  assert.equal(loaded.animations.length, 0);
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);

  const primitive = loaded.primitives[0]!;
  const sourceBefore = snapshotPrimitive(primitive);
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const inputBefore = snapshotInput(input);
  const targetTriangleCounts = [180, 120, 60];
  const expectedPrepared = prepareAttributeAwareLods(input, { targetTriangleCounts });
  const expectedRepacked = repackAttributeAwareLodSetForViewer(expectedPrepared);
  const worker = new PreparationWorkerHarness();
  const client = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => worker });

  let actual: Awaited<ReturnType<typeof client.prepare>> | undefined;
  try {
    actual = await client.prepare(input, { targetTriangleCounts });
    assert.equal(actual.prepared.status, expectedPrepared.status);
    assert.equal(actual.prepared.sourceTriangleCount, expectedPrepared.sourceTriangleCount);
    assert.deepEqual(actual.prepared.diagnostics, expectedPrepared.diagnostics);
    assert.equal(actual.prepared.levels.length, expectedPrepared.levels.length);
    assert.equal(actual.repacked.length, expectedRepacked.length);

    for (let levelIndex = 0; levelIndex < expectedPrepared.levels.length; levelIndex += 1) {
      const actualLevel = actual.prepared.levels[levelIndex]!;
      const expectedLevel = expectedPrepared.levels[levelIndex]!;
      assert.equal(actualLevel.kind, expectedLevel.kind);
      assert.equal(actualLevel.triangleCount, expectedLevel.triangleCount);
      assert.equal(actualLevel.objectSpaceErrorBound, expectedLevel.objectSpaceErrorBound);
      assert.equal(actualLevel.collapseCount, expectedLevel.collapseCount);
      assert.deepEqual(bytes(actualLevel.positions), bytes(expectedLevel.positions), `prepared L${levelIndex} POSITION bytes`);
      assert.deepEqual(bytes(actualLevel.indices), bytes(expectedLevel.indices), `prepared L${levelIndex} index bytes`);
      assert.deepEqual(Object.keys(actualLevel.attributes).sort(), Object.keys(expectedLevel.attributes).sort());
      for (const name of Object.keys(expectedLevel.attributes)) {
        assert.deepEqual(
          bytes(actualLevel.attributes[name]!),
          bytes(expectedLevel.attributes[name]!),
          `prepared L${levelIndex} ${name} bytes`,
        );
      }

      const actualPacked = actual.repacked[levelIndex]!;
      const expectedPacked = expectedRepacked[levelIndex]!;
      assert.equal(actualPacked.triangleCount, expectedPacked.triangleCount);
      assert.equal(actualPacked.objectSpaceErrorBound, expectedPacked.objectSpaceErrorBound);
      assert.deepEqual(bytes(actualPacked.vertices), bytes(expectedPacked.vertices), `viewer L${levelIndex} vertex bytes`);
      assert.deepEqual(bytes(actualPacked.indices), bytes(expectedPacked.indices), `viewer L${levelIndex} index bytes`);
    }

    assert.deepEqual(primitive.positions, sourceBefore.positions);
    assert.deepEqual(primitive.indices, sourceBefore.indices);
    for (const [name, values] of Object.entries(sourceBefore.attributes)) {
      assert.deepEqual(primitive.attributes[name]!.values, values, `imported source ${name} remains unchanged`);
    }
    assert.deepEqual(input.positions, inputBefore.positions);
    assert.deepEqual(input.indices, inputBefore.indices);
    for (const [name, values] of Object.entries(inputBefore.attributes)) {
      assert.deepEqual(input.attributes[name], values, `adapted input ${name} remains unchanged`);
    }
  } finally {
    actual?.release();
    client.dispose();
  }
});
