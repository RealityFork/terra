import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import {
  encodeViewerHiZFrameOrDirectFallback,
  type ViewerHiZFrameTransactionInput,
} from '../src/terra/viewer/geometry/viewer-hiz-frame-transaction.ts';
import type { ViewerHiZViewerDrawItemLike } from '../src/terra/viewer/geometry/viewer-hiz-draw-bindings.ts';

type DrawItem = ViewerHiZViewerDrawItemLike;

function mock<T extends object>(label: string): T {
  return { label } as T;
}

function setup() {
  const imported = parseStaticSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 12 });
  const drawItems: DrawItem[] = imported.scene.meshInstances.map((instance) => ({
    primitive: imported.primitives.find((primitive) => primitive.meshIndex === instance.meshIndex)!,
    instance: {
      nodeIndex: instance.nodeIndex,
      visible: true,
      modelBindGroup: mock<GPUBindGroup>('model'),
    },
    geometry: { vertexBuffer: mock<GPUBuffer>('vertex') },
    material: {
      alphaMode: 'OPAQUE',
      materialBindGroup: mock<GPUBindGroup>('material'),
    },
  }));
  const packedIndexBuffers = new Map<number, GPUBuffer>(
    prepared.primitives.map((primitive) => [primitive.sourcePrimitiveIndex, mock<GPUBuffer>('index')]),
  );
  const adapterUpdate = createViewerHiZGltfClusterAdapter(prepared).updateWorldBounds();
  assert.equal(adapterUpdate.state, 'ready');

  const submitted: object[] = [];
  const encoders: { label: string; finished: object }[] = [];
  const device = {
    createCommandEncoder: ({ label }: { label?: string } = {}) => {
      const finished = { label: label ?? 'unnamed' };
      encoders.push({ label: label ?? 'unnamed', finished });
      return { finish: () => finished };
    },
    queue: { submit: (commands: readonly object[]) => submitted.push(...commands) },
  } as unknown as GPUDevice;

  let chainEncodeCount = 0;
  let discardCount = 0;
  let frameSubmitCount = 0;
  const chain = {
    encode: (encoder: GPUCommandEncoder) => {
      chainEncodeCount += 1;
      return {
        commandsBuffer: mock<GPUBuffer>('indirect'),
        submit: async () => {
          frameSubmitCount += 1;
          device.queue.submit([encoder.finish()]);
        },
        discard: async () => { discardCount += 1; },
      };
    },
  } as unknown as ViewerHiZFrameTransactionInput<DrawItem>['chain'];

  const input: ViewerHiZFrameTransactionInput<DrawItem> = {
    device,
    chain,
    clipFromWorld: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    prepared,
    adapterUpdate,
    drawItems,
    packedIndexBuffers,
    opaqueDepthDraws: [],
    recordHiZ: () => {},
    recordDirect: () => {},
  };
  return {
    input, encoders, submitted,
    counts: () => ({ chainEncodeCount, discardCount, frameSubmitCount }),
  };
}

test('a later Hi-Z binding/draw failure discards its encoder and submits direct work on a fresh encoder', async () => {
  const state = setup();
  state.input.recordHiZ = () => { throw new Error('mock bind-group failure'); };
  const result = await encodeViewerHiZFrameOrDirectFallback(state.input);
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason, /mock bind-group failure/);
  assert.equal(state.counts().discardCount, 1);
  assert.equal(state.counts().frameSubmitCount, 0);
  assert.equal(state.encoders.length, 2);
  assert.equal(state.encoders[0]!.label, 'Terra viewer Hi-Z frame');
  assert.equal(state.encoders[1]!.label, 'Terra viewer direct fallback frame');
  assert.deepEqual(state.submitted, [state.encoders[1]!.finished]);
});

test('a failed cluster binding bypasses Hi-Z before creating an encoder', async () => {
  const state = setup();
  state.input.packedIndexBuffers = new Map();
  const result = await encodeViewerHiZFrameOrDirectFallback(state.input);
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason, /missing-index-buffer/);
  assert.equal(state.counts().chainEncodeCount, 0);
  assert.deepEqual(state.submitted, [state.encoders[0]!.finished]);
});

test('a successful Hi-Z transaction submits only the encoder containing current frame work', async () => {
  const state = setup();
  const result = await encodeViewerHiZFrameOrDirectFallback(state.input);
  assert.deepEqual(result, { mode: 'hiz', commandCount: state.input.prepared.clusters.length });
  assert.equal(state.counts().frameSubmitCount, 1);
  assert.equal(state.counts().discardCount, 0);
  assert.equal(state.encoders.length, 1);
  assert.deepEqual(state.submitted, [state.encoders[0]!.finished]);
});
