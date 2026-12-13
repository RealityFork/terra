import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import {
  prepareViewerHiZRuntimeFrame,
  type ViewerHiZRuntimeDrawItemLike,
} from '../src/terra/viewer/geometry/viewer-hiz-runtime-frame.ts';

function gpu<T extends object>(tag: string): T {
  return { tag } as T;
}

function fixture() {
  const imported = parseStaticSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 12 });
  const pipelines = new Map<ViewerHiZRuntimeDrawItemLike, GPURenderPipeline>();
  const drawItems: ViewerHiZRuntimeDrawItemLike[] = imported.scene.meshInstances.map((instance, index) => {
    const primitive = imported.primitives.find((candidate) => candidate.meshIndex === instance.meshIndex)!;
    const item: ViewerHiZRuntimeDrawItemLike = {
      primitive,
      instance: {
        node: instance.node,
        nodeIndex: instance.nodeIndex,
        visible: true,
        mirrored: false,
        modelBindGroup: gpu<GPUBindGroup>('model-' + index),
      },
      geometry: {
        vertexBuffer: gpu<GPUBuffer>('vertex-' + index),
        indexBuffer: gpu<GPUBuffer>('source-index-' + index),
        indexCount: primitive.indices.length,
      },
      material: {
        alphaMode: 'OPAQUE',
        doubleSided: false,
        materialBindGroup: gpu<GPUBindGroup>('material-' + index),
      },
    };
    pipelines.set(item, gpu<GPURenderPipeline>('color-pipeline-' + index));
    return item;
  });
  const packedIndexBuffers = new Map<number, GPUBuffer>(
    prepared.primitives.map((primitive) => [
      primitive.sourcePrimitiveIndex,
      gpu<GPUBuffer>('cluster-index-' + primitive.sourcePrimitiveIndex),
    ]),
  );
  return {
    imported,
    prepared,
    drawItems,
    packedIndexBuffers,
    pipelines,
    clusterAdapter: createViewerHiZGltfClusterAdapter(prepared),
  };
}

function run(state: ReturnType<typeof fixture>, overrides: Partial<Parameters<typeof prepareViewerHiZRuntimeFrame>[0]> = {}) {
  const clip = new Float32Array([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
  ]);
  const result = prepareViewerHiZRuntimeFrame({
    prepared: state.prepared,
    clusterAdapter: state.clusterAdapter,
    drawItems: state.drawItems,
    packedIndexBuffers: state.packedIndexBuffers,
    clipFromWorld: clip,
    vertexStrideBytes: 64,
    pipelineForDrawItem: (item) => state.pipelines.get(item)!,
    ...overrides,
  });
  return { result, clip };
}

test('runtime snapshot keeps camera, transforms, source depth draws and cluster material bindings aligned', () => {
  const state = fixture();
  const { result, clip } = run(state);
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.clipFromWorld.length, 16);
  assert.equal(result.depthDraws.length, state.drawItems.length);
  assert.equal(result.colorDraws.length, state.drawItems.length);
  assert.equal(result.clusterBindings.length, state.prepared.clusters.length);

  for (const depthDraw of result.depthDraws) {
    const matching = state.drawItems.find((item) =>
      result.modelMatricesByNode.get(item.instance.nodeIndex) === depthDraw.modelMatrix);
    assert.ok(matching);
    assert.equal(depthDraw.alphaMode, 'OPAQUE');
    assert.equal(depthDraw.vertexBuffer, matching!.geometry.vertexBuffer);
    assert.equal(depthDraw.indexBuffer, matching!.geometry.indexBuffer);
  }
  for (const colorDraw of result.colorDraws) {
    assert.equal(colorDraw.pipeline, state.pipelines.get(colorDraw.drawItem));
    assert.deepEqual(
      [...colorDraw.modelMatrix],
      [...result.modelMatricesByNode.get(colorDraw.drawItem.instance.nodeIndex)!],
    );
  }
  for (const binding of result.clusterBindings) {
    assert.equal(binding.drawItem.material.alphaMode, 'OPAQUE');
    assert.equal(binding.drawItem.instance.modelBindGroup.tag, 'model-' + state.drawItems.indexOf(binding.drawItem));
    assert.equal(binding.drawItem.material.materialBindGroup.tag, 'material-' + state.drawItems.indexOf(binding.drawItem));
  }

  const first = result.clipFromWorld[0]!;
  clip[0] = 9;
  assert.equal(result.clipFromWorld[0], first);
});

test('runtime snapshot falls back closed on unsupported materials, deformation, stride, and node mismatch', () => {
  const state = fixture();
  state.drawItems[0] = {
    ...state.drawItems[0]!,
    material: { ...state.drawItems[0]!.material, alphaMode: 'MASK' },
  };
  assert.deepEqual(run(state).result, { state: 'fallback', reason: 'unsupported-material' });

  const skinned = fixture();
  skinned.drawItems[0] = { ...skinned.drawItems[0]!, skinningDeformer: {} };
  assert.deepEqual(run(skinned).result, { state: 'fallback', reason: 'unsupported-deformation' });

  const wrongStride = fixture();
  assert.deepEqual(run(wrongStride, { vertexStrideBytes: 48 }).result,
    { state: 'fallback', reason: 'unsupported-geometry-layout' });

  const wrongNode = fixture();
  wrongNode.drawItems[0] = {
    ...wrongNode.drawItems[0]!,
    instance: { ...wrongNode.drawItems[0]!.instance, node: wrongNode.imported.scene.meshInstances[1]!.node },
  };
  assert.deepEqual(run(wrongNode).result, { state: 'fallback', reason: 'node-mismatch' });
});

test('runtime snapshot rejects mismatched mirrored state, invalid camera values, and pipeline failures', () => {
  const mirrored = fixture();
  mirrored.drawItems[0] = {
    ...mirrored.drawItems[0]!,
    instance: { ...mirrored.drawItems[0]!.instance, mirrored: true },
  };
  assert.deepEqual(run(mirrored).result, { state: 'fallback', reason: 'transform-mismatch' });

  const camera = fixture();
  const badCamera = new Float32Array(16);
  badCamera[0] = Number.NaN;
  assert.deepEqual(run(camera, { clipFromWorld: badCamera }).result,
    { state: 'fallback', reason: 'invalid-camera-matrix' });

  const pipeline = fixture();
  assert.deepEqual(run(pipeline, { pipelineForDrawItem: () => { throw new Error('pipeline'); } }).result,
    { state: 'fallback', reason: 'pipeline-unavailable' });
});
