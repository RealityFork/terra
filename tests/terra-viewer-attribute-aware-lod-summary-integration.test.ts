import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import {
  ViewerAttributeAwareLodSceneCache,
  type ViewerAttributeAwareLodGpuLevel,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-scene-cache.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import {
  summarizeViewerAttributeAwareLodDraws,
  viewerAttributeAwareLodSphere,
  viewerAttributeAwareLodTargets,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

interface MockBuffer {
  readonly size: number;
  destroyed: boolean;
  destroy(): void;
}
function mockDevice(): GPUDevice {
  const lost = new Promise<unknown>(() => {});
  return {
    limits: { maxBufferSize: 64 * 1024 * 1024 },
    lost,
    createBuffer(descriptor: { size: number }): GPUBuffer {
      const buffer: MockBuffer = { size: descriptor.size, destroyed: false, destroy() { this.destroyed = true; } };
      return buffer as unknown as GPUBuffer;
    },
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    popErrorScope() { return Promise.resolve(null); },
  } as unknown as GPUDevice;
}

test('viewer LOD status summary matches selected fixture GPU geometry index counts per visible instance', async () => {
  const parsed = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  assert.equal(parsed.primitives.length, 1);
  assert.equal(parsed.scene.meshInstances.length, 2);
  const primitive = parsed.primitives[0]!;
  const prepared = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
    targetTriangleCounts: viewerAttributeAwareLodTargets(primitive.indices.length / 3),
  });
  assert.equal(prepared.status, 'prepared');
  const selectorInput = adaptAttributeAwareLodSet(prepared);
  const repacked = repackAttributeAwareLodSetForViewer(prepared);
  const cache = new ViewerAttributeAwareLodSceneCache(mockDevice());
  const lease = await cache.acquire(repacked.slice(1));

  try {
    const sphere = viewerAttributeAwareLodSphere(primitive.positions);
    const view = mat4.create();
    const selectors = parsed.scene.meshInstances.map(() => new PerInstancePositionLodSelector());
    const selections = parsed.scene.meshInstances.map((instance, index) => {
      const modelView = mat4.create();
      mat4.multiply(modelView, view, instance.node.worldMatrix);
      return selectors[index]!.select(
        selectorInput,
        sphere,
        modelView,
        { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 600, nearPlane: 0.1 },
        { pixelTolerance: 1.5, hysteresisPixels: 0.25 },
      );
    });
    if (selections[0]!.selection.levelIndex === selections[1]!.selection.levelIndex) {
      // Find a shared tolerance that makes the two authored instance distances
      // choose different levels, as the viewer does with its per-instance selector.
      let tolerance: number | undefined;
      for (let candidate = 0.05; candidate <= 1_000_000; candidate *= 1.12) {
        for (const selector of selectors) selector.reset();
        const candidateSelections = parsed.scene.meshInstances.map((instance, index) => {
          const modelView = mat4.create();
          mat4.multiply(modelView, view, instance.node.worldMatrix);
          return selectors[index]!.select(
            selectorInput,
            sphere,
            modelView,
            { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 600, nearPlane: 0.1 },
            { pixelTolerance: candidate, hysteresisPixels: 0 },
          );
        });
        if (candidateSelections[0]!.selection.levelIndex < candidateSelections[1]!.selection.levelIndex) {
          tolerance = candidate;
          for (const selector of selectors) selector.reset();
          selections.splice(0, selections.length, ...parsed.scene.meshInstances.map((instance, index) => {
            const modelView = mat4.create();
            mat4.multiply(modelView, view, instance.node.worldMatrix);
            return selectors[index]!.select(
              selectorInput,
              sphere,
              modelView,
              { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 600, nearPlane: 0.1 },
              { pixelTolerance: tolerance!, hysteresisPixels: 0 },
            );
          }));
          break;
        }
      }
      assert.notEqual(tolerance, undefined, 'fixture instances must select distinct levels at one shared tolerance');
    }
    assert.notEqual(selections[0]!.selection.levelIndex, selections[1]!.selection.levelIndex);

    const source = { indexCount: primitive.indices.length, vertexBuffer: null, indexBuffer: null };
    const visibleDraws: Array<{ indexCount: number; levelIndex: number }> = [];
    const submittedGeometry: Array<{ indexCount: number; levelIndex: number; source: boolean }> = [];
    selections.forEach((result) => {
      const levelIndex = result.selection.levelIndex;
      const selected: { indexCount: number; source: boolean; upload?: ViewerAttributeAwareLodGpuLevel } =
        levelIndex === 0
          ? { indexCount: source.indexCount, source: true }
          : {
              indexCount: lease.levels[levelIndex - 1]!.indexCount,
              source: false,
              upload: lease.levels[levelIndex - 1]!,
            };
      const expectedLevel = prepared.levels[levelIndex]!;
      assert.equal(selected.indexCount, expectedLevel.indices.length);
      assert.equal(selected.indexCount / 3, result.selection.triangleCount);
      if (selected.upload) {
        assert.equal(selected.upload.triangleCount, expectedLevel.triangleCount);
        assert.equal(selected.upload.objectSpaceErrorBound, expectedLevel.objectSpaceErrorBound);
      }
      visibleDraws.push({ indexCount: selected.indexCount, levelIndex });
      submittedGeometry.push({ indexCount: selected.indexCount, levelIndex, source: selected.source });
    });

    const summary = summarizeViewerAttributeAwareLodDraws(visibleDraws);
    assert.equal(summary.drawCount, submittedGeometry.length);
    assert.equal(summary.reducedDrawCount, submittedGeometry.filter((draw) => draw.levelIndex > 0).length);
    assert.equal(summary.submittedIndexCount,
      submittedGeometry.reduce((sum, draw) => sum + draw.indexCount, 0));
    assert.equal(summary.submittedTriangleCount,
      submittedGeometry.reduce((sum, draw) => sum + draw.indexCount / 3, 0));
    assert.deepEqual([...summary.levelDrawCounts].reduce((counts, [level, count]) => {
      counts.set(level, count);
      return counts;
    }, new Map<number, number>()), new Map(
      [...new Set(submittedGeometry.map((draw) => draw.levelIndex))]
        .sort((a, b) => a - b)
        .map((level) => [level, submittedGeometry.filter((draw) => draw.levelIndex === level).length]),
    ));
    assert.ok(submittedGeometry.some((draw) => draw.source));
    assert.ok(submittedGeometry.some((draw) => !draw.source));
    // The viewer formats its status from these same summary fields and binds
    // each selected item's geometry buffers/indexCount in the Direct draw loop.
  } finally {
    lease.release();
    cache.dispose();
  }
});
