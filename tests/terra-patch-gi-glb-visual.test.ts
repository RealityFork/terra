import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import { packTerraPatchGiGlbVisualVertices } from '../src/terra/gi/patch/patch-gi-glb-visual.ts';

function scene() {
  return parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
}

function controller() {
  return createTerraPatchGiGlbSceneController({
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
}

function samples(parsed: ReturnType<typeof scene>, directLight?: Parameters<typeof prepareViewerPatchGiScene>[1]['directLight']) {
  const prepared = prepareViewerPatchGiScene(parsed, { directLight });
  return prepared.patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ] as const,
    normal: patch.normal,
  }));
}

function sum(values: Float32Array): number {
  return values.reduce((total, value) => total + value, 0);
}

test('flat visual packing maps direct, indirect and combined GI per actual GLB triangle', () => {
  const parsed = scene();
  const directLight = {
    kind: 'point' as const,
    light: { position: [4, 12, 4] as const, intensity: [250, 250, 250] as const },
  };
  const control = controller();
  try {
    const frame = control.evaluate(parsed, samples(parsed, directLight), { directLight });
    const direct = packTerraPatchGiGlbVisualVertices(frame, 'direct-only');
    const indirect = packTerraPatchGiGlbVisualVertices(frame, 'indirect-only');
    const combined = packTerraPatchGiGlbVisualVertices(frame, 'direct-plus-indirect');
    assert.equal(direct.vertexCount, frame.patchCount * 3);
    assert.equal(direct.vertices.length, frame.patchCount * 18);
    assert.equal(indirect.vertices.length, direct.vertices.length);
    assert.ok(sum(frame.sourcePatchRadiance) > 0);
    assert.ok(sum(frame.surfaceIndirectRadiance) > 0);
    for (let vertex = 0; vertex < direct.vertexCount; vertex += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const index = vertex * 6 + 3 + channel;
        const patch = Math.floor(vertex / 3);
        const expectedDirect = frame.sourcePatchRadiance[patch * 3 + channel]!;
        const expectedIndirect = frame.surfaceIndirectRadiance[patch * 3 + channel]!;
        assert.equal(direct.vertices[index], expectedDirect);
        assert.equal(indirect.vertices[index], expectedIndirect);
        assert.equal(combined.vertices[index], Math.fround(expectedDirect + expectedIndirect));
      }
    }
  } finally {
    control.dispose();
  }
});

test('indirect-only visual remains exact black when the GLB has no direct or emissive source', () => {
  const original = scene();
  const parsed = {
    ...original,
    materials: original.materials.map(material => ({
      ...material, emissiveFactor: new Float32Array([0, 0, 0]), emissiveStrength: 1,
    })),
  };
  const control = controller();
  try {
    const frame = control.evaluate(parsed, samples(parsed));
    const indirect = packTerraPatchGiGlbVisualVertices(frame, 'indirect-only');
    assert.equal(frame.hasOutgoingSource, false);
    for (let vertex = 0; vertex < indirect.vertexCount; vertex += 1) {
      assert.deepEqual([...indirect.vertices.slice(vertex * 6 + 3, vertex * 6 + 6)], [0, 0, 0]);
    }
  } finally {
    control.dispose();
  }
});

test('visual vertex packing rejects malformed or over-cap frame data', () => {
  const parsed = scene();
  const control = controller();
  try {
    const frame = control.evaluate(parsed, samples(parsed));
    assert.throws(() => packTerraPatchGiGlbVisualVertices(
      { ...frame, surfaceSampleCount: frame.patchCount - 1 }, 'indirect-only',
    ), /one direct and indirect RGB sample/);
    assert.throws(() => packTerraPatchGiGlbVisualVertices(frame, 'ambient' as never), /unsupported GI visual mode/);
  } finally {
    control.dispose();
  }
});
