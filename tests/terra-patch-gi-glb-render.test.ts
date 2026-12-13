import assert from 'node:assert/strict';
import test from 'node:test';
import {
  packTerraPatchGiPatches,
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  packTerraPatchGiGlbWorldTriangleVertices,
  prepareTerraPatchGiGlbFrameSnapshot,
  selectTerraPatchGiGlbDisplayRadiance,
} from '../src/terra/gi/patch/patch-gi-glb-render.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

function sampleScene() {
  return parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
}

function pointLight(position: readonly [number, number, number]) {
  return { kind: 'point' as const, light: { position, intensity: [700, 700, 700] as const } };
}

test('render geometry preserves adapter world triangle order and one patch per triangle', () => {
  const scene = sampleScene();
  const prepared = prepareViewerPatchGiScene(scene);
  const packed = packTerraPatchGiGlbWorldTriangleVertices(prepared.patches, prepared.blockerTriangles);
  assert.equal(packed.length, prepared.sourceTriangleCount * 12);
  for (let triangle = 0; triangle < prepared.blockerTriangles.length; triangle += 1) {
    const source = prepared.blockerTriangles[triangle]!;
    const expected = [source.a, source.b, source.c];
    for (let vertex = 0; vertex < 3; vertex += 1) {
      const offset = (triangle * 3 + vertex) * 4;
      assert.deepEqual([...packed.slice(offset, offset + 3)], [...expected[vertex]!]);
      assert.equal(packed[offset + 3], 1);
    }
  }
});

test('display modes keep direct and one-bounce contributions separate and add before display mapping', () => {
  const patch: TerraDiffusePatch = {
    center: [0, 0, 0], area: 1, normal: [0, 1, 0], albedo: [0.2, 0.4, 0.6],
    radiance: [1, 2, 3],
  };
  const bounce = [0.5, 0.25, 0.125] as const;
  assert.deepEqual(selectTerraPatchGiGlbDisplayRadiance(patch, bounce, 'base-color'), [0.2, 0.4, 0.6]);
  assert.deepEqual(selectTerraPatchGiGlbDisplayRadiance(patch, bounce, 'direct-only'), [1, 2, 3]);
  assert.deepEqual(selectTerraPatchGiGlbDisplayRadiance(patch, bounce, 'one-bounce-only'), bounce);
  assert.deepEqual(selectTerraPatchGiGlbDisplayRadiance(patch, bounce, 'direct-plus-one-bounce'), [1.5, 2.25, 3.125]);
});

test('unsupported mode cannot silently add an ambient contribution', () => {
  const patch = {
    center: [0, 0, 0], area: 1, normal: [0, 1, 0], albedo: [0, 0, 0], radiance: [0, 0, 0],
  } as TerraDiffusePatch;
  assert.deepEqual(selectTerraPatchGiGlbDisplayRadiance(patch, [0, 0, 0], 'one-bounce-only'), [0, 0, 0]);
  assert.throws(
    () => selectTerraPatchGiGlbDisplayRadiance(patch, [0, 0, 0], 'ambient' as never),
    /unsupported patch GI display mode/,
  );
});

test('renderer packing rejects patch/triangle mismatch and malformed geometry', () => {
  const patch: TerraDiffusePatch = {
    center: [0, 0, 0], area: 1, normal: [0, 1, 0], albedo: [1, 1, 1], radiance: [0, 0, 0],
  };
  const triangle: TerraGiTriangle = { a: [0, 0, 0], b: [1, 0, 0], c: [0, 0, 1] };
  assert.throws(() => packTerraPatchGiGlbWorldTriangleVertices([patch], []), /must match/);
  assert.throws(
    () => packTerraPatchGiGlbWorldTriangleVertices([patch], [
      { a: [0, 0, 0], b: [Number.NaN, 0, 0], c: [0, 0, 1] },
    ]),
    /invalid world-space vertex/,
  );
});

test('one immutable CPU frame snapshot supplies matching direct patches, blockers, and render geometry', () => {
  const scene = sampleScene();
  const frame = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]));
  assert.equal(frame.kind, 'gi');
  assert.deepEqual([...frame.packedPatches], [...packTerraPatchGiPatches(frame.patches)]);
  assert.deepEqual(
    [...frame.packedWorldVertices],
    [...packTerraPatchGiGlbWorldTriangleVertices(frame.patches, frame.blockerTriangles)],
  );
  const cpuBounce = solveTerraDiffusePatchGiCpu(frame.patches, frame.blockerTriangles);
  assert.ok(cpuBounce.some(value => value > 0));
  assert.ok(frame.patches.some(patch => patch.radiance.some(value => value > 0)));
});

test('moving the point source updates outgoing patch radiance but keeps same-frame geometry', () => {
  const scene = sampleScene();
  const a = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]));
  const b = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([-4, 18, 8]));
  assert.equal(a.kind, 'gi');
  assert.equal(b.kind, 'gi');
  assert.deepEqual([...a.packedWorldVertices], [...b.packedWorldVertices]);
  assert.notDeepEqual([...a.packedPatches], [...b.packedPatches]);
  const bounceA = solveTerraDiffusePatchGiCpu(a.patches, a.blockerTriangles);
  const bounceB = solveTerraDiffusePatchGiCpu(b.patches, b.blockerTriangles);
  assert.ok([...bounceA].some((value, index) => Math.abs(value - bounceB[index]!) > 1e-6));
});

test('moving one selected GLB instance updates its world-space patch and render vertices without stale data', () => {
  const scene = sampleScene();
  const instance = scene.scene.meshInstances.find(item => item.meshIndex === 1);
  assert.ok(instance);
  const base = new Float32Array(instance.node.localMatrix);
  const before = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]));
  const moved = new Float32Array(base);
  moved[12] = base[12]! + 2;
  moved[14] = base[14]! - 1.5;
  instance.node.setLocalMatrix(moved);
  const after = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]));
  assert.equal(before.kind, 'gi');
  assert.equal(after.kind, 'gi');
  assert.equal(before.patches.length, 14);
  assert.equal(after.patches.length, 14);
  assert.notDeepEqual([...before.packedWorldVertices], [...after.packedWorldVertices]);
  assert.notDeepEqual([...before.packedPatches], [...after.packedPatches]);
  assert.deepEqual([...after.packedPatches], [...packTerraPatchGiPatches(after.patches)]);
  assert.ok(solveTerraDiffusePatchGiCpu(after.patches, after.blockerTriangles).every(Number.isFinite));
});

test('configured GI patch budget falls back to base color with no direct or bounce signal', () => {
  const scene = sampleScene();
  const frame = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]), { maxPatches: 12 });
  assert.equal(frame.kind, 'base-color-fallback');
  assert.match(frame.fallbackReason ?? '', /exceeds maxPatches/);
  assert.equal(frame.patches.length, 14);
  assert.ok(frame.patches.every(patch => patch.radiance.every(value => value === 0)));
  assert.deepEqual([...frame.packedPatches], [...packTerraPatchGiPatches(frame.patches)]);
  assert.ok(solveTerraDiffusePatchGiCpu(frame.patches, frame.blockerTriangles).every(value => value === 0));
});

test('budget fallback suppresses constant GLB emission as well as direct and bounced radiance', () => {
  const scene = parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
  const frame = prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]), { maxPatches: 12 });
  assert.equal(frame.kind, 'base-color-fallback');
  assert.equal(frame.patches.length, 14);
  assert.ok(frame.patches.every(patch => patch.radiance.every(value => value === 0)));
  assert.ok(frame.patches.some(patch => patch.albedo.some(value => value > 0)));
  assert.ok(solveTerraDiffusePatchGiCpu(frame.patches, frame.blockerTriangles).every(value => value === 0));
});

test('configured blocker budget also falls back without returning partial blocker geometry', () => {
  const frame = prepareTerraPatchGiGlbFrameSnapshot(sampleScene(), pointLight([4, 12, 4]), {
    maxBlockerTriangles: 8,
  });
  assert.equal(frame.kind, 'base-color-fallback');
  assert.match(frame.fallbackReason ?? '', /exceeds maxBlockerTriangles/);
  assert.equal(frame.blockerTriangles.length, 14);
  assert.ok(frame.patches.every(patch => patch.radiance.every(value => value === 0)));
});

test('subdivision keeps all represented area and never samples a triangulation subset', () => {
  const scene = sampleScene();
  const base = prepareViewerPatchGiScene(scene);
  const primitive = scene.primitives[0]!;
  const indices = primitive.indices;
  const positions = primitive.positions;
  const first = [indices[0]!, indices[1]!, indices[2]!] as const;
  const point = (index: number) => [positions[index * 3]!, positions[index * 3 + 1]!, positions[index * 3 + 2]!];
  const a = point(first[0]), b = point(first[1]), c = point(first[2]);
  const center = [(a[0]! + b[0]! + c[0]!) / 3, (a[1]! + b[1]! + c[1]!) / 3, (a[2]! + b[2]! + c[2]!) / 3];
  const centerIndex = positions.length / 3;
  const subdividedScene = {
    scene: scene.scene,
    materials: scene.materials,
    primitives: [{ ...primitive, positions: new Float32Array([...positions, ...center]), indices: new Uint32Array([
      first[0], first[1], centerIndex,
      first[1], first[2], centerIndex,
      first[2], first[0], centerIndex,
      ...indices.slice(3),
    ]) }, ...scene.primitives.slice(1)],
  };
  const subdivided = prepareViewerPatchGiScene(subdividedScene);
  const area = (patches: readonly TerraDiffusePatch[]) => patches.reduce((sum, patch) => sum + patch.area, 0);
  assert.equal(base.patches.length, base.sourceTriangleCount);
  assert.equal(subdivided.patches.length, subdivided.sourceTriangleCount);
  assert.ok(Math.abs(area(base.patches) - area(subdivided.patches)) < 1e-4);
  assert.equal(
    prepareTerraPatchGiGlbFrameSnapshot(scene, pointLight([4, 12, 4]), { maxPatches: 12 }).kind,
    'base-color-fallback',
  );
  assert.equal(
    prepareTerraPatchGiGlbFrameSnapshot(subdividedScene, pointLight([4, 12, 4]), { maxPatches: 12 }).kind,
    'base-color-fallback',
  );
});
