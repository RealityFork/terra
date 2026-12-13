import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyIndexedMesh } from '../src/terra/geometry/mesh-simplify.ts';
import { selectMeshLod } from '../src/terra/geometry/lod.ts';
import {
  prepareViewerPositionOnlyLods,
  type ViewerPositionLodFallback,
} from '../src/terra/viewer/geometry/viewer-position-lod.ts';
import { selectPreparedPositionLod } from '../src/terra/geometry/mesh-lod-preparation.ts';

function makeGrid(size: number, seed: number): { positions: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array(size * size * 3);
  const triangles: number[] = [];
  let state = seed >>> 0;
  const random = () => {
    state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
    return state / 0x1_0000_0000;
  };
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const vertex = y * size + x;
    positions[vertex * 3] = x;
    positions[vertex * 3 + 1] = y;
    positions[vertex * 3 + 2] = (random() - 0.5) * 0.25;
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = (y + 1) * size + x, c = d + 1;
    triangles.push(a, b, c, a, c, d);
  }
  return { positions, indices: new Uint32Array(triangles) };
}

type Vec3 = readonly [number, number, number];

function rotateScale(point: Vec3, scale: Vec3, angle: number): Vec3 {
  const cosine = Math.cos(angle), sine = Math.sin(angle);
  const x = scale[0] * point[0], y = scale[1] * point[1], z = scale[2] * point[2];
  return [cosine * x + sine * z, y, -sine * x + cosine * z];
}

function distance3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function project(point: Vec3, depthOffset: number, fov: number, height: number): [number, number, number] {
  const z = point[2] + depthOffset;
  const focal = height / (2 * Math.tan(fov / 2));
  return [focal * point[0] / z, focal * point[1] / z, z];
}

const camera = {
  verticalFovRadians: 1,
  viewportHeightPixels: 720,
  nearPlane: 0.1,
  conservativeMaxStretch: 3,
} as const;

test('selector screen bound covers brute projected representative vertices for signed and nonuniform transforms', () => {
  const scales: readonly Vec3[] = [
    [2, 0.5, -1.5],
    [0.2, 3, -0.8],
    [1, 1, 1],
  ];
  const depths = [30, 100, 200, 500];
  let selectedCoarseCases = 0;

  for (let seed = 1; seed <= 12; seed += 1) {
    const mesh = makeGrid(4 + seed % 3, seed);
    const simplified = simplifyIndexedMesh(mesh.positions, mesh.indices, {
      targetTriangleCount: Math.floor(mesh.indices.length / 6),
    });
    if (simplified.outputTriangleCount >= mesh.indices.length / 3 ||
        simplified.objectSpaceErrorBound === null) continue;

    const minimum: [number, number, number] = [Infinity, Infinity, Infinity];
    const maximum: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let vertex = 0; vertex < mesh.positions.length / 3; vertex += 1) {
      const p: Vec3 = [
        mesh.positions[vertex * 3]!,
        mesh.positions[vertex * 3 + 1]!,
        mesh.positions[vertex * 3 + 2]!,
      ];
      for (let axis = 0; axis < 3; axis += 1) {
        minimum[axis] = Math.min(minimum[axis], p[axis]!);
        maximum[axis] = Math.max(maximum[axis], p[axis]!);
      }
    }
    const localCenter: Vec3 = [
      (minimum[0] + maximum[0]) / 2,
      (minimum[1] + maximum[1]) / 2,
      (minimum[2] + maximum[2]) / 2,
    ];
    const localRadius = Math.max(...Array.from({ length: mesh.positions.length / 3 }, (_, vertex) =>
      distance3(localCenter, [
        mesh.positions[vertex * 3]!,
        mesh.positions[vertex * 3 + 1]!,
        mesh.positions[vertex * 3 + 2]!,
      ]),
    ));

    for (const scale of scales) for (const depth of depths) {
      const angle = 0.37;
      const transformedCenter = rotateScale(localCenter, scale, angle);
      const sphere = {
        centerX: transformedCenter[0] + 0.4,
        centerY: transformedCenter[1] - 0.2,
        centerDepth: transformedCenter[2] + depth,
        radius: localRadius * camera.conservativeMaxStretch,
      };
      const selection = selectMeshLod({
        errorSpace: 'object',
        levels: [
          { errorBound: 0, triangleCount: mesh.indices.length / 3 },
          { errorBound: simplified.objectSpaceErrorBound, triangleCount: simplified.outputTriangleCount },
        ],
      }, sphere, camera, { pixelTolerance: 1e12 });
      if (selection.levelIndex !== 1) continue;
      selectedCoarseCases += 1;

      let maximumProjectedDisplacement = 0;
      for (let sourceVertex = 0; sourceVertex < mesh.positions.length / 3; sourceVertex += 1) {
        const outputVertex = simplified.sourceVertexToOutputVertex[sourceVertex]!;
        if (outputVertex === 0xffff_ffff) continue;
        const sourceLocal: Vec3 = [
          mesh.positions[sourceVertex * 3]!,
          mesh.positions[sourceVertex * 3 + 1]!,
          mesh.positions[sourceVertex * 3 + 2]!,
        ];
        const outputOffset = outputVertex * 3;
        const outputLocal: Vec3 = [
          simplified.positions[outputOffset]!,
          simplified.positions[outputOffset + 1]!,
          simplified.positions[outputOffset + 2]!,
        ];
        const sourceWorld = rotateScale(sourceLocal, scale, angle);
        const outputWorld = rotateScale(outputLocal, scale, angle);
        const sourceProjected = project([sourceWorld[0] + 0.4, sourceWorld[1] - 0.2, sourceWorld[2]], depth, camera.verticalFovRadians, camera.viewportHeightPixels);
        const outputProjected = project([outputWorld[0] + 0.4, outputWorld[1] - 0.2, outputWorld[2]], depth, camera.verticalFovRadians, camera.viewportHeightPixels);
        assert.ok(sourceProjected[2] > camera.nearPlane && outputProjected[2] > camera.nearPlane);
        maximumProjectedDisplacement = Math.max(
          maximumProjectedDisplacement,
          Math.hypot(sourceProjected[0] - outputProjected[0], sourceProjected[1] - outputProjected[1]),
        );
      }
      assert.ok(
        maximumProjectedDisplacement <= selection.screenSpaceErrorBound + 1e-6,
        `seed=${seed}, scale=${scale}, depth=${depth}: measured ${maximumProjectedDisplacement}, bound ${selection.screenSpaceErrorBound}`,
      );
    }
  }

  assert.ok(selectedCoarseCases > 0, 'the fixture must exercise selected coarse levels');
});

test('near-plane crossing makes the affected coarse level unselectable', () => {
  const selection = selectMeshLod({
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 100 },
      { errorBound: 1.1, triangleCount: 40 },
    ],
  }, { centerX: 0, centerY: 0, centerDepth: 2, radius: 0.2 }, {
    verticalFovRadians: 1,
    viewportHeightPixels: 720,
    nearPlane: 1,
  }, { pixelTolerance: 1e9 });

  assert.equal(selection.levelIndex, 0);
  assert.equal(selection.nearPlaneUnbounded, true);
  assert.equal(selection.screenSpaceErrorBound, 0);
});

test('source-only fallback requires clearing a stale previous level index', () => {
  const primitive = {
    mode: 4,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
    indices: new Uint32Array([0, 1, 3, 0, 3, 2]),
    normals: null,
    attributes: { POSITION: { count: 4, componentsPerElement: 3 } },
  };
  const fallback = prepareViewerPositionOnlyLods(primitive, {
    isStatic: true, hasSkin: false, hasMorphTargets: false,
  }, [0]) as ViewerPositionLodFallback;
  assert.equal(fallback.status, 'fallback');
  assert.equal(fallback.reason, 'no-triangle-reduction');
  assert.equal(fallback.prepared?.levels.length, 1);

  const sphere = { centerX: 0, centerY: 0, centerDepth: 10, radius: 2 };
  assert.throws(() => selectPreparedPositionLod(
    fallback.prepared!, sphere,
    { verticalFovRadians: 1, viewportHeightPixels: 720, nearPlane: 0.1, conservativeMaxStretch: 1 },
    { pixelTolerance: 2, previousLevelIndex: 1 },
  ), /previousLevelIndex/);
  const selected = selectPreparedPositionLod(
    fallback.prepared!, sphere,
    { verticalFovRadians: 1, viewportHeightPixels: 720, nearPlane: 0.1, conservativeMaxStretch: 1 },
    { pixelTolerance: 2, previousLevelIndex: 0 },
  );
  assert.equal(selected.selection.levelIndex, 0);
  assert.equal(selected.level.indices, primitive.indices);
});
