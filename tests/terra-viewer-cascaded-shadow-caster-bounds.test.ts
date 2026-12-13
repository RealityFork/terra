import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import type { StaticMaterial, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';
import {
  deriveViewerCsmWorldCasterBounds,
  TERRA_CSM_MAX_BOUND_SOURCE_VERTICES,
  TERRA_CSM_MAX_SCENE_MESH_INSTANCES,
  type ViewerCsmStaticSceneBoundsInput,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-caster-bounds.ts';

function primitive(meshIndex: number, positions: number[], primitiveIndex = 0, materialIndex?: number): StaticPrimitive {
  return {
    meshIndex,
    primitiveIndex,
    mode: 4,
    positions: new Float32Array(positions),
    normals: null,
    indices: new Uint32Array([0, 1, 2]),
    attributes: {},
    ...(materialIndex === undefined ? {} : { materialIndex }),
  };
}

function material(alphaMode: StaticMaterial['alphaMode']): StaticMaterial {
  return {
    baseColorFactor: new Float32Array([1, 1, 1, 1]),
    metallicFactor: 0,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode,
    alphaCutoff: 0.5,
    doubleSided: false,
  };
}

function input(
  primitives: readonly StaticPrimitive[],
  instances: readonly { meshIndex: number; node: Node }[],
  materials: readonly StaticMaterial[] = [],
): ViewerCsmStaticSceneBoundsInput {
  return { scene: { meshInstances: instances }, primitives, materials };
}

function matrixScaleTranslate(sx: number, sy: number, sz: number, tx: number, ty: number, tz: number): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = sx; matrix[5] = sy; matrix[10] = sz; matrix[15] = 1;
  matrix[12] = tx; matrix[13] = ty; matrix[14] = tz;
  return matrix;
}

test('derives conservative world bounds through parent transforms per shared mesh instance', () => {
  const source = primitive(0, [-1, -2, 0, 2, 1, 3, 0, 0, -1]);
  const parent = new Node('parent', matrixScaleTranslate(2, 1, 1, 10, 0, 0));
  const first = new Node('first', matrixScaleTranslate(1, 1, 1, 0, 3, 0));
  const second = new Node('second', matrixScaleTranslate(-1, 2, 0.5, -5, 0, -2));
  parent.add(first);
  const root2 = new Node('second root', matrixScaleTranslate(1, 1, 1, 0, 0, 0));
  root2.add(second);
  const result = deriveViewerCsmWorldCasterBounds(input([source], [
    { meshIndex: 0, node: first },
    { meshIndex: 0, node: second },
  ]));
  assert.equal(result.status, 'ready');
  if (result.status !== 'ready') return;
  assert.equal(result.records.length, 2);
  assert.equal(result.records[0]!.instanceIndex, 0);
  assert.equal(result.records[1]!.instanceIndex, 1);
  assert.ok(result.records[0]!.min[0] <= 8 && result.records[0]!.min[0] > 7.999);
  assert.ok(result.records[0]!.max[0] >= 14 && result.records[0]!.max[0] < 14.001);
  assert.ok(result.records[0]!.min[1] <= 1 && result.records[0]!.max[1] >= 4);
  assert.ok(result.records[1]!.min[0] <= -7 && result.records[1]!.min[0] > -7.001);
  assert.ok(result.records[1]!.max[0] >= -4 && result.records[1]!.max[0] < -3.999);
  assert.ok(result.records[1]!.min[1] < -4 && result.records[1]!.min[1] > -4.001);
  assert.ok(result.records[1]!.max[1] > 1.999 && result.records[1]!.max[1] < 2.001);
  assert.ok(result.records[1]!.min[2] <= -2.5 && result.records[1]!.max[2] >= -0.5);
  assert.equal(result.scannedSourceVertexCount, 3, 'shared primitive POSITION is scanned once');
});

test('accepts the production static GLB loader result and transforms selected instances', () => {
  const loaded = parseStaticSceneGLB(buildSharedAttributeAwareLodGlb());
  const result = deriveViewerCsmWorldCasterBounds(loaded);
  assert.equal(result.status, 'ready');
  if (result.status !== 'ready') return;
  assert.equal(result.records.length, 2);
  assert.deepEqual(result.records.map(record => record.instanceIndex), [0, 1]);
  assert.ok(result.records[0]!.min[2] < -18 && result.records[0]!.max[2] > -18);
  assert.ok(result.records[1]!.min[2] < -60 && result.records[1]!.max[2] > -60);
});

test('uses glTF default OPAQUE and skips MASK/BLEND bounds', () => {
  const primitives = [
    primitive(0, [0, 0, 0, 1, 0, 0, 0, 1, 0]),
    primitive(1, [0, 0, 0, 1, 0, 0, 0, 1, 0], 0, 0),
    primitive(2, [0, 0, 0, 1, 0, 0, 0, 1, 0], 0, 1),
  ];
  const instances = [0, 1, 2].map(meshIndex => ({ meshIndex, node: new Node('node') }));
  const result = deriveViewerCsmWorldCasterBounds(input(primitives, instances, [
    material('MASK'),
    material('BLEND'),
  ]));
  assert.equal(result.status, 'ready');
  if (result.status !== 'ready') return;
  assert.deepEqual(result.records.map(record => record.sourcePrimitiveIndex), [0]);
  assert.equal(result.skippedNonOpaquePrimitiveCount, 2);
});

test('unsupported transforms and malformed OPAQUE geometry fail open without partial records', () => {
  const source = primitive(0, [0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const perspective = new Float32Array(16);
  perspective[0] = 1; perspective[5] = 1; perspective[10] = 1; perspective[15] = 1;
  perspective[3] = 0.1;
  const invalidNode = { worldMatrix: perspective } as unknown as Node;
  const badTransform = deriveViewerCsmWorldCasterBounds(input([source], [{ meshIndex: 0, node: invalidNode }]));
  assert.equal(badTransform.status, 'fallback');
  assert.deepEqual(badTransform.records, []);
  if (badTransform.status === 'fallback') assert.match(badTransform.reason, /affine/);

  const malformed = primitive(1, [0, 0, 0, Number.NaN, 0, 0, 0, 1, 0]);
  const badPosition = deriveViewerCsmWorldCasterBounds(input([source, malformed], [
    { meshIndex: 0, node: new Node('good') },
    { meshIndex: 1, node: new Node('bad') },
  ]));
  assert.equal(badPosition.status, 'fallback');
  assert.deepEqual(badPosition.records, []);
  if (badPosition.status === 'fallback') assert.match(badPosition.reason, /non-finite/);

  const animated = deriveViewerCsmWorldCasterBounds({
    ...input([source], [{ meshIndex: 0, node: new Node('animated') }]),
    animations: [{}],
  });
  assert.equal(animated.status, 'fallback');
  assert.deepEqual(animated.records, []);
});

test('unknown material references fail open rather than omitting a possible caster', () => {
  const source = primitive(0, [0, 0, 0, 1, 0, 0, 0, 1, 0], 0, 2);
  const result = deriveViewerCsmWorldCasterBounds(input([source], [{ meshIndex: 0, node: new Node('node') }], [
    material('OPAQUE'),
  ]));
  assert.equal(result.status, 'fallback');
  assert.deepEqual(result.records, []);
  if (result.status === 'fallback') assert.match(result.reason, /missing material/);
});

test('bounds scene instances, source primitives, vertex scanning, and emitted AABBs', () => {
  const one = primitive(0, [0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const manyInstances = Array.from({ length: TERRA_CSM_MAX_SCENE_MESH_INSTANCES + 1 }, () => ({
    meshIndex: 0, node: new Node('node'),
  }));
  const sceneLimit = deriveViewerCsmWorldCasterBounds(input([one], manyInstances));
  assert.equal(sceneLimit.status, 'fallback');
  assert.deepEqual(sceneLimit.records, []);

  const oversized = primitive(0, new Array((TERRA_CSM_MAX_BOUND_SOURCE_VERTICES + 1) * 3).fill(0));
  const vertexLimit = deriveViewerCsmWorldCasterBounds(input([oversized], [{ meshIndex: 0, node: new Node('node') }]));
  assert.equal(vertexLimit.status, 'fallback');
  assert.deepEqual(vertexLimit.records, []);

  const tooManyPrimitives = Array.from({ length: 4097 }, (_, index) =>
    primitive(index, [0, 0, 0, 1, 0, 0, 0, 1, 0]));
  const primitiveLimit = deriveViewerCsmWorldCasterBounds(input(tooManyPrimitives, []));
  assert.equal(primitiveLimit.status, 'fallback');
  assert.deepEqual(primitiveLimit.records, []);
});
