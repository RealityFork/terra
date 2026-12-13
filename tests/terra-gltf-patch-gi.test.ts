import assert from 'node:assert/strict';
import test from 'node:test';
import type { StaticMaterial, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  extractGltfPatchGiGeometry,
  TERRA_GLTF_PATCH_GI_MAX_INSTANCES,
  TERRA_GLTF_PATCH_GI_MAX_SCANNED_VERTICES,
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  type GltfPatchGiPrimitiveInstance,
} from '../src/terra/gltf/gltf-patch-gi.ts';

function material(overrides: Partial<StaticMaterial> = {}): StaticMaterial {
  return {
    baseColorFactor: new Float32Array([0.5, 0.6, 0.9, 1]),
    metallicFactor: 0,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode: 'OPAQUE',
    alphaCutoff: 0.5,
    doubleSided: false,
    ...overrides,
  };
}
function primitive(triangleCount = 1): StaticPrimitive {
  return {
    meshIndex: 0, primitiveIndex: 0, mode: 4,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: null,
    indices: new Uint32Array(Array.from({ length: triangleCount }, () => [0, 1, 2]).flat()),
    attributes: {},
  };
}
function source(overrides: Partial<GltfPatchGiPrimitiveInstance> = {}): GltfPatchGiPrimitiveInstance {
  return {
    primitive: primitive(),
    material: material(),
    worldMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    isStatic: true,
    hasMaterialTextures: false,
    hasUnsupportedMaterialExtensions: false,
    hasSkin: false,
    hasMorphTargets: false,
    role: 'patch',
    ...overrides,
  };
}

test('extracts world-space triangle and linear base factor multiplied by COLOR_0', () => {
  const input = primitive();
  input.attributes.COLOR_0 = {
    values: new Float64Array([1, 0, 0, 0.3, 0, 1, 0, 0.6, 0, 0, 1, 0.9]),
    count: 3, componentsPerElement: 4, componentType: 5126, normalized: false,
  };
  const matrix = [-2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1, 0, 4, 5, 6, 1];
  const result = extractGltfPatchGiGeometry([source({ primitive: input, worldMatrix: matrix })]);
  assert.equal(result.patches.length, 1);
  assert.equal(result.triangles.length, 1);
  assert.deepEqual(result.triangles[0], { a: [4, 5, 6], b: [2, 5, 6], c: [4, 8, 6] });
  assert.ok(Math.abs(result.patches[0]!.area - 3) < 1e-6);
  assert.ok(Math.abs(result.patches[0]!.center[0] - 10 / 3) < 1e-6);
  assert.deepEqual(result.patches[0]!.normal.map((v) => v === 0 ? 0 : v), [0, 0, 1]);
  assert.deepEqual(result.patches[0]!.albedo.map((v) => Math.round(v * 1000) / 1000), [0.167, 0.2, 0.3]);
});

test('emits blocker triangles without creating extra patches', () => {
  const result = extractGltfPatchGiGeometry([
    source(),
    source({ role: 'blocker', primitive: primitive() }),
  ]);
  assert.equal(result.patches.length, 1);
  assert.equal(result.triangles.length, 2);
});

test('rejects bounded instance and vertex scans before reading geometry values', () => {
  assert.throws(
    () => extractGltfPatchGiGeometry(Array.from({ length: TERRA_GLTF_PATCH_GI_MAX_INSTANCES + 1 }, () => source())),
    /instance count exceeds/,
  );
  const largePositions = new Float32Array((TERRA_GLTF_PATCH_GI_MAX_SCANNED_VERTICES + 1) * 3);
  largePositions.set([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.throws(
    () => extractGltfPatchGiGeometry([source({ primitive: { ...primitive(), positions: largePositions } })]),
    /scanned vertex count exceeds/,
  );
});

test('rejects GI patch/triangle limits without truncating', () => {
  assert.throws(
    () => extractGltfPatchGiGeometry([source({ primitive: primitive(TERRA_PATCH_GI_MAX_PATCHES + 1) })]),
    /patch count exceeds/,
  );
  assert.throws(
    () => extractGltfPatchGiGeometry([
      source(),
      source({ role: 'blocker', primitive: primitive(TERRA_PATCH_GI_MAX_TRIANGLES) }),
    ]),
    /triangle count exceeds/,
  );
});

test('rejects non-opted-in or unsupported material and geometry', () => {
  assert.throws(() => extractGltfPatchGiGeometry([source({ isStatic: false })]), /only static/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ hasMaterialTextures: true })]), /all material textures/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ hasUnsupportedMaterialExtensions: true })]), /material extensions/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ material: material({ metallicFactor: 1 }) })]), /non-metallic/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ material: material({ doubleSided: true }) })]), /double-sided/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ material: material({ emissiveFactor: new Float32Array([0.01, 0, 0]) }) })]), /emissive/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ hasSkin: true })]), /skinned/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ hasMorphTargets: true })]), /morph targets/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ material: material({ alphaMode: 'BLEND' }) })]), /OPAQUE/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ material: material({ alphaMode: 'MASK' }) })]), /OPAQUE/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ primitive: { ...primitive(), positions: new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]) } })]), /degenerate/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ worldMatrix: [1, 0, 0] })]), /16 components/);
  assert.throws(() => extractGltfPatchGiGeometry([source({ material: material({ baseColorFactor: new Float32Array([1.1, 1, 1, 1]) }) })]), /baseColorFactor/);
});

test('rejects wrong COLOR_0 shape, normalization and component ranges', () => {
  const badColor = primitive();
  badColor.attributes.COLOR_0 = {
    values: new Float64Array([0, 0, 1]), count: 3,
    componentsPerElement: 1, componentType: 5126, normalized: false,
  };
  assert.throws(() => extractGltfPatchGiGeometry([source({ primitive: badColor })]), /COLOR_0 must be/);
  const badRange = primitive();
  badRange.attributes.COLOR_0 = {
    values: new Float64Array([0, 0, 0, 0, 0, 0, 0, 0, 1.2]), count: 3,
    componentsPerElement: 3, componentType: 5126, normalized: false,
  };
  assert.throws(() => extractGltfPatchGiGeometry([source({ primitive: badRange })]), /COLOR_0 values/);
  assert.throws(() => extractGltfPatchGiGeometry([source({
    primitive: { ...primitive(), positions: new Float32Array([0, 0, 0, Number.NaN, 0, 0, 0, 1, 0]) },
  })]), /POSITION values must be finite/);
  assert.throws(() => extractGltfPatchGiGeometry([source({
    worldMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, Number.POSITIVE_INFINITY, 0, 0, 1],
  })]), /worldMatrix component 12 must be finite/);
  assert.equal(TERRA_PATCH_GI_MAX_PATCHES, 128);
  assert.equal(TERRA_PATCH_GI_MAX_TRIANGLES, 256);
});
