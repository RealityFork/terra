import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { prepareGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';
import { buildMorphColorAnimationDemoGLB } from './support/terra/fixtures/gltf-morph-color-demo.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { validateGltfColor0 } from '../src/terra/viewer/materials/viewer-vertex-color.ts';

test('generated morph COLOR_0 GLB keeps normalized UBYTE RGBA through import and viewer packing', () => {
  const bytes = buildMorphColorAnimationDemoGLB();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);

  const staticData = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    animationHandling: 'external',
    morphHandling: 'external',
  });
  const primitive = staticData.primitives[0]!;
  const color = primitive.attributes.COLOR_0;
  assert.ok(color);
  assert.equal(color.componentType, 5121);
  assert.equal(color.normalized, true);
  assert.equal(color.componentsPerElement, 4);
  assert.equal(color.count, primitive.positions.length / 3);
  assert.ok(primitive.materialIndex === undefined || staticData.materials[primitive.materialIndex]?.alphaMode === 'OPAQUE');
  validateGltfColor0(color, primitive.positions.length / 3);

  const packed = createInterleavedGeometry(primitive);
  const expected = [1, 48 / 255, 32 / 255, 1];
  for (let component = 0; component < 4; component += 1) {
    assert.ok(Math.abs(packed.vertices[12 + component]! - expected[component]!) < 1e-7);
  }
  const prepared = prepareGltfGpuMorphPrimitive(parsed.json, [parsed.bin], {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  assert.equal(prepared.vertexCount, primitive.positions.length / 3);
  assert.equal(prepared.targetCount, 2);
});

test('morph adapter rejects COLOR_0 target deltas while accepting base COLOR_0', () => {
  const parsed = parseGLB(buildMorphColorAnimationDemoGLB());
  assert.ok(parsed.bin);
  const document = JSON.parse(JSON.stringify(parsed.json)) as {
    meshes: Array<{ primitives: Array<{ targets: Array<Record<string, number>> }> }>;
  };
  document.meshes[0]!.primitives[0]!.targets[0]!.COLOR_0 = 999;
  assert.throws(
    () => prepareGltfGpuMorphPrimitive(document, [parsed.bin!], {
      meshIndex: 0,
      primitiveIndex: 0,
      nodeIndex: 0,
    }),
    /semantic COLOR_0 is unsupported/,
  );
});

test('morph viewer COLOR_0 validator rejects malformed formats and component ranges', () => {
  const glb = buildMorphColorAnimationDemoGLB();
  const parsed = parseGLB(glb);
  const staticData = parseStaticGLB(glb, {
    sceneHandling: 'external',
    animationHandling: 'external',
    morphHandling: 'external',
  });
  const valid = staticData.primitives[0]!.attributes.COLOR_0!;
  validateGltfColor0(valid, staticData.primitives[0]!.positions.length / 3);

  assert.throws(() => validateGltfColor0({
    ...valid,
    componentType: 5121,
    normalized: false,
  }, valid.count), /unnormalized FLOAT/);
  assert.throws(() => validateGltfColor0({
    ...valid,
    values: new Float64Array([1.1, 0, 0, 1, ...valid.values.slice(4)]),
    componentType: 5126,
    normalized: false,
  }, valid.count), /\[0, 1\]/);
});
