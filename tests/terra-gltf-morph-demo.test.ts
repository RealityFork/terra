import assert from 'node:assert/strict';
import test from 'node:test';
import { morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { buildMorphAnimationDemoGLB, prepareMorphDemoFixture } from './support/terra/fixtures/gltf-morph-demo.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB, StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';

function rewriteGlb(glb: Uint8Array, mutate: (document: Record<string, any>) => void): Uint8Array {
  const parsed = parseGLB(glb);
  if (parsed.bin === undefined) throw new Error('expected BIN chunk');
  mutate(parsed.json as Record<string, any>);
  const json = new TextEncoder().encode(JSON.stringify(parsed.json));
  const jsonLength = (json.byteLength + 3) & ~3;
  const binLength = (parsed.bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(totalLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(parsed.bin, binHeader + 8);
  return result;
}

test('generated morph GLB parses and prepares indexed geometry plus a weights channel', () => {
  const glb = buildMorphAnimationDemoGLB();
  assert.ok(glb.byteLength > 100);
  const fixture = prepareMorphDemoFixture(glb);
  assert.equal(fixture.preparedPrimitive.vertexCount, 9);
  assert.equal(fixture.indexCount, 24);
  assert.equal(fixture.indexFormat, 'uint16');
  assert.equal(fixture.weightAnimation.targetCount, 2);
  assert.equal(fixture.weightAnimation.duration, 2);
  assert.deepEqual([...fixture.preparedPrimitive.initialWeights], [-0.5, 0.25]);
  assert.deepEqual([...fixture.weightAnimation.sample(0)], [-0.5, 0.25]);
  assert.deepEqual([...fixture.weightAnimation.sample(1)], [1, 1]);
  assert.deepEqual([...fixture.weightAnimation.sample(2)], [-0.25, Math.fround(0.7)]);
  assert.deepEqual([...fixture.weightAnimation.sample(9)], [-0.25, Math.fround(0.7)]);
});

test('viewer-only external morph parsing preserves reject-by-default static imports', () => {
  const glb = buildMorphAnimationDemoGLB();
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  assert.throws(() => parseStaticGLB(glb, { sceneHandling: 'external', animationHandling: 'external' }), StaticMeshError);
  assert.throws(() => importGltfScene(parsed.json), /morph targets/);
  const staticData = parseStaticGLB(glb, {
    sceneHandling: 'external', animationHandling: 'external', morphHandling: 'external',
  });
  const scene = importGltfScene(parsed.json, undefined, { morphHandling: 'external' });
  assert.equal(staticData.primitives.length, 1);
  assert.equal(staticData.primitives[0]?.attributes.NORMAL?.componentsPerElement, 3);
  assert.equal(scene.meshInstances.length, 1);
  assert.equal(scene.meshInstances[0]?.nodeIndex, 0);
});

test('generated GLB animated weights produce a CPU mesh different from its initial pose', () => {
  const fixture = prepareMorphDemoFixture();
  const attributes = { position: 0, normal: 1, targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }] };
  const initial = morphVertexAttributesCpu(fixture.document, [fixture.binary], attributes, fixture.weightAnimation.sample(0));
  const animated = morphVertexAttributesCpu(fixture.document, [fixture.binary], attributes, fixture.weightAnimation.sample(1));
  let maxPositionChange = 0;
  let maxNormalChange = 0;
  for (let i = 0; i < initial.positions.length; i += 1) {
    maxPositionChange = Math.max(maxPositionChange, Math.abs(initial.positions[i]! - animated.positions[i]!));
  }
  for (let i = 0; i < initial.normals!.length; i += 1) {
    maxNormalChange = Math.max(maxNormalChange, Math.abs(initial.normals![i]! - animated.normals![i]!));
  }
  assert.ok(maxPositionChange > 0.1, `expected visible position deformation, got ${maxPositionChange}`);
  assert.ok(maxNormalChange > 0.01, `expected normal deformation, got ${maxNormalChange}`);
});

test('prepared demo indices all address vertices and form complete triangles', () => {
  const fixture = prepareMorphDemoFixture();
  assert.equal(fixture.indices.length % 3, 0);
  for (const index of fixture.indices) assert.ok(index < fixture.preparedPrimitive.vertexCount);
});

test('reads indices through the selected primitive accessor instead of assuming accessor 2', () => {
  const glb = rewriteGlb(buildMorphAnimationDemoGLB(), (document) => {
    const mesh = document.meshes[0];
    mesh.primitives[0].indices = document.accessors.length;
    document.accessors.push({ ...document.accessors[2] });
  });
  const fixture = prepareMorphDemoFixture(glb);
  assert.equal(fixture.indexCount, 24);
  assert.equal(fixture.indexFormat, 'uint16');
  assert.deepEqual([...fixture.indices], [...prepareMorphDemoFixture().indices]);
});

test('rejects non-indexed and non-TRIANGLES primitives explicitly', () => {
  const noIndices = rewriteGlb(buildMorphAnimationDemoGLB(), (document) => {
    delete document.meshes[0].primitives[0].indices;
  });
  assert.throws(() => prepareMorphDemoFixture(noIndices), /requires an indexed primitive/);

  for (const mode of [0, 1, 2, 3, 5, 6]) {
    const glb = rewriteGlb(buildMorphAnimationDemoGLB(), (document) => {
      document.meshes[0].primitives[0].mode = mode;
    });
    assert.throws(() => prepareMorphDemoFixture(glb), /only supports TRIANGLES/);
  }
});
