import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

function importedUvSeamGroupCount(positions: Float32Array, uvs: Float32Array): number {
  const byPosition = new Map<string, number[]>();
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const offset = vertex * 3;
    const key = positions[offset] + ',' + positions[offset + 1] + ',' + positions[offset + 2];
    const group = byPosition.get(key);
    if (group) group.push(vertex);
    else byPosition.set(key, [vertex]);
  }
  let seamGroups = 0;
  for (const group of byPosition.values()) {
    if (group.length < 2) continue;
    const firstU = uvs[group[0]! * 2]!;
    if (group.some((vertex) => Math.abs(uvs[vertex * 2]! - firstU) > 0.4)) seamGroups += 1;
  }
  return seamGroups;
}

test('real GLB multi-primitive material boundaries keep independent LOD sets and imported UV seams', () => {
  const glb = buildMultiMaterialPrimitiveGlb();
  const parsed = parseGLB(glb);
  const loaded = parseAnimatedSceneGLB(glb);
  const document = parsed.json as { textures?: unknown[] };
  const descriptors = resolveGltfMaterialDescriptors(parsed.json, document.textures?.length ?? 0);
  assert.equal(loaded.animations.length, 0);
  assert.equal(loaded.primitives.length, 2);
  assert.equal(loaded.materials.length, 2);
  assert.equal(loaded.scene.meshInstances.length, 2);
  assert.equal(loaded.scene.meshInstances[0]!.meshIndex, 0);
  assert.equal(loaded.scene.meshInstances[1]!.meshIndex, 0);

  const primitiveLods = loaded.primitives.map((primitive) => {
    assert.equal(primitive.meshIndex, 0);
    assert.equal(primitive.materialIndex, primitive.primitiveIndex);
    const material = descriptors.materials[primitive.materialIndex!]!;
    assert.equal(material.sourceIndex, primitive.materialIndex);
    assert.equal(material.parameters.alphaMode, 'OPAQUE');
    assert.equal(importedUvSeamGroupCount(
      primitive.positions,
      Float32Array.from(primitive.attributes.TEXCOORD_0!.values),
    ), 12, 'loader must retain the duplicated UV chart boundary');

    const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
    const eligibility = assessViewerAttributeAwareLodEligibility({
      primitive,
      material,
      isStatic: true,
      hasAnimation: false,
      hasSkin: false,
      morphTargetCount: 0,
      sourceAttributesAreStable: true,
      requestedTargets: [180, 120, 60],
      instanceCount: loaded.scene.meshInstances.length,
    });
    assert.equal(eligibility.eligible, true, eligibility.reasons.join(', '));
    const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [180, 120, 60] });
    assert.equal(prepared.status, 'prepared');
    assert.ok(prepared.levels.length >= 3);
    assert.ok(prepared.levels.every((level) =>
      importedUvSeamGroupCount(level.positions, level.attributes.TEXCOORD_0!) === 12,
    ), 'each simplified level must preserve all imported chart seam groups');
    return { primitive, materialIndex: material.sourceIndex, prepared };
  });

  assert.notStrictEqual(primitiveLods[0]!.primitive, primitiveLods[1]!.primitive);
  assert.notStrictEqual(primitiveLods[0]!.prepared, primitiveLods[1]!.prepared);
  assert.equal(primitiveLods[0]!.materialIndex, 0);
  assert.equal(primitiveLods[1]!.materialIndex, 1);
  assert.deepEqual(
    primitiveLods[0]!.prepared.levels.map((level) => level.triangleCount),
    primitiveLods[1]!.prepared.levels.map((level) => level.triangleCount),
    'identical source primitives simplify deterministically but remain separately associated with their own materials',
  );
});
