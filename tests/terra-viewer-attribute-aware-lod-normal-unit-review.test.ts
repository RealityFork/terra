import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import type { StaticAttribute, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { simplifyAttributeAwareMesh } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import {
  assessViewerAttributeAwareLodEligibility,
  type ViewerAttributeAwareLodCandidate,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';

function makePrimitive(normalScale: number): StaticPrimitive {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const normals = new Float32Array([0, 0, normalScale, 0, 0, normalScale, 0, 0, normalScale]);
  const texcoords = new Float64Array([0, 0, 1, 0, 0, 1]);
  const tangentValues = new Float64Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
  const attribute = (values: Float32Array | Float64Array, componentsPerElement: number): StaticAttribute => ({
    values: values instanceof Float64Array ? values : new Float64Array(values),
    count: 3,
    componentsPerElement,
    componentType: 5126,
    normalized: false,
  });
  return {
    meshIndex: 0,
    primitiveIndex: 0,
    mode: 4,
    positions,
    normals,
    indices: new Uint32Array([0, 1, 2]),
    attributes: {
      POSITION: attribute(positions, 3),
      NORMAL: attribute(normals, 3),
      TEXCOORD_0: attribute(texcoords, 2),
      TANGENT: attribute(tangentValues, 4),
    },
  };
}

function candidate(primitive: StaticPrimitive): ViewerAttributeAwareLodCandidate {
  const material = resolveGltfMaterialDescriptors({
    materials: [{ alphaMode: 'OPAQUE', normalTexture: { index: 0 } }],
  } as never, 1).materials[0]!;
  return {
    primitive,
    material,
    isStatic: true,
    hasAnimation: false,
    hasSkin: false,
    morphTargetCount: 0,
    sourceAttributesAreStable: true,
    requestedTargets: [1],
    instanceCount: 1,
  };
}

test('normal-map LOD eligibility rejects a non-unit glTF NORMAL despite a valid tangent frame', () => {
  const primitive = makePrimitive(0.5);
  const result = assessViewerAttributeAwareLodEligibility(candidate(primitive));
  assert.equal(result.eligible, false,
    'NORMAL is specified as normalized XYZ; a valid unit tangent and zero dot product do not make a scaled normal eligible');
  assert.ok(result.reasons.includes('malformed-attribute'));
});

test('the GLB adapter rejects non-unit normals before the simplifier consumes them', () => {
  assert.throws(
    () => adaptStaticPrimitiveForAttributeAwareLod(makePrimitive(0.5)),
    /NORMAL.*unit|normalized/i,
  );
});

test('the low-level simplifier also fails closed on non-unit normal input', () => {
  const primitive = makePrimitive(0.5);
  assert.throws(
    () => simplifyAttributeAwareMesh({
      positions: primitive.positions,
      indices: primitive.indices,
      attributes: {
        NORMAL: new Float32Array(primitive.normals!),
        TEXCOORD_0: new Float32Array(primitive.attributes.TEXCOORD_0!.values),
        TANGENT: new Float32Array(primitive.attributes.TANGENT!.values),
      },
    }, { targetTriangleCount: 1 }),
    /NORMAL.*unit|normalized/i,
  );
});
