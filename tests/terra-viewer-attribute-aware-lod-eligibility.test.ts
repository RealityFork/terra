import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveGltfMaterialDescriptors, type GltfMaterialDescriptor } from '../src/terra/gltf/materials/gltf-materials.ts';
import type { StaticAttribute, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  assessViewerAttributeAwareLodEligibility,
  VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS,
  type ViewerAttributeAwareLodCandidate,
  type ViewerAttributeAwareLodSkipReason,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

function makePrimitive(): StaticPrimitive {
  const fixture = createAttributeAwareLodFixture(8);
  const source = fixture.input;
  const vertexCount = source.positions.length / 3;
  const attribute = (values: Float32Array, componentsPerElement: number): StaticAttribute => ({
    values: new Float64Array(values),
    count: vertexCount,
    componentsPerElement,
    componentType: 5126,
    normalized: false,
  });
  return {
    meshIndex: 0,
    primitiveIndex: 0,
    mode: 4,
    positions: source.positions,
    normals: source.attributes.NORMAL!,
    indices: source.indices,
    attributes: {
      POSITION: attribute(source.positions, 3),
      NORMAL: attribute(source.attributes.NORMAL!, 3),
      TEXCOORD_0: attribute(source.attributes.TEXCOORD_0!, 2),
      COLOR_0: attribute(source.attributes.COLOR_0!, 4),
    },
  };
}
function candidate(overrides: Partial<ViewerAttributeAwareLodCandidate> = {}): ViewerAttributeAwareLodCandidate {
  return {
    primitive: makePrimitive(),
    material: null,
    isStatic: true,
    hasAnimation: false,
    hasSkin: false,
    morphTargetCount: 0,
    sourceAttributesAreStable: true,
    requestedTargets: [80, 48, 24],
    instanceCount: 2,
    ...overrides,
  };
}
function reasons(value: ViewerAttributeAwareLodCandidate): readonly ViewerAttributeAwareLodSkipReason[] {
  return assessViewerAttributeAwareLodEligibility(value).reasons;
}
function material(document: unknown): GltfMaterialDescriptor {
  return resolveGltfMaterialDescriptors(document as never, 1).materials[0]!;
}

test('admits opaque static triangle primitives and reports required viewer fallbacks', () => {
  const result = assessViewerAttributeAwareLodEligibility(candidate());
  assert.equal(result.eligible, true);
  assert.deepEqual(result.reasons, []);
  assert.equal(result.integration.selection, 'per-instance-current-model-view');
  assert.equal(result.integration.nearPlane, 'force-source-level');
  assert.equal(result.integration.picking, 'source-geometry');
  assert.equal(result.integration.clusteredDraw, 'source-draw-fallback');
  assert.equal(result.integration.textureErrorBound, 'not-provided');
  assert.ok(result.warnings.some((warning) => /no texture, color, normal, or screen-space bound/.test(warning)));
  assert.equal(result.limits.maxVertices, 32_768);
  assert.equal(result.limits.maxTriangles, 65_536);
});

test('AO-only effective UV1 admits missing UV0 only under the explicit capability', () => {
  const source = makePrimitive();
  const { TEXCOORD_0: uv0, ...attributes } = source.attributes;
  const primitive = { ...source, materialIndex: 0, attributes: { ...attributes, TEXCOORD_1: uv0! } };
  const resolve = (occlusionTexture: Record<string, unknown>) => resolveGltfMaterialDescriptors({
    extensionsUsed: ['KHR_texture_transform'], materials: [{ occlusionTexture }],
  }, 1, { textureTransformHandling: 'external' }).materials[0]!;
  const core = resolve({ index: 0, texCoord: 1 });
  const override = resolve({ index: 0, texCoord: 0, extensions: { KHR_texture_transform: { texCoord: 1 } } });
  for (const descriptor of [core, override]) {
    const options = candidate({ primitive, material: descriptor, allowBaseOcclusionUv1: true });
    assert.equal(assessViewerAttributeAwareLodEligibility(options).eligible, true);
    assert.ok(reasons({ ...options, allowBaseOcclusionUv1: undefined }).includes('invalid-material'));
    const missing = { ...primitive, attributes: { ...attributes } };
    assert.ok(reasons({ ...options, primitive: missing }).includes('textured-material-without-texcoord1'));
    const mixed = { ...descriptor, textures: { ...descriptor.textures,
      baseColor: { index: 0, texCoord: 0, colorSpace: 'srgb' as const } } };
    assert.ok(reasons({ ...options, material: mixed }).includes('textured-material-without-texcoord0'));
    const baseOnly = { ...descriptor, textures: { ...descriptor.textures, occlusion: null,
      baseColor: { index: 0, texCoord: 1, colorSpace: 'srgb' as const } } };
    assert.equal(assessViewerAttributeAwareLodEligibility({ ...options, material: baseOnly }).eligible, true);
  }
  const actualUv0 = resolve({ index: 0, texCoord: 1, extensions: { KHR_texture_transform: { texCoord: 0 } } });
  assert.ok(reasons(candidate({ primitive, material: actualUv0, allowBaseOcclusionUv1: true })).includes('textured-material-without-texcoord0'));
});

test('base-color-only effective UV1 without UV0 is limited to explicit capability and one texture', () => {
  const source = makePrimitive();
  const { TEXCOORD_0: uv0, ...attributes } = source.attributes;
  const primitive = { ...source, materialIndex: 0, attributes: { ...attributes, TEXCOORD_1: uv0! } };
  const resolve = (baseColorTexture: Record<string, unknown>) => resolveGltfMaterialDescriptors({
    extensionsUsed: ['KHR_texture_transform'], materials: [{ pbrMetallicRoughness: { baseColorTexture } }],
  }, 1, { textureTransformHandling: 'external' }).materials[0]!;
  const core = resolve({ index: 0, texCoord: 1 });
  const override = resolve({ index: 0, texCoord: 0, extensions: { KHR_texture_transform: { texCoord: 1 } } });
  for (const descriptor of [core, override]) {
    const options = candidate({ primitive, material: descriptor, allowBaseOcclusionUv1: true });
    assert.equal(assessViewerAttributeAwareLodEligibility(options).eligible, true);
    assert.ok(reasons({ ...options, allowBaseOcclusionUv1: undefined }).includes('invalid-material'));
    assert.ok(reasons({ ...options, primitive: { ...primitive, attributes } }).includes('textured-material-without-texcoord1'));
    for (const [slot, extra] of [
      ['metallicRoughness', { index: 0, texCoord: 0, colorSpace: 'linear' }],
      ['normal', { index: 0, texCoord: 0, colorSpace: 'linear', scale: 1 }],
      ['occlusion', { index: 0, texCoord: 1, colorSpace: 'linear', strength: 1 }],
      ['emissive', { index: 0, texCoord: 0, colorSpace: 'srgb' }],
    ] as const) {
      const mixed = { ...descriptor, textures: { ...descriptor.textures, [slot]: extra } };
      assert.ok(reasons({ ...options, material: mixed }).includes('textured-material-without-texcoord0'), slot);
    }
  }
  const effectiveUv0 = resolve({ index: 0, texCoord: 1, extensions: { KHR_texture_transform: { texCoord: 0 } } });
  assert.ok(reasons(candidate({ primitive, material: effectiveUv0, allowBaseOcclusionUv1: true })).includes('textured-material-without-texcoord0'));
});

test('allows ordinary UV textures with an explicit geometry-only error warning', () => {
  const primitive = makePrimitive();
  const descriptor = material({
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
  });
  const result = assessViewerAttributeAwareLodEligibility(candidate({
    primitive: { ...primitive, materialIndex: 0 },
    material: descriptor,
  }));
  assert.equal(result.eligible, true);
  assert.ok(result.warnings.some((warning) => /texture sampling changes have no error bound/.test(warning)));
  const badTexCoord = {
    ...descriptor,
    textures: {
      ...descriptor.textures,
      baseColor: { ...descriptor.textures.baseColor!, texCoord: 1 },
    },
  } as GltfMaterialDescriptor;
  assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 0 }, material: badTexCoord })).includes('invalid-material'));
  for (const slot of ['normal', 'occlusion'] as const) {
    const uv1 = { ...descriptor, textures: { ...descriptor.textures,
      [slot]: { index: 0, texCoord: 1, colorSpace: 'linear', scale: 1, strength: 1 },
    } } as GltfMaterialDescriptor;
    assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 0 }, material: uv1 })).includes('invalid-material'));
  }
});

test('rejects alpha mask/blend and requires TEXCOORD_0 plus tangents for normal maps', () => {
  const primitive = makePrimitive();
  const mask = material({ materials: [{ alphaMode: 'MASK' }] });
  const blend = material({ materials: [{ alphaMode: 'BLEND' }] });
  const normal = material({ materials: [{ normalTexture: { index: 0 } }] });
  assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 0 }, material: mask })).includes('non-opaque-material'));
  assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 0 }, material: blend })).includes('non-opaque-material'));
  assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 0 }, material: normal })).includes('normal-map-requires-tangent'));

  const textured = material({ materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }] });
  const noUv = { ...primitive, attributes: { ...primitive.attributes } };
  delete noUv.attributes.TEXCOORD_0;
  const missingUvReasons = reasons(candidate({ primitive: { ...noUv, materialIndex: 0 }, material: textured }));
  assert.ok(missingUvReasons.includes('textured-material-without-texcoord0'));
});

test('rejects dynamic features, mutable source, invalid target counts, and excessive instances', () => {
  assert.ok(reasons(candidate({ isStatic: false })).includes('not-static'));
  assert.ok(reasons(candidate({ hasAnimation: true })).includes('animated'));
  assert.ok(reasons(candidate({ hasSkin: true })).includes('skinned'));
  assert.ok(reasons(candidate({ morphTargetCount: 1 })).includes('morph-targets'));
  const noNormals = makePrimitive();
  delete noNormals.attributes.NORMAL;
  assert.ok(reasons(candidate({ primitive: { ...noNormals, normals: null } })).includes('missing-normal'));
  assert.ok(reasons(candidate({ sourceAttributesAreStable: false })).includes('unstable-source-attributes'));
  assert.ok(reasons(candidate({ requestedTargets: Array(VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxReducedLevels + 1).fill(20) })).includes('lod-target-count-invalid'));
  assert.ok(reasons(candidate({ requestedTargets: [100000] })).includes('lod-target-count-invalid'));
  assert.ok(reasons(candidate({ instanceCount: VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxInstances + 1 })).includes('instance-count-invalid'));
});

test('rejects unsupported or malformed source attributes, topology, mode, and size', () => {
  const primitive = makePrimitive();
  const custom = reasons(candidate({
    primitive: { ...primitive, attributes: { ...primitive.attributes, _CUSTOM: primitive.attributes.NORMAL! } },
  }));
  assert.ok(custom.includes('unsupported-attribute'));
  const badUv = reasons(candidate({
    primitive: {
      ...primitive,
      attributes: {
        ...primitive.attributes,
        TEXCOORD_0: { ...primitive.attributes.TEXCOORD_0!, componentsPerElement: 3, values: new Float64Array(primitive.positions.length) },
      },
    },
  }));
  assert.ok(badUv.includes('malformed-attribute'));
  const mismatchedNormal = primitive.normals!.slice();
  mismatchedNormal[0] = mismatchedNormal[0]! * 0.5;
  assert.ok(reasons(candidate({ primitive: { ...primitive, normals: mismatchedNormal } })).includes('malformed-attribute'));
  assert.ok(reasons(candidate({ primitive: { ...primitive, mode: 1 as 4 } })).includes('non-triangle-mode'));
  assert.ok(reasons(candidate({ primitive: { ...primitive, indices: new Uint32Array([0, 1]) } })).includes('malformed-geometry'));

  const oversized = {
    ...primitive,
    positions: new Float32Array((VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxVertices + 1) * 3),
    indices: new Uint32Array([0, 1, 2]),
    normals: null,
    attributes: {},
  } as unknown as StaticPrimitive;
  assert.ok(reasons(candidate({ primitive: oversized })).includes('geometry-limit-exceeded'));
});

test('admits an OPAQUE normal map only with valid tangent frames and UV0', () => {
  const source = makePrimitive();
  const tangentValues = new Float64Array(source.positions.length / 3 * 4);
  const normalValues = source.attributes.NORMAL!.values;
  for (let vertex = 0; vertex < source.positions.length / 3; vertex += 1) {
    const nx = normalValues[vertex * 3]!;
    const nz = normalValues[vertex * 3 + 2]!;
    const tangentLength = Math.hypot(nx, nz);
    tangentValues[vertex * 4] = nz / tangentLength;
    tangentValues[vertex * 4 + 1] = 0;
    tangentValues[vertex * 4 + 2] = -nx / tangentLength;
    tangentValues[vertex * 4 + 3] = 1;
  }
  const primitive: StaticPrimitive = {
    ...source,
    materialIndex: 0,
    attributes: {
      ...source.attributes,
      TANGENT: {
        values: tangentValues,
        count: source.positions.length / 3,
        componentsPerElement: 4,
        componentType: 5126,
        normalized: false,
      },
    },
  };
  const normalMap = material({ materials: [{ normalTexture: { index: 0 } }] });
  const eligible = assessViewerAttributeAwareLodEligibility(candidate({ primitive, material: normalMap }));
  assert.equal(eligible.eligible, true, eligible.reasons.join(', '));
  assert.ok(eligible.warnings.some((warning) => /normal-map appearance has no error bound/.test(warning)));

  const badHandedness: StaticPrimitive = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TANGENT: { ...primitive.attributes.TANGENT!, values: primitive.attributes.TANGENT!.values.slice() },
    },
  };
  badHandedness.attributes.TANGENT!.values[3] = 0.25;
  assert.ok(reasons(candidate({ primitive: badHandedness, material: normalMap })).includes('malformed-attribute'));

  const nonOrthogonal: StaticPrimitive = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TANGENT: { ...primitive.attributes.TANGENT!, values: primitive.attributes.TANGENT!.values.slice() },
    },
  };
  nonOrthogonal.attributes.TANGENT!.values[0] = 0.5;
  nonOrthogonal.attributes.TANGENT!.values[2] = Math.sqrt(0.75);
  assert.ok(reasons(candidate({ primitive: nonOrthogonal, material: normalMap })).includes('malformed-attribute'));
});

test('requires a material descriptor matching the primitive assignment', () => {
  const primitive = makePrimitive();
  const descriptor = material({ materials: [{ alphaMode: 'OPAQUE' }] });
  assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 1 }, material: descriptor })).includes('material-index-mismatch'));
  assert.ok(reasons(candidate({ primitive: { ...primitive, materialIndex: 0 }, material: null })).includes('material-index-mismatch'));
});
