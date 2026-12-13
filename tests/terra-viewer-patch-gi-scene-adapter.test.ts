import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  prepareViewerPatchGiScene,
  VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS,
  ViewerPatchGiSceneAdapterError,
} from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import { evaluateTerraDirectionalPatchLightCpu } from '../src/terra/gi/patch/patch-directional-light.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

function scene(): StaticSceneGLB {
  return parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
}

function withMaterials(source: StaticSceneGLB, materials = source.materials): StaticSceneGLB {
  return { scene: source.scene, primitives: source.primitives, materials };
}

test('extracts selected-scene OPAQUE world triangles and triangle surface patches', () => {
  const result = prepareViewerPatchGiScene(scene());
  assert.equal(result.sourceTriangleCount, 14);
  assert.equal(result.blockerTriangles.length, 14);
  assert.equal(result.sampledPatchCount, 14);
  assert.equal(result.opaquePrimitiveInstanceCount, 2);
  assert.equal(result.skippedNonOpaquePrimitiveInstanceCount, 0);
  assert.equal(result.patchSampling, 'all-triangles');
  assert.equal(result.directRadianceSource, 'none');
  assert.ok(result.patches.every(patch => patch.radiance.every(value => value === 0)));
  assert.ok(Math.abs(result.blockerTriangles[2]!.a[0] - 9.5) < 1e-6);
  assert.ok(Math.abs(result.blockerTriangles[2]!.a[1] - 9.5) < 1e-6);
  assert.equal(result.patches[0]!.normal[1], 1);
  assert.equal(result.patches[0]!.albedo[0], Math.fround(0.72));
});

test('uses only mesh instances in the supplied selected scene', () => {
  const input = scene();
  const selectedOnly = {
    ...input,
    scene: { ...input.scene, meshInstances: [input.scene.meshInstances[0]!] },
  };
  const result = prepareViewerPatchGiScene(selectedOnly);
  assert.equal(result.sourceTriangleCount, 2);
  assert.equal(result.opaquePrimitiveInstanceCount, 1);
  assert.ok(result.blockerTriangles.every(triangle =>
    triangle.a[0] >= -12 && triangle.a[0] <= 12 && triangle.a[1] === 0));
});

test('applies transformed instance world matrices before blocker and patch construction', () => {
  const input = scene();
  const cubeNode = input.scene.meshInstances[1]!.node;
  cubeNode.setLocalMatrix(new Float32Array([
    0, 2, 0, 0,
    -3, 0, 0, 0,
    0, 0, 0.5, 0,
    2, 3, 4, 1,
  ]));
  const result = prepareViewerPatchGiScene(input);
  const triangle = result.blockerTriangles[2]!;
  assert.deepEqual([...triangle.a], [3.5, 2, 3.75]);
  assert.deepEqual([...triangle.b], [0.5, 4, 3.75]);
  assert.deepEqual([...triangle.c], [3.5, 4, 3.75]);
  const normal = result.patches[2]!.normal;
  assert.deepEqual([...normal], [0, 0, -1]);
});

test('mirrored and rotated glTF instances preserve raster-facing patch normals and lighting', () => {
  const input = scene();
  const selected = { ...input, scene: { ...input.scene, meshInstances: [input.scene.meshInstances[0]!] } };
  const options = { directLight: { kind: 'directional' as const, light: {
    directionToLight: [0, 1, 0] as const, irradiance: [4, 3, 2] as const,
  } } };
  const original = prepareViewerPatchGiScene(selected, options);
  const node = selected.scene.meshInstances[0]!.node;
  // Reflection plus a quarter turn about Y; the visible +Y face is unchanged.
  node.setLocalMatrix(new Float32Array([0,0,1,0, 0,1,0,0, 1,0,0,0, 0,0,0,1]));
  const reflected = prepareViewerPatchGiScene(selected, options);
  assert.equal(reflected.patches.length, original.patches.length);
  assert.equal(reflected.blockerTriangles.length, original.blockerTriangles.length);
  for (let i = 0; i < original.patches.length; i++) {
    assert.deepEqual(reflected.patches[i]!.normal.map(v => v + 0), original.patches[i]!.normal.map(v => v + 0));
    assert.deepEqual(reflected.patches[i]!.radiance, original.patches[i]!.radiance);
    assert.equal(reflected.patches[i]!.area, original.patches[i]!.area);
    const before = original.blockerTriangles[i]!, after = reflected.blockerTriangles[i]!;
    for (const corner of ['a','b','c'] as const) {
      const [x,y,z] = before[corner];
      assert.deepEqual(after[corner].map(v => v + 0), [z,y,x].map(v => v + 0));
    }
  }
});

test('directional blocker visibility is independent of blocker winding', () => {
  const patch = prepareViewerPatchGiScene(scene()).patches[0]!;
  const [x,y,z] = patch.center;
  const a:[number,number,number] = [x-2,y+1,z-2], b:[number,number,number] = [x+2,y+1,z-2], c:[number,number,number] = [x,y+1,z+2];
  const light = { directionToLight:[0,1,0] as const, irradiance:[4,3,2] as const };
  assert.ok(evaluateTerraDirectionalPatchLightCpu([patch], [], light)[0]! > 0);
  assert.equal(evaluateTerraDirectionalPatchLightCpu([patch], [{a,b,c}], light)[0], 0);
  assert.equal(evaluateTerraDirectionalPatchLightCpu([patch], [{a,b:c,c:b}], light)[0], 0);
});

test('GI rejects singular orientation even when a source triangle has nonzero world area', () => {
  const input = scene();
  const selected = { ...input, scene: { ...input.scene, meshInstances: [input.scene.meshInstances[0]!] } };
  selected.scene.meshInstances[0]!.node.setLocalMatrix(new Float32Array([
    1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,1,
  ]));
  assert.throws(() => prepareViewerPatchGiScene(selected), /invertible normal transform/);
  const badMatrix = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, NaN,0,0,1]);
  const badInstance = { ...selected.scene.meshInstances[0]!, node: { worldMatrix: badMatrix } } as unknown as typeof selected.scene.meshInstances[0];
  assert.throws(() => prepareViewerPatchGiScene({ ...selected, scene: { ...selected.scene, meshInstances:[badInstance] } }), /non-finite/);
  const degenerate = scene();
  const primitive = degenerate.primitives[0]!;
  const sameVertex = new Uint32Array(primitive.indices); sameVertex[1] = sameVertex[0]!;
  assert.throws(() => prepareViewerPatchGiScene({ ...degenerate, primitives:[{ ...primitive, indices:sameVertex }, ...degenerate.primitives.slice(1)] }), /degenerate/);
});

test('skips MASK and BLEND primitive instances instead of treating them as opaque surfaces', () => {
  const input = scene();
  const materials = input.materials.map((material, index) => ({
    ...material,
    alphaMode: index === 1 ? 'BLEND' as const : 'OPAQUE' as const,
  }));
  const result = prepareViewerPatchGiScene(withMaterials(input, materials));
  assert.equal(result.sourceTriangleCount, 2);
  assert.equal(result.blockerTriangles.length, 2);
  assert.equal(result.skippedNonOpaquePrimitiveInstanceCount, 1);
  assert.throws(
    () => prepareViewerPatchGiScene(withMaterials(input, materials.map(material => ({
      ...material,
      alphaMode: 'MASK' as const,
    })))),
    /no supported OPAQUE triangles/,
  );
});

test('patch cap overflow rejects instead of returning a lossy representative sample', () => {
  const input = scene();
  assert.throws(
    () => prepareViewerPatchGiScene(input, { maxPatches: 5 }),
    /exceeds maxPatches; no partial patch set/,
  );
});

test('triangle subdivision preserves total represented area when every patch is retained', () => {
  const input = scene();
  const base = prepareViewerPatchGiScene(input);
  const primitive = input.primitives[0]!;
  const first = [primitive.indices[0]!, primitive.indices[1]!, primitive.indices[2]!] as const;
  const point = (index: number) => [
    primitive.positions[index * 3]!,
    primitive.positions[index * 3 + 1]!,
    primitive.positions[index * 3 + 2]!,
  ];
  const a = point(first[0]), b = point(first[1]), c = point(first[2]);
  const center = [(a[0]! + b[0]! + c[0]!) / 3, (a[1]! + b[1]! + c[1]!) / 3, (a[2]! + b[2]! + c[2]!) / 3];
  const centerIndex = primitive.positions.length / 3;
  const positions = new Float32Array([...primitive.positions, ...center]);
  const indices = new Uint32Array([
    first[0], first[1], centerIndex,
    first[1], first[2], centerIndex,
    first[2], first[0], centerIndex,
    ...primitive.indices.slice(3),
  ]);
  const subdividedScene: StaticSceneGLB = {
    scene: input.scene,
    materials: input.materials,
    primitives: [{ ...primitive, positions, indices }, ...input.primitives.slice(1)],
  };
  const subdivided = prepareViewerPatchGiScene(subdividedScene);
  const area = (patches: readonly { area: number }[]) => patches.reduce((sum, patch) => sum + patch.area, 0);
  assert.equal(base.patches.length, base.sourceTriangleCount);
  assert.equal(subdivided.patches.length, subdivided.sourceTriangleCount);
  assert.equal(subdivided.sourceTriangleCount, base.sourceTriangleCount + 2);
  assert.ok(Math.abs(area(base.patches) - area(subdivided.patches)) < 1e-4);
  assert.throws(() => prepareViewerPatchGiScene(input, { maxPatches: 13 }), /exceeds maxPatches/);
  assert.throws(() => prepareViewerPatchGiScene(subdividedScene, { maxPatches: 13 }), /exceeds maxPatches/);
});

test('direct directional lighting populates outgoing radiance and metallic factor removes diffuse albedo', () => {
  const input = scene();
  const materials = input.materials.map((material, index) => index === 1
    ? { ...material, metallicFactor: 1 }
    : material);
  const result = prepareViewerPatchGiScene(withMaterials(input, materials), {
    directLight: {
      kind: 'directional',
      light: { directionToLight: [0, 1, 0], irradiance: [4, 3, 2] },
    },
  });
  assert.equal(result.directRadianceSource, 'directional-light');
  assert.ok(result.patches.slice(0, 2).some(patch => patch.radiance[0] > 0));
  assert.ok(result.patches.slice(2).every(patch => patch.albedo.every(value => value === 0)));
  assert.ok(result.patches.slice(2).every(patch => patch.radiance.every(value => value === 0)));
});

test('unassigned primitives use the glTF default metallic material with zero diffuse share', () => {
  const input = scene();
  const withoutMaterials = {
    scene: input.scene,
    materials: [],
    primitives: input.primitives.map(primitive => ({ ...primitive, materialIndex: undefined })),
  };
  const result = prepareViewerPatchGiScene(withoutMaterials, {
    directLight: {
      kind: 'directional',
      light: { directionToLight: [0, 1, 0], irradiance: [10, 10, 10] },
    },
  });
  assert.ok(result.patches.every(patch => patch.albedo.every(value => value === 0)));
  assert.ok(result.patches.every(patch => patch.radiance.every(value => value === 0)));
});

test('point light populates direct radiance using the complete blocker set', () => {
  const result = prepareViewerPatchGiScene(scene(), {
    directLight: { kind: 'point', light: { position: [0, 10, -5], intensity: [20, 20, 20] } },
  });
  assert.equal(result.directRadianceSource, 'point-light');
  assert.equal(result.directLightCount, 1);
  assert.ok(result.patches.some(patch => patch.radiance.some(value => value > 0)));
});

test('bounded point and directional sources sum linear outgoing radiance before the bounce', () => {
  const input = scene();
  const point = { kind: 'point' as const, light: { position: [0, 10, -5] as const, intensity: [20, 20, 20] as const } };
  const directional = { kind: 'directional' as const, light: { directionToLight: [0, 1, 0] as const, irradiance: [3, 2, 1] as const } };
  const base = prepareViewerPatchGiScene(input);
  const pointOnly = prepareViewerPatchGiScene(input, { directLight: point });
  const directionalOnly = prepareViewerPatchGiScene(input, { directLight: directional });
  const mixed = prepareViewerPatchGiScene(input, { directLights: [point, directional] });
  assert.equal(mixed.directRadianceSource, 'mixed-lights');
  assert.equal(mixed.directLightCount, 2);
  for (let patch = 0; patch < mixed.patches.length; patch += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const expected = Math.fround(
        base.patches[patch]!.radiance[channel]! +
        (pointOnly.patches[patch]!.radiance[channel]! - base.patches[patch]!.radiance[channel]!) +
        (directionalOnly.patches[patch]!.radiance[channel]! - base.patches[patch]!.radiance[channel]!),
      );
      assert.ok(Math.abs(mixed.patches[patch]!.radiance[channel]! - expected) < 2e-5);
    }
  }
  assert.ok(mixed.patches.some((patch, index) =>
    patch.radiance.some((value, channel) => value > pointOnly.patches[index]!.radiance[channel]!),
  ));
});

test('direct-light list is bounded, dense, unambiguous and summed radiance overflow fails closed', () => {
  const point = { kind: 'point' as const, light: { position: [0, 10, -5] as const, intensity: [1, 1, 1] as const } };
  const atLimit = prepareViewerPatchGiScene(scene(), {
    directLights: Array.from({ length: VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS }, () => point),
  });
  assert.equal(atLimit.directLightCount, VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS);
  assert.throws(() => prepareViewerPatchGiScene(scene(), {
    directLights: Array.from({ length: VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS + 1 }, () => point),
  }), /at most/);
  assert.throws(() => prepareViewerPatchGiScene(scene(), { directLights: [point, , point] }), /dense/);
  assert.throws(() => prepareViewerPatchGiScene(scene(), { directLights: [point], directLight: point }), /not both/);

  const emissive = scene();
  emissive.materials[0] = {
    ...emissive.materials[0]!,
    emissiveFactor: new Float32Array([1, 1, 1]),
    emissiveStrength: 10_000,
  };
  assert.throws(() => prepareViewerPatchGiScene(emissive, {
    directLights: [{ kind: 'directional', light: { directionToLight: [0, 1, 0], irradiance: [1, 1, 1] } }],
  }), /summed direct\/emissive outgoing radiance exceeds/);
});

test('bounded caps and unsupported geometry fail before returning partial blockers', () => {
  const input = scene();
  assert.throws(
    () => prepareViewerPatchGiScene(input, { maxBlockerTriangles: 3 }),
    (error: unknown) => error instanceof ViewerPatchGiSceneAdapterError &&
      /no partial blocker set/.test(error.message),
  );
  assert.throws(() => prepareViewerPatchGiScene(input, { maxMeshInstances: 1 }), /maxMeshInstances/);
  assert.throws(() => prepareViewerPatchGiScene(input, { maxSourcePrimitives: 1 }), /maxSourcePrimitives/);
  assert.throws(() => prepareViewerPatchGiScene(input, { maxPatches: 129 }), /maxPatches/);
});

test('textured OPAQUE materials and non-affine transforms fail closed', () => {
  const input = scene();
  const textured = input.materials.map((material, index) => index === 0
    ? {
      ...material,
      textureInfos: {
        baseColor: { index: 0 }, metallicRoughness: null, normal: null, occlusion: null, emissive: null,
      },
    }
    : material);
  assert.throws(() => prepareViewerPatchGiScene(withMaterials(input, textured)), /textured materials are unsupported/);

  const projective = scene();
  const matrix = projective.scene.meshInstances[0]!.node.localMatrix;
  matrix[3] = 0.1;
  projective.scene.meshInstances[0]!.node.setLocalMatrix(matrix);
  assert.throws(() => prepareViewerPatchGiScene(projective), /must be affine/);
});

test('OPAQUE COLOR_0 and double-sided semantics fail closed', () => {
  const colorScene = scene();
  const colorInput = {
    ...colorScene,
    primitives: colorScene.primitives.map((primitive, index) => index === 0 ? {
      ...primitive,
      attributes: {
        ...primitive.attributes,
        COLOR_0: {
          values: new Float64Array([1, 1, 1, 1]),
          count: 1,
          componentsPerElement: 4,
          componentType: 5126,
          normalized: false,
        },
      },
    } : primitive),
  };
  assert.throws(() => prepareViewerPatchGiScene(colorInput), /COLOR_0 is unsupported/);

  const doubleSided = scene();
  assert.throws(
    () => prepareViewerPatchGiScene(withMaterials(doubleSided, [
      { ...doubleSided.materials[0]!, doubleSided: true },
      doubleSided.materials[1]!,
    ])),
    /double-sided OPAQUE materials are unsupported/,
  );

});

test('out-of-range triangle indices and coordinates fail closed', () => {
  const badIndex = scene();
  badIndex.primitives[0]!.indices[0] = 10_000;
  assert.throws(() => prepareViewerPatchGiScene(badIndex), /missing vertex/);

  const far = scene();
  const cubeMatrix = far.scene.meshInstances[1]!.node.localMatrix;
  cubeMatrix[12] = 20_000;
  far.scene.meshInstances[1]!.node.setLocalMatrix(cubeMatrix);
  assert.throws(() => prepareViewerPatchGiScene(far), /outside the GI solver range/);
});
