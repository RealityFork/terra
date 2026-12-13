import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  packViewerPbrUv1MaterialRows,
  prepareViewerPbrTextureUv1,
  TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
  withTerraViewerPbrTextureUv1,
} from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { bindViewerHiZGltfClustersToDrawItems } from '../src/terra/viewer/geometry/viewer-hiz-draw-bindings.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import {
  createViewerHiZGltfClusterAdapter,
} from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import {
  prepareViewerHiZAttributeAwareLodScene,
  ViewerHiZAttributeAwareLodError,
} from '../src/terra/viewer/geometry/viewer-hiz-attribute-aware-lod.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';
import { buildAttributeAwareLodUv1Glb } from './terra-attribute-aware-lod-uv1-fixture.ts';

function localSphereRadius(positions: Float32Array): number {
  let radius = 0;
  for (let offset = 0; offset < positions.length; offset += 3) {
    radius = Math.max(radius, Math.hypot(positions[offset]!, positions[offset + 1]!, positions[offset + 2]!));
  }
  return radius;
}

function makeSelectionPair(
  loaded: ReturnType<typeof parseAnimatedSceneGLB>,
  lodSet: ReturnType<typeof prepareAttributeAwareLods>,
  primitiveIndex = 0,
) {
  const primitive = loaded.primitives[primitiveIndex]!;
  const selectorSet = adaptAttributeAwareLodSet(lodSet);
  const sphere = { center: [0, 0, 0] as const, radius: localSphereRadius(primitive.positions) };
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 600, nearPlane: 0.1 };
  let pair: { near: ReturnType<PerInstancePositionLodSelector['select']>; far: ReturnType<PerInstancePositionLodSelector['select']> } | undefined;
  for (let tolerance = 0.1; tolerance <= 1000; tolerance *= 1.5) {
    const near = new PerInstancePositionLodSelector().select(
      selectorSet, sphere, loaded.scene.meshInstances[0]!.node.worldMatrix, camera, { pixelTolerance: tolerance },
    );
    const far = new PerInstancePositionLodSelector().select(
      selectorSet, sphere, loaded.scene.meshInstances[1]!.node.worldMatrix, camera, { pixelTolerance: tolerance },
    );
    if (near.selection.levelIndex < far.selection.levelIndex) {
      pair = { near, far };
      break;
    }
  }
  assert.ok(pair, 'actual screen-space selector should produce different near/far LODs for the imported instances');
  return pair;
}

test('per-instance screen-space LOD maps to matching Hi-Z cluster topology and current bounds', () => {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  assert.equal(loaded.primitives.length, 2);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const sources = loaded.primitives;
  const sourceSnapshots = sources.map((source) => ({
    positions: source.positions.slice(),
    indices: source.indices.slice(),
    uv: source.attributes.TEXCOORD_0!.values.slice(),
  }));
  const lodSets = sources.map((source) => prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(source), {
    targetTriangleCounts: [180, 120, 60],
  }));
  const selectedPairs = lodSets.map((lodSet, primitiveIndex) => makeSelectionPair(loaded, lodSet, primitiveIndex));
  const scenes = prepareViewerHiZAttributeAwareLodScene(
    loaded,
    lodSets,
    loaded.scene.meshInstances.flatMap((instance, instanceIndex) => sources.map((_source, sourcePrimitiveArrayIndex) => ({
      nodeIndex: instance.nodeIndex,
      sourcePrimitiveArrayIndex,
      selected: selectedPairs[sourcePrimitiveArrayIndex]![instanceIndex === 0 ? 'near' : 'far'],
    }))),
  );

  assert.equal(scenes.variants.length, 4);
  assert.notEqual(scenes.instanceMeshVariants[0]!.virtualMeshIndex, scenes.instanceMeshVariants[1]!.virtualMeshIndex);
  for (const variant of scenes.variants) {
    const source = sources[variant.sourcePrimitiveArrayIndex]!;
    assert.equal(variant.primitive.materialIndex, source.materialIndex);
    assert.equal(variant.primitive.materialIndex, variant.sourcePrimitiveArrayIndex);
  }
  assert.deepEqual(scenes.variants.map((variant) => variant.levelIndex), [
    selectedPairs[0]!.near.selection.levelIndex, selectedPairs[1]!.near.selection.levelIndex,
    selectedPairs[0]!.far.selection.levelIndex, selectedPairs[1]!.far.selection.levelIndex,
  ]);
  assert.strictEqual(scenes.clusterSceneInput.materials, loaded.materials);

  const clustered = prepareGltfClusterScene(scenes.clusterSceneInput, { maxTrianglesPerCluster: 32 });
  const hizUpdate = createViewerHiZGltfClusterAdapter(clustered).updateWorldBounds();
  assert.equal(hizUpdate.state, 'ready');
  if (hizUpdate.state !== 'ready') return;
  assert.equal(hizUpdate.commands.length, clustered.clusters.length);
  assert.ok(clustered.clusters.length > 0);

  const vertexBufferByPrimitive = new Map(scenes.variants.map((variant) =>
    [variant.primitive, {} as GPUBuffer] as const));
  const modelBindGroup = {} as GPUBindGroup;
  const materialBindGroup = {} as GPUBindGroup;
  const drawItems = scenes.instanceMeshVariants.flatMap((instanceVariant) =>
    scenes.variants.filter((variant) => variant.virtualMeshIndex === instanceVariant.virtualMeshIndex)
      .map((variant) => ({
        primitive: variant.primitive,
        instance: {
          nodeIndex: instanceVariant.nodeIndex,
          visible: true,
          modelBindGroup,
        },
        geometry: { vertexBuffer: vertexBufferByPrimitive.get(variant.primitive)! },
        material: {
          alphaMode: 'OPAQUE' as const,
          materialBindGroup,
          sourceMaterialIndex: variant.primitive.materialIndex,
        },
      })),
  );
  const packedIndexBuffers = new Map(clustered.primitives.map((primitive, index) =>
    [index, {} as GPUBuffer] as const));
  const drawBindings = bindViewerHiZGltfClustersToDrawItems(clustered, hizUpdate, drawItems, packedIndexBuffers);
  assert.equal(drawBindings.state, 'ready');
  if (drawBindings.state !== 'ready') return;
  assert.equal(drawBindings.bindings.length, clustered.clusters.length);
  for (const binding of drawBindings.bindings) {
    assert.strictEqual(binding.vertexBuffer, vertexBufferByPrimitive.get(binding.cluster.primitive));
    assert.strictEqual(binding.indexBuffer, packedIndexBuffers.get(binding.cluster.primitiveClusters.sourcePrimitiveIndex));
    assert.equal(binding.drawItem.material.sourceMaterialIndex, binding.cluster.materialIndex);
  }

  for (const cluster of clustered.clusters) {
    const variant = scenes.variants.find((entry) => entry.primitive === cluster.primitive);
    assert.ok(variant, 'every cluster command must resolve to exactly one selected LOD variant');
    assert.equal(cluster.nodeIndex, scenes.clusterSceneInput.scene.meshInstances[cluster.instanceIndex]!.nodeIndex);
    assert.equal(cluster.primitive.positions, variant.level.positions);
    assert.equal(cluster.primitive.indices, variant.level.indices);
    assert.equal(cluster.materialIndex, variant.primitive.materialIndex);
    assert.ok(cluster.firstIndex + cluster.indexCount <= cluster.primitiveClusters.indices.length);
    for (let index = cluster.firstIndex; index < cluster.firstIndex + cluster.indexCount; index += 1) {
      assert.ok(cluster.primitiveClusters.indices[index]! < variant.level.positions.length / 3);
    }
  }

  for (let index = 0; index < sources.length; index += 1) {
    assert.deepEqual(sources[index]!.positions, sourceSnapshots[index]!.positions);
    assert.deepEqual(sources[index]!.indices, sourceSnapshots[index]!.indices);
    assert.deepEqual(sources[index]!.attributes.TEXCOORD_0!.values, sourceSnapshots[index]!.uv);
  }
});

test('rejects selector results from the wrong LOD metric, incomplete instance maps, and caps before variant allocation', () => {
  const loaded = parseAnimatedSceneGLB(buildSharedAttributeAwareLodGlb());
  const lodSet = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(loaded.primitives[0]!), {
    targetTriangleCounts: [180, 120, 60],
  });
  const selected = makeSelectionPair(loaded, lodSet);
  const selections = [
    { nodeIndex: loaded.scene.meshInstances[0]!.nodeIndex, sourcePrimitiveArrayIndex: 0, selected: selected.near },
    { nodeIndex: loaded.scene.meshInstances[1]!.nodeIndex, sourcePrimitiveArrayIndex: 0, selected: selected.far },
  ];

  const wrongMetric = {
    ...selected.near,
    selection: { ...selected.near.selection, suppliedErrorBound: selected.near.selection.suppliedErrorBound + 1 },
  };
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(
      loaded, [lodSet], [{ ...selections[0]!, selected: wrongMetric }, selections[1]!],
    ),
    (error: unknown) => error instanceof ViewerHiZAttributeAwareLodError && /does not match/.test(error.message),
  );

  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(loaded, [lodSet], selections.slice(0, 1)),
    /missing LOD selection/,
  );
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(loaded, [lodSet], selections, { maxVariantAttributeBytes: 1 }),
    /maxVariantAttributeBytes/,
  );
});

test('shares a virtual mesh only when all source primitives of that instance use the same LOD signature', () => {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  const lodSets = loaded.primitives.map((primitive) => prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
    targetTriangleCounts: [180, 120, 60],
  }));
  const selectedPairs = lodSets.map((lodSet, primitiveIndex) => makeSelectionPair(loaded, lodSet, primitiveIndex));
  const shared = prepareViewerHiZAttributeAwareLodScene(
    loaded,
    lodSets,
    loaded.scene.meshInstances.flatMap((instance) => loaded.primitives.map((_primitive, sourcePrimitiveArrayIndex) => ({
      nodeIndex: instance.nodeIndex,
      sourcePrimitiveArrayIndex,
      selected: selectedPairs[sourcePrimitiveArrayIndex]!.near,
    }))),
  );
  assert.equal(shared.variants.length, 2);
  assert.equal(shared.instanceMeshVariants[0]!.virtualMeshIndex, shared.instanceMeshVariants[1]!.virtualMeshIndex);
});

test('rejects non-opaque and normal-mapped material primitives before building Hi-Z variants', () => {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  const lodSets = loaded.primitives.map((primitive) => prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
    targetTriangleCounts: [180, 120, 60],
  }));
  const selectedPairs = lodSets.map((lodSet, primitiveIndex) => makeSelectionPair(loaded, lodSet, primitiveIndex));
  const selections = loaded.scene.meshInstances.flatMap((instance) => loaded.primitives.map((_primitive, sourcePrimitiveArrayIndex) => ({
    nodeIndex: instance.nodeIndex,
    sourcePrimitiveArrayIndex,
    selected: selectedPairs[sourcePrimitiveArrayIndex]!.near,
  })));

  const blendInput = {
    ...loaded,
    materials: loaded.materials.map((material, index) => index === 1
      ? { ...material, alphaMode: 'BLEND' as const }
      : material),
  };
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(blendInput, lodSets, selections),
    /only supports OPAQUE materials/,
  );

  const normalMapInput = {
    ...loaded,
    materials: loaded.materials.map((material, index) => index === 0
      ? {
          ...material,
          textureInfos: {
            baseColor: null,
            metallicRoughness: null,
            normal: { index: 0, texCoord: 0 },
            occlusion: null,
            emissive: null,
          },
        }
      : material),
  };
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(normalMapInput, lodSets, selections),
    /does not support normal maps/,
  );

  const transformUv1Input = {
    ...loaded,
    materials: loaded.materials.map((material, index) => index === 0
      ? {
          ...material,
          textureInfos: {
            baseColor: {
              index: 0,
              texCoord: 0,
              extensions: { KHR_texture_transform: { texCoord: 1 } },
            },
            metallicRoughness: null,
            normal: null,
            occlusion: null,
            emissive: null,
          },
        }
      : material),
  };
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(transformUv1Input, lodSets, selections),
    /UV1-aware Hi-Z shader supports TEXCOORD_1 only for metallicRoughness\/emissive material slots/,
  );
});

test('unsupported material on an unreferenced mesh does not block the selected static scene', () => {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  const lodSets = loaded.primitives.map((primitive) => prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
    targetTriangleCounts: [180, 120, 60],
  }));
  const selectedPair = makeSelectionPair(loaded, lodSets[0]!);
  const sourcePrimitives = loaded.primitives.map((primitive, index) => index === 1
    ? { ...primitive, meshIndex: 1 }
    : primitive);
  const input = {
    ...loaded,
    primitives: sourcePrimitives,
    materials: loaded.materials.map((material, index) => index === 1
      ? { ...material, alphaMode: 'BLEND' as const }
      : material),
  };
  const scene = prepareViewerHiZAttributeAwareLodScene(
    input,
    lodSets,
    loaded.scene.meshInstances.map((instance, instanceIndex) => ({
      nodeIndex: instance.nodeIndex,
      sourcePrimitiveArrayIndex: 0,
      selected: instanceIndex === 0 ? selectedPair.near : selectedPair.far,
    })),
  );
  assert.equal(scene.variants.length, 2);
  assert.ok(scene.variants.every((variant) => variant.sourcePrimitiveArrayIndex === 0));
  assert.ok(scene.variants.every((variant) => variant.primitive.materialIndex === 0));
});

test('real GLB UV1 seam survives LOD, and Hi-Z variants carry a matched UV1 stream only with composed shader/material bindings', () => {
  const bytes = buildAttributeAwareLodUv1Glb();
  const document = parseGLB(bytes).json as Record<string, any>;
  const loaded = parseAnimatedSceneGLB(bytes, undefined, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const source = loaded.primitives[0]!;
  assert.ok(source.attributes.TEXCOORD_0);
  assert.ok(source.attributes.TEXCOORD_1);

  const positions = source.positions;
  const uv0 = source.attributes.TEXCOORD_0!.values;
  const uv1 = source.attributes.TEXCOORD_1!.values;
  const colors = source.attributes.COLOR_0!.values;
  const positionGroups = new Map<string, number[]>();
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const offset = vertex * 3;
    const key = positions[offset] + ',' + positions[offset + 1] + ',' + positions[offset + 2];
    const group = positionGroups.get(key) ?? [];
    group.push(vertex);
    positionGroups.set(key, group);
  }
  let uv1OnlySeam: readonly [number, number] | undefined;
  for (const group of positionGroups.values()) {
    if (group.length < 2) continue;
    const first = group[0]!;
    for (const other of group.slice(1)) {
      if (uv0[first * 2] === uv0[other * 2] && uv0[first * 2 + 1] === uv0[other * 2 + 1] &&
          colors[first * 4] === colors[other * 4] && colors[first * 4 + 1] === colors[other * 4 + 1] &&
          colors[first * 4 + 2] === colors[other * 4 + 2] &&
          (uv1[first * 2] !== uv1[other * 2] || uv1[first * 2 + 1] !== uv1[other * 2 + 1])) {
        uv1OnlySeam = [first, other];
        break;
      }
    }
    if (uv1OnlySeam) break;
  }
  assert.ok(uv1OnlySeam, 'the real GLB fixture must distinguish the duplicate chart vertices only in UV1');

  const adapted = adaptStaticPrimitiveForAttributeAwareLod(source);
  assert.ok(adapted.attributes.TEXCOORD_1);
  const lodSet = prepareAttributeAwareLods(adapted, { targetTriangleCounts: [180, 120, 60] });
  assert.ok(lodSet.levels.length > 1, 'fixture should produce at least one reduced LOD');
  for (const level of lodSet.levels) {
    const levelUv1 = level.attributes.TEXCOORD_1;
    assert.ok(levelUv1);
    const levelGroups = new Map<string, number[]>();
    for (let vertex = 0; vertex < level.positions.length / 3; vertex += 1) {
      const offset = vertex * 3;
      const key = level.positions[offset] + ',' + level.positions[offset + 1] + ',' + level.positions[offset + 2];
      const group = levelGroups.get(key) ?? [];
      group.push(vertex);
      levelGroups.set(key, group);
    }
    assert.ok([...levelGroups.values()].some((group) => group.length > 1 &&
      group.some((vertex) => levelUv1[vertex * 2] !== levelUv1[group[0]! * 2] ||
        levelUv1[vertex * 2 + 1] !== levelUv1[group[0]! * 2 + 1])),
    'UV1-only seam copies must remain distinct at every prepared level');
  }

  const uvPreparation = prepareViewerPbrTextureUv1(document, loaded.primitives, {
    enabled: true,
    isStatic: true,
    usedMeshIndices: new Set([0]),
  });
  const materialBinding = uvPreparation.materials.get(0)!;
  assert.equal(materialBinding.metallicRoughness?.texCoord, 1,
    'KHR_texture_transform.texCoord overrides core texCoord=0');
  assert.equal(materialBinding.metallicRoughness?.transform.texCoord, 1);
  assert.equal(packViewerPbrUv1MaterialRows(materialBinding)[3], 1);

  const selectorSet = adaptAttributeAwareLodSet(lodSet);
  const pair = makeSelectionPair(loaded, lodSet);
  const selections = loaded.scene.meshInstances.map((instance, index) => ({
    nodeIndex: instance.nodeIndex,
    sourcePrimitiveArrayIndex: 0,
    selected: index === 0 ? pair.near : pair.far,
  }));
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(loaded, [lodSet], selections),
    /TEXCOORD_1 requires a UV1-aware shader and matching separate vertex stream/,
    'the default UV0-only path must fail closed',
  );

  const uv1Shader = withTerraViewerPbrTextureUv1(terraViewerShader);
  assert.match(uv1Shader, /@location\(5\) uv1: vec2<f32>/);
  assert.equal(TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT.attributes?.[0]?.shaderLocation, 5);
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(loaded, [lodSet], selections, {
      uv1AwareShaderSource: uv1Shader,
      uv1MaterialBindings: uvPreparation.materials,
    }),
    /matching location-5 float32x2 vertex-buffer layout/,
    'shader source alone is insufficient without the UV1 stream layout',
  );
  const preparedScene = prepareViewerHiZAttributeAwareLodScene(
    loaded,
    [lodSet],
    selections,
    {
      uv1AwareShaderSource: uv1Shader,
      uv1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
      uv1MaterialBindings: uvPreparation.materials,
    },
  );
  assert.equal(preparedScene.variants.length, 2);
  assert.strictEqual(preparedScene.uv1MaterialBindings, uvPreparation.materials);
  for (const variant of preparedScene.variants) {
    const stream = variant.texcoord1Stream;
    assert.ok(stream, 'every selected LOD must expose its matching separate UV1 vertex stream');
    assert.strictEqual(stream, variant.level.attributes.TEXCOORD_1);
    assert.equal(stream.length, (variant.level.positions.length / 3) * 2);
    assert.deepEqual([...variant.primitive.attributes.TEXCOORD_1!.values], [...stream]);
  }

  const badBindings = new Map(uvPreparation.materials);
  badBindings.set(0, {
    metallicRoughness: {
      ...materialBinding.metallicRoughness!,
      texCoord: 0,
      transform: { ...materialBinding.metallicRoughness!.transform, texCoord: 0 },
    },
  });
  assert.throws(
    () => prepareViewerHiZAttributeAwareLodScene(loaded, [lodSet], selections, {
      uv1AwareShaderSource: uv1Shader,
      uv1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
      uv1MaterialBindings: badBindings,
    }),
    /prepared UV1 material binding does not match effective TEXCOORD_1/,
    'material UV selector must match the imported effective texture coordinate',
  );
  assert.equal(selectorSet.levels.length, lodSet.levels.length);
});
