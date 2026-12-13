import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import {
  packViewerCsmMaskMaterialUniforms,
  prepareViewerCsmMaskCasters,
  viewerCsmMaskAlphaPass,
  VIEWER_CSM_MASK_VERTEX_FLOATS,
  type ViewerCsmMaskDraw,
} from '../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';
import type { StaticMaterial, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

async function loadMaskFixture(): Promise<{ scene: StaticSceneGLB; document: Record<string, unknown> }> {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-alpha-mask.glb', import.meta.url)));
  const parsed = parseGLB(bytes);
  const mesh = parseStaticGLB(bytes, { sceneHandling: 'external', textureHandling: 'external' });
  return {
    scene: { scene: importGltfScene(parsed.json), primitives: mesh.primitives, materials: mesh.materials },
    document: parsed.json,
  };
}

function replaceMaterial(
  scene: StaticSceneGLB,
  materialIndex: number,
  update: (material: StaticMaterial) => StaticMaterial,
): StaticSceneGLB {
  return {
    ...scene,
    materials: scene.materials.map((material, index) => index === materialIndex ? update(material) : material),
  };
}

function findDrawPrimitive(scene: StaticSceneGLB, draw: ViewerCsmMaskDraw): StaticPrimitive {
  return scene.primitives.find((primitive) =>
    primitive.meshIndex === draw.meshIndex && primitive.primitiveIndex === draw.primitiveIndex)!;
}

test('prepares real GLB MASK instances with preserved alpha texture references', async () => {
  const { scene, document } = await loadMaskFixture();
  const prepared = prepareViewerCsmMaskCasters(scene, document);
  assert.ok(prepared.vertexCount > 0);
  assert.equal(prepared.vertices.length, prepared.vertexCount * VIEWER_CSM_MASK_VERTEX_FLOATS);
  assert.equal(prepared.byteLength, prepared.vertices.byteLength);
  assert.ok(prepared.draws.length > 0);
  assert.ok(prepared.draws.every((draw) => draw.textureIndex !== null));
  assert.ok(prepared.draws.every((draw) => draw.alphaCutoff === 0.5));
  assert.ok(prepared.vertices.every(Number.isFinite));

  const draw = prepared.draws[0]!;
  assert.equal(prepared.vertices[draw.firstVertex * VIEWER_CSM_MASK_VERTEX_FLOATS + 5], 1);
  const uniform = packViewerCsmMaskMaterialUniforms(draw);
  assert.equal(uniform.byteLength, 64);
  assert.equal(uniform[3], draw.baseColorFactorAlpha);
  assert.equal(uniform[12], draw.alphaCutoff);
});

test('MASK draw metadata follows instance Float32 transform and material sidedness', async () => {
  const { scene, document } = await loadMaskFixture();
  const instance = scene.scene.meshInstances[0]!;
  const positive = new Float32Array(16); positive[0] = positive[5] = positive[10] = positive[15] = 1;
  const negative = positive.slice(); negative[0] = -1;
  const selected = { ...scene, materials: scene.materials.map(material => ({ ...material, doubleSided: true })),
    scene: { ...scene.scene, meshInstances: [
      { ...instance, node: { ...instance.node, worldMatrix: positive } },
      { ...instance, node: { ...instance.node, worldMatrix: negative } },
    ] } } as StaticSceneGLB;
  const draws = prepareViewerCsmMaskCasters(selected, document).draws;
  assert.ok(draws.length >= 2 && draws.length % 2 === 0);
  const split = draws.length / 2;
  assert.ok(draws.slice(0, split).every(draw => draw.doubleSided === true && draw.mirrored === false));
  assert.ok(draws.slice(split).every(draw => draw.doubleSided === true && draw.mirrored === true));
  assert.ok(draws.every(Object.isFrozen));
});

test('supports factor-only MASK materials with the white-texture fallback contract', async () => {
  const { scene, document } = await loadMaskFixture();
  const noTextureInfos = {
    ...scene,
    materials: scene.materials.map((material) => ({
      ...material,
      textureInfos: { ...material.textureInfos!, baseColor: null },
    })),
  };
  const noTexturesDocument = { ...document };
  delete noTexturesDocument.textures;
  const prepared = prepareViewerCsmMaskCasters(noTextureInfos, noTexturesDocument);
  const materialZeroDraws = prepared.draws.filter((draw) => draw.materialIndex === 0);
  assert.ok(materialZeroDraws.length > 0);
  assert.ok(materialZeroDraws.every((draw) => draw.textureIndex === null));
});

test('retains KHR_texture_transform and uses COLOR_0 alpha in expanded caster vertices', async () => {
  const { scene, document } = await loadMaskFixture();
  const baseDraw = prepareViewerCsmMaskCasters(scene, document).draws[0]!;
  const baseMaterial = scene.materials[baseDraw.materialIndex]!;
  const sourceInfo = baseMaterial.textureInfos?.baseColor;
  assert.ok(sourceInfo);
  const transform = {
    index: sourceInfo.index,
    extensions: {
      KHR_texture_transform: {
        offset: [0.25, -0.5],
        rotation: Math.PI / 2,
        scale: [-2, 0.5],
      },
    },
  };
  const materials = replaceMaterial(scene, baseDraw.materialIndex, (material) => ({
    ...material,
    textureInfos: { ...material.textureInfos!, baseColor: transform },
  })).materials;
  const transformedScene = { ...scene, materials };
  const sourcePrimitive = findDrawPrimitive(scene, baseDraw);
  const vertexCount = sourcePrimitive.positions.length / 3;
  const colorValues = new Float64Array(vertexCount * 4);
  for (let i = 0; i < vertexCount; i += 1) {
    colorValues[i * 4] = 1;
    colorValues[i * 4 + 1] = 1;
    colorValues[i * 4 + 2] = 1;
    colorValues[i * 4 + 3] = 0.25;
  }
  const colorPrimitive = {
    ...sourcePrimitive,
    attributes: {
      ...sourcePrimitive.attributes,
      COLOR_0: { values: colorValues, count: vertexCount, componentsPerElement: 4, componentType: 5121, normalized: true },
    },
  };
  const withColorScene = {
    ...transformedScene,
    primitives: transformedScene.primitives.map((primitive) =>
      primitive.meshIndex === colorPrimitive.meshIndex && primitive.primitiveIndex === colorPrimitive.primitiveIndex
        ? colorPrimitive
        : primitive),
  };
  const transformedDocument = {
    ...document,
    extensionsUsed: [...((document.extensionsUsed as string[] | undefined) ?? []), 'KHR_texture_transform'],
  };

  const prepared = prepareViewerCsmMaskCasters(withColorScene, transformedDocument);
  const draw = prepared.draws.find((item) =>
    item.meshIndex === baseDraw.meshIndex && item.primitiveIndex === baseDraw.primitiveIndex)!;
  assert.deepEqual(draw.uvTransform.offset, [0.25, -0.5]);
  assert.deepEqual(draw.uvTransform.scale, [-2, 0.5]);
  assert.ok(Math.abs(draw.uvTransform.rotation - Math.PI / 2) < 1e-6);
  assert.equal(prepared.vertices[draw.firstVertex * VIEWER_CSM_MASK_VERTEX_FLOATS + 5], 0.25);

  const uniform = packViewerCsmMaskMaterialUniforms(draw);
  assert.ok(Math.abs(uniform[4]!) < 1e-6);
  assert.ok(Math.abs(uniform[5]! + 0.5) < 1e-6);
  assert.equal(uniform[6], 0.25);
  assert.equal(uniform[8], -2);
  assert.ok(Math.abs(uniform[9]!) < 1e-6);
  assert.equal(uniform[10], -0.5);
});

test('fails closed when MASK UV selection or TextureInfo preservation is unsupported', async () => {
  const { scene, document } = await loadMaskFixture();
  const draw = prepareViewerCsmMaskCasters(scene, document).draws[0]!;
  const material = scene.materials[draw.materialIndex]!;
  const texture = material.textureInfos?.baseColor;
  assert.ok(texture);

  const uv1Info = {
    index: texture.index,
    extensions: { KHR_texture_transform: { texCoord: 1 } },
  };
  const uv1Scene = replaceMaterial(scene, draw.materialIndex, (item) => ({
    ...item,
    textureInfos: { ...item.textureInfos!, baseColor: uv1Info },
  }));
  const transformDocument = {
    ...document,
    extensionsUsed: [...((document.extensionsUsed as string[] | undefined) ?? []), 'KHR_texture_transform'],
  };
  assert.throws(
    () => prepareViewerCsmMaskCasters(uv1Scene, transformDocument),
    /TEXCOORD_1|TEXCOORD_0 only/,
  );

  const noTextureInfos = {
    ...scene,
    materials: scene.materials.map((item) => {
      const { textureInfos: _ignored, ...withoutTextureInfos } = item;
      return withoutTextureInfos as StaticMaterial;
    }),
  };
  assert.throws(
    () => prepareViewerCsmMaskCasters(noTextureInfos, document),
    /preserved TextureInfo records/,
  );
});

test('MASK alpha reference includes factor, texture and vertex alpha with cutoff equality', () => {
  assert.equal(viewerCsmMaskAlphaPass(0.5, 0.8, 1, 0.4), true);
  assert.equal(viewerCsmMaskAlphaPass(0.5, 1, 1, 0.5), true);
  assert.equal(viewerCsmMaskAlphaPass(0.5, 0.8, 1, 0.5), false);
  assert.throws(() => viewerCsmMaskAlphaPass(0.5, 1.1, 1, 0.5), /finite-f32 domain/);
});

test('WGSL mask caster evaluates factor, sampled alpha, vertex alpha, transformed UV, and inclusive cutoff', async () => {
  const { viewerCsmMaskShader } = await import('../src/terra/viewer/lighting/viewer-csm-mask-casters.ts');
  assert.match(viewerCsmMaskShader, /material\.baseColorFactor\.a \* textureAlpha \* input\.colorAlpha/);
  assert.match(viewerCsmMaskShader, /if \(alpha < material\.alpha\.x\) \{ discard; \}/);
  assert.match(viewerCsmMaskShader, /uvRow0/);
  assert.match(viewerCsmMaskShader, /uvRow1/);
  assert.match(viewerCsmMaskShader, /textureSample\(baseColorTexture, baseColorSampler, transformedUv\)\.a/);
});
