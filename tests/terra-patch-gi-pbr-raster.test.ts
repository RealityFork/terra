import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import {
  createTerraPatchGiPbrRasterSdrShader,
  createTerraPatchGiPbrRasterShader,
  prepareTerraPatchGiPbrRasterScene,
  TerraPatchGiPbrRasterError,
} from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

function selectedScene(): StaticSceneGLB {
  return parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
}

test('PBR GI shader adds only the interpolated linear indirect term and leaves direct/emission separate', () => {
  const shader = createTerraPatchGiPbrRasterShader();
  assert.match(shader, /@group\(3\) @binding\(0\) var<storage, read> terraPatchGiSurface/);
  assert.match(shader, /@location\(6\) @interpolate\(flat\) patchIndex: u32/);
  assert.match(shader, /var linearRadiance = direct;\s*if \(material\.alpha\.x < 0\.5/);
  assert.match(shader, /linearRadiance \+= terraPatchGiSurface\[input\.patchIndex\]\.rgb;/);
  assert.match(shader, /let linearColor = clamp\(linearRadiance \+ emissiveLinear/);
  assert.doesNotMatch(shader, /terraPatchGiSurface[^\n]*baseColorLinear/);
  const sdr = createTerraPatchGiPbrRasterSdrShader();
  assert.match(sdr, /terraStaticLinearToSrgb\(linearColor\)/);
});

test('generated GLB PBR geometry follows adapter triangle order across selected instances', () => {
  const scene = selectedScene();
  const expected = prepareViewerPatchGiScene(scene);
  const raster = prepareTerraPatchGiPbrRasterScene(scene, expected.patches.length);
  assert.equal(raster.patchCount, expected.patches.length);
  assert.equal(raster.expandedVertexCount, expected.patches.length * 3);
  assert.ok(raster.packedGpuBytes <= 32 * 1024);
  let nextPatch = 0;
  for (const draw of raster.draws) {
    assert.equal(draw.worldMatrix.length, 16);
    assert.equal(draw.vertices.length, draw.indices.length * 16);
    assert.equal(draw.patchIndices.length, draw.indices.length);
    assert.equal(draw.firstPatchIndex, nextPatch);
    for (let triangle = 0; triangle < draw.patchCount; triangle += 1) {
      for (let corner = 0; corner < 3; corner += 1) {
        const vertex = triangle * 3 + corner;
        assert.equal(draw.indices[vertex], vertex);
        assert.equal(draw.patchIndices[vertex], nextPatch + triangle);
      }
    }
    nextPatch += draw.patchCount;
  }
  assert.equal(nextPatch, expected.patches.length);
});

test('raster path fails closed for COLOR_0, non-OPAQUE and mismatched GI buffers', () => {
  const scene = selectedScene();
  const count = prepareViewerPatchGiScene(scene).patches.length;
  assert.throws(() => prepareTerraPatchGiPbrRasterScene(scene, count - 1), /GI surface output patch count/);
  const colorPrimitive = scene.primitives[0]!;
  const colorScene: StaticSceneGLB = {
    ...scene,
    primitives: [{
      ...colorPrimitive,
      attributes: {
        ...colorPrimitive.attributes,
        COLOR_0: {
          values: new Float64Array((colorPrimitive.positions.length / 3) * 3).fill(1),
          count: colorPrimitive.positions.length / 3,
          componentsPerElement: 3,
          componentType: 5126,
          normalized: false,
        },
      },
    }, ...scene.primitives.slice(1)],
  };
  assert.throws(
    () => prepareTerraPatchGiPbrRasterScene(colorScene, count),
    (error: unknown) => error instanceof TerraPatchGiPbrRasterError && /COLOR_0/.test(error.message),
  );
  const blendScene: StaticSceneGLB = {
    ...scene,
    materials: scene.materials.map((material, index) => index === 0 ? { ...material, alphaMode: 'BLEND' } : material),
  };
  assert.throws(() => prepareTerraPatchGiPbrRasterScene(blendScene, count), /OPAQUE materials only/);
});

test('raster path rejects source geometry outside its expansion caps before emitting a result', () => {
  const scene = selectedScene();
  const primitive = scene.primitives[0]!;
  const oversized: StaticSceneGLB = {
    ...scene,
    primitives: [{
      ...primitive,
      indices: new Uint32Array(3 * 129),
    }, ...scene.primitives.slice(1)],
  };
  assert.throws(
    () => prepareTerraPatchGiPbrRasterScene(oversized, 128),
    /bounded triangle-list geometry subset/,
  );
});
