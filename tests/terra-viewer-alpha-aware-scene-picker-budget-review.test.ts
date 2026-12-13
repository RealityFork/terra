import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  ViewerAlphaAwareScenePicker,
  type ViewerAlphaAwareScenePickerScene,
} from '../src/terra/viewer/picking/viewer-alpha-aware-scene-picker.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

function makeScene(): ViewerAlphaAwareScenePickerScene {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const document = parsed.json;
  (document.materials as Array<Record<string, unknown>>)[0]!.alphaMode = 'MASK';
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const primitive = imported.primitives[0]!;
  const material = resolveGltfMaterialDescriptors(document, 1, {
    textureTransformHandling: 'external',
  }).materials[0]!;
  return {
    document,
    buffers: [parsed.bin],
    objects: [{
      id: 'first',
      geometryKey: {},
      primitive,
      material,
      positions: primitive.positions,
      indices: primitive.indices,
      worldMatrix: new Float32Array([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0.2, 1,
      ]),
      doubleSided: true,
      frontFace: 'ccw',
    }],
  };
}

function cursor() {
  return {
    cursor: [50, 50] as const,
    viewport: { x: 0, y: 0, width: 100, height: 100 },
    inverseViewProjection: new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ]),
  };
}

test('distinct geometry keys fit exact aggregate BVH caps and are built independently', async () => {
  const base = makeScene();
  const first = base.objects[0]!;
  const second = {
    ...first,
    id: 'second-distinct-geometry',
    geometryKey: {},
    worldMatrix: new Float32Array(first.worldMatrix),
  };
  const vertices = first.positions.length / 3;
  const triangles = first.indices.length / 3;
  const oneGeometryEstimate = vertices * 24 + triangles * (40 + 2 * 256);
  let decodeCount = 0;

  const picker = new ViewerAlphaAwareScenePicker({
    maxSceneVertices: vertices * 2,
    maxSceneTriangles: triangles * 2,
    maxSceneBvhBytes: oneGeometryEstimate * 2,
    textureDecode: {
      createImageBitmap: async () => {
        decodeCount += 1;
        return {
          width: 4,
          height: 4,
          close() {},
        } as unknown as ImageBitmap;
      },
      createCanvas: () => ({
        width: 0,
        height: 0,
        getContext: () => ({
          drawImage() {},
          getImageData: (_x: number, _y: number, width: number, height: number) => ({
            data: new Uint8ClampedArray(width * height * 4).fill(255),
          }),
        }),
      }),
    },
  });

  picker.replaceScene({ ...base, objects: [first, second] });
  const result = await picker.pick(cursor());
  assert.equal(result.state, 'hit');
  assert.equal(picker.bvhBuildCount, 2);
  assert.equal(decodeCount, 1);
  picker.dispose();
});
