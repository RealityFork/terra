import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { buildViewerAlphaPickingFixtureGlb } from './support/terra/fixtures/viewer-alpha-picking-fixture.ts';
import { ViewerAlphaAwareScenePicker } from '../src/terra/viewer/picking/viewer-alpha-aware-scene-picker.ts';
import type { ViewerAlphaPickCanvasFactory } from '../src/terra/viewer/picking/viewer-alpha-pick-textures.ts';

test('alpha-picking sample is a real imported overlapping MASK/OPAQUE GLB', () => {
  const bytes = buildViewerAlphaPickingFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const mesh = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const scene = importGltfScene(parsed.json);
  const descriptors = resolveGltfMaterialDescriptors(parsed.json, 1, {
    textureTransformHandling: 'external',
  });

  assert.equal(scene.meshInstances.length, 2);
  assert.deepEqual(scene.meshInstances.map(instance => instance.node.name), [
    'Front transparent MASK',
    'Rear OPAQUE',
  ]);
  assert.equal(mesh.primitives.length, 2);
  assert.equal(mesh.primitives[0]!.materialIndex, 0);
  assert.equal(mesh.primitives[1]!.materialIndex, 1);
  assert.equal(descriptors.materials[0]!.parameters.alphaMode, 'MASK');
  assert.equal(descriptors.materials[0]!.parameters.pbrMetallicRoughness.baseColorFactor[3], 0);
  assert.equal(descriptors.materials[1]!.parameters.alphaMode, 'OPAQUE');
  assert.equal(descriptors.materials[1]!.parameters.pbrMetallicRoughness.baseColorFactor[3], 1);
  assert.ok((parsed.json.textures as unknown[]).length > 0, 'fixture carries an embedded base-color image');
});

test('alpha-picking sample returns the rear OPAQUE instance through the transparent front MASK', async () => {
  const bytes = buildViewerAlphaPickingFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin);
  const staticScene = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const importedScene = importGltfScene(parsed.json);
  const descriptors = resolveGltfMaterialDescriptors(parsed.json, 1, {
    textureTransformHandling: 'external',
  });
  const primitiveByMesh = new Map(staticScene.primitives.map(primitive => [primitive.meshIndex, primitive]));
  const objects = importedScene.meshInstances.map(instance => {
    const primitive = primitiveByMesh.get(instance.meshIndex);
    assert.ok(primitive);
    const material = primitive.materialIndex === undefined
      ? descriptors.defaultMaterial
      : descriptors.materials[primitive.materialIndex]!;
    return {
      id: String(instance.nodeIndex),
      geometryKey: primitive,
      primitive,
      material,
      positions: primitive.positions,
      indices: primitive.indices,
      worldMatrix: instance.node.worldMatrix,
      doubleSided: true,
      frontFace: 'ccw' as const,
    };
  });
  const picker = new ViewerAlphaAwareScenePicker({
    textureDecode: {
      createImageBitmap: async () => ({ width: 4, height: 4, close: () => {} } as ImageBitmap),
      createCanvas: (() => ({
        width: 0,
        height: 0,
        getContext: () => ({
          drawImage: () => {},
          getImageData: (_x: number, _y: number, width: number, height: number) => {
            const data = new Uint8ClampedArray(width * height * 4);
            for (let index = 0; index < width * height; index += 1) data[index * 4 + 3] = 255;
            return { data };
          },
        }),
      })) satisfies ViewerAlphaPickCanvasFactory,
    },
  });
  picker.replaceScene({
    document: parsed.json,
    buffers: [parsed.bin],
    objects,
  });
  const result = await picker.pick({
    cursor: [50, 50],
    viewport: { x: 0, y: 0, width: 100, height: 100 },
    inverseViewProjection: new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ]),
  });
  assert.equal(result.state, 'hit');
  if (result.state === 'hit') assert.equal(result.hit.instanceId, '1');
  picker.dispose();
});
