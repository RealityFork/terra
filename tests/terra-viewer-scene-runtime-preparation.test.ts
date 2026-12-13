import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { prepareViewerSceneAlphaPicker, prepareViewerSceneMorphAutoFit,
  prepareViewerSceneMorphCrossfade } from '../src/terra/viewer/viewer-scene-runtime-preparation.ts';

test('static GLB produces alpha-aware picker; animated and deformed scenes disable it', async () => {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url)));
  const parsed = parseStaticSceneGLB(bytes);
  const document = parseGLB(bytes);
  const drawItems = parsed.scene.meshInstances.flatMap(instance => parsed.primitives
    .filter(primitive => primitive.meshIndex === instance.meshIndex)
    .map(primitive => ({ primitive, geometry: {} as any, material: { doubleSided: false } as any,
      instance: { node: instance.node, nodeIndex: instance.nodeIndex, mirrored: false } as any })));
  const input: any = { drawItems, materials: resolveGltfMaterialDescriptors(document.json, 0),
    document: document.json, binary: document.bin, sceneHasSkins: false, sceneHasMorphTargets: false, sceneHasAnimation: false };
  const result = prepareViewerSceneAlphaPicker(input);
  assert.equal(result.state, 'ready', result.state === 'unsupported' ? result.reason : '');
  if (result.state === 'ready') result.picker.dispose();
  assert.equal(prepareViewerSceneAlphaPicker({ ...input, sceneHasAnimation: true }).state, 'disabled');
  assert.equal(prepareViewerSceneAlphaPicker({ ...input, sceneHasSkins: true }).state, 'disabled');
  assert.equal(prepareViewerSceneAlphaPicker({ ...input, materials: { ...input.materials, materials: [] } }).state, 'unsupported');
});

test('morph camera and crossfade preparation keep explicit failure results', () => {
  const fit = prepareViewerSceneMorphAutoFit({ drawItems: [], morphPlanEntries: new Map(),
    bounds: { center: [0, 0, 0], radius: 1, min: new Float64Array(3), max: new Float64Array(3) },
    sceneHasMorphTargets: true, sceneHasSkins: false });
  assert.match(fit.warning ?? '', /No prepared morph/);
  const crossfade = prepareViewerSceneMorphCrossfade({ fileBytes: new ArrayBuffer(0), drawItems: [], controllers: [] });
  assert.equal(crossfade.disabled, true);
  assert.deepEqual(crossfade.clipIndices, []);
  assert.match(crossfade.status, /Unavailable/);
});
