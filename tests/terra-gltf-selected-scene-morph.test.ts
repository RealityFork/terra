import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphAnimationDemoGLB } from './support/terra/fixtures/gltf-morph-demo.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { hasGltfMorphTargetsInScene } from '../src/terra/gltf/animation/gltf-morph-scene-selection.ts';

function rewriteGlb(glb: Uint8Array, mutate: (document: Record<string, any>) => void): Uint8Array {
  const parsed = parseGLB(glb);
  if (parsed.bin === undefined) throw new Error('expected BIN chunk');
  mutate(parsed.json as Record<string, any>);
  const jsonBytes = new TextEncoder().encode(JSON.stringify(parsed.json));
  const jsonLength = (jsonBytes.byteLength + 3) & ~3;
  const binLength = (parsed.bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(totalLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(parsed.bin, binHeader + 8);
  return result;
}

test('unused morph mesh does not mark a selected static scene as morphing', () => {
  const mixedGlb = rewriteGlb(buildMorphAnimationDemoGLB(), (document) => {
    const morphMesh = document.meshes[0];
    const staticMesh = JSON.parse(JSON.stringify(morphMesh)) as Record<string, any>;
    delete staticMesh.weights;
    delete staticMesh.primitives[0].targets;
    document.meshes.push(staticMesh);

    // The selected scene references only the static clone. Mesh zero remains a
    // legal, unreferenced morph mesh in the document.
    document.nodes = [{ mesh: 1 }];
    document.scenes = [{ nodes: [0] }];
    document.scene = 0;
    document.animations = [];
  });

  const parsed = parseGLB(mixedGlb);
  const scene = importGltfScene(parsed.json, undefined, { morphHandling: 'external' });
  assert.deepEqual(scene.meshInstances.map((instance) => instance.meshIndex), [1]);
  assert.equal(hasGltfMorphTargetsInScene(parsed.json, scene.meshInstances), false);
  const staticScene = parseStaticGLB(mixedGlb, {
    sceneHandling: 'external', animationHandling: 'external', morphHandling: 'external',
  });
  assert.ok(staticScene.primitives.some((primitive) => primitive.meshIndex === 1),
    'the static parser can load the selected static mesh with document morph handling external');

  const meshes = (parsed.json as Record<string, any>).meshes as Array<{ primitives: Array<{ targets?: unknown[] }> }>;
  assert.equal(meshes[0]!.primitives[0]!.targets!.length, 2, 'the unused document mesh still carries morph targets');
  assert.equal(meshes[1]!.primitives[0]!.targets, undefined, 'the selected mesh is static');
});
