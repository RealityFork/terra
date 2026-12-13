import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { uv0UnderUv1LodGpuFixture, type UvLodControl } from './terra-public-uv0-under-uv1-lod-fixture.ts';

test('visual UV controls preserve geometry, light and disjoint instance layout', () => {
  const controls: UvLodControl[] = ['baseline','no-base-texture','flat-normal','base-uv1','normal-uv1','occlusion-uv1'];
  const baseline = parseGLB(uv0UnderUv1LodGpuFixture()), baseDoc = baseline.json as Record<string, any>;
  for (const control of controls) {
    const bytes = uv0UnderUv1LodGpuFixture(control), parsed = parseGLB(bytes), doc = parsed.json as Record<string, any>;
    assert.deepEqual(parsed.bin, baseline.bin);
    assert.deepEqual(doc.nodes, baseDoc.nodes);
    assert.deepEqual(doc.extensions.KHR_lights_punctual, baseDoc.extensions.KHR_lights_punctual);
    const scene = parseStaticSceneGLB(bytes, undefined, { textureHandling:'external', textureTransformHandling:'external', punctualLightsHandling:'external' });
    assert.equal(scene.scene.meshInstances.length, 2);
    const p = scene.primitives[0]!.positions;
    let low = Infinity, high = -Infinity;
    for (let i = 0; i < p.length; i += 3) { low = Math.min(low, p[i]!); high = Math.max(high, p[i]!); }
    const left = scene.scene.meshInstances[0]!.node.worldMatrix, right = scene.scene.meshInstances[1]!.node.worldMatrix;
    assert.ok(left[12]! + high * left[0]! < right[12]! + low * right[0]!);
    const m = doc.materials[0], infos = [m.pbrMetallicRoughness.baseColorTexture, m.normalTexture, m.occlusionTexture];
    const effective = infos.map(info => info ? resolveGltfTextureTransform(doc, info).texCoord : null);
    assert.deepEqual(effective, control === 'no-base-texture' ? [null,0,0] : control === 'base-uv1' ? [1,0,0]
      : control === 'normal-uv1' ? [0,1,0] : control === 'occlusion-uv1' ? [0,0,1] : [0,0,0]);
  }
});
