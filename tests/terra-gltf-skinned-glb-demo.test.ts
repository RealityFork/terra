import assert from 'node:assert/strict';
import test from 'node:test';
import { buildTwoJointRibbonGLB } from './support/terra/fixtures/gltf-skinned-glb-demo.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';

test('demo fixture is a real parsed skinned GLB with a CPU deformation-changing animation', () => {
  const imported = parseSkinnedSceneGLB(buildTwoJointRibbonGLB());
  assert.equal(imported.meshInstances.length, 1);
  assert.equal(imported.primitives.length, 1);
  assert.equal(imported.primitives[0]!.vertexCount, 42);
  assert.equal(imported.primitives[0]!.triangleCount, 40);
  assert.equal(imported.primitives[0]!.texcoords0!.length, 42 * 2);
  assert.equal(imported.primitives[0]!.materialIndex, 0);
  assert.equal(imported.primitives[0]!.material.textures.baseColor!.index, 0);
  assert.equal(imported.primitives[0]!.material.textures.baseColor!.colorSpace, 'srgb');
  assert.deepEqual(imported.primitives[0]!.material.parameters.pbrMetallicRoughness.baseColorFactor, [0.72, 0.86, 1, 1]);
  assert.equal(imported.meshInstances[0]!.skin.joints.length, 2);
  assert.equal(imported.animations.length, 1);

  const instance = imported.meshInstances[0]!;
  const bind = imported.skinPrimitiveCpu(instance, 0);
  imported.animations[0]!.update(1);
  const posed = imported.skinPrimitiveCpu(instance, 0);
  let maxPositionDelta = 0;
  for (let i = 0; i < bind.positions.length; i += 1) {
    maxPositionDelta = Math.max(maxPositionDelta, Math.abs(bind.positions[i]! - posed.positions[i]!));
  }
  assert.ok(maxPositionDelta > 0.1, `expected animated GLB to deform, delta was ${maxPositionDelta}`);
  imported.animations[0]!.reset();
});

test('embedded demo PNG resolves with glTF sampler, dimensions, and idempotent bitmap cleanup', async () => {
  const imported = parseSkinnedSceneGLB(buildTwoJointRibbonGLB());
  let closeCount = 0;
  let decoderCalls = 0;
  const bitmap = {
    width: 2,
    height: 1,
    close() { closeCount += 1; },
  } as unknown as ImageBitmap;
  const resolution = await imported.resolveTextureImages({
    createImageBitmap: async (blob) => {
      decoderCalls += 1;
      assert.equal(blob.type, 'image/png');
      assert.ok(blob.size > 24);
      return bitmap;
    },
  });
  assert.equal(decoderCalls, 1);
  assert.equal(resolution.textures[0]!.image, bitmap);
  assert.equal(resolution.textures[0]!.sampler.source.magFilter, 9728);
  assert.equal(resolution.textures[0]!.sampler.effective.wrapS, 33071);
  assert.equal(resolution.textures[0]!.sampler.effective.wrapT, 33071);
  resolution.dispose();
  resolution.dispose();
  assert.equal(closeCount, 1);

  let overLimitDecoderCalls = 0;
  await assert.rejects(
    imported.resolveTextureImages({
      maxDimension: 1,
      createImageBitmap: async () => {
        overLimitDecoderCalls += 1;
        return bitmap;
      },
    }),
    /exceed maxDimension/i,
  );
  assert.equal(overLimitDecoderCalls, 0);
  await assert.rejects(
    imported.resolveTextureImages({ maxImageBytes: 1, createImageBitmap: async () => bitmap }),
    /exceeds maxImageBytes/i,
  );

  let mismatchCloseCount = 0;
  await assert.rejects(
    imported.resolveTextureImages({
      createImageBitmap: async () => ({
        width: 1,
        height: 1,
        close() { mismatchCloseCount += 1; },
      } as unknown as ImageBitmap),
    }),
    /decoder dimensions do not match/i,
  );
  assert.equal(mismatchCloseCount, 1);
});
