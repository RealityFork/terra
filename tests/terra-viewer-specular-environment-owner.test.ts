import test from 'node:test';
import assert from 'node:assert/strict';
import { buildViewerSpecularEnvironment, disposeViewerSpecularEnvironment } from '../src/terra/viewer/effects/viewer-specular-environment-owner.ts';
import type { ViewerSpecularEnvironmentState, ViewerSpecularEnvironmentBuildOptions } from '../src/terra/viewer/effects/viewer-specular-environment-owner.ts';
import type { TerraEnvironmentGenerationResult } from '../src/terra/lighting/environment/environment-generation-worker.ts';

test('rejects mismatched environment color contract before allocating GPU resources', async () => {
  let allocations = 0;
  const device = { createTexture: () => { allocations += 1; } } as unknown as GPUDevice;
  const options = { device, existingTextureBytes: 0 } as ViewerSpecularEnvironmentBuildOptions;
  const result = { colorTransformId: 'wrong' } as TerraEnvironmentGenerationResult;
  await assert.rejects(buildViewerSpecularEnvironment(result, 1, options), /color\/yaw contract/);
  assert.equal(allocations, 0);
});

test('candidate cleanup attempts all owned resources even when a buffer is already lost', () => {
  const released: string[] = [];
  const state = {
    diffuseShBuffer: { destroy() { released.push('diffuse'); throw new Error('device lost'); } },
    controlsBuffer: { destroy() { released.push('controls'); } },
    gpu: { dispose() { released.push('textures'); } },
  } as unknown as ViewerSpecularEnvironmentState;
  disposeViewerSpecularEnvironment(state);
  assert.deepEqual(released, ['diffuse', 'controls', 'textures']);
  disposeViewerSpecularEnvironment(undefined);
});
