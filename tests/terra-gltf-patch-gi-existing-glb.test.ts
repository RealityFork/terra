import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { extractGltfPatchGiGeometry } from '../src/terra/gltf/gltf-patch-gi.ts';
import { evaluateTerraPointLightAtPatch, solveTerraDiffusePatchGiCpu } from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { prepareExistingBlendFixture } from './terra-gltf-patch-gi-existing-glb-fixture.ts';

test('extracts only the repository-authored static opaque backing from the BLEND GLB', async () => {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-blend-animation.glb', import.meta.url)));
  const source = prepareExistingBlendFixture(bytes);
  const geometry = extractGltfPatchGiGeometry([source]);

  assert.equal(geometry.patches.length, 2);
  assert.equal(geometry.triangles.length, 2);
  assert.ok(geometry.patches.every((patch) => Math.abs(patch.center[2] + 0.9) < 1e-6));
  assert.ok(geometry.patches.every((patch) => patch.normal[2] === 1));
  assert.ok(geometry.patches.every((patch) => Math.abs(patch.albedo[0] - 0.34) < 1e-6));
  assert.ok(geometry.patches.every((patch) => Math.abs(patch.albedo[1] - 0.34) < 1e-6));
  assert.ok(geometry.patches.every((patch) => Math.abs(patch.albedo[2] - 0.34) < 1e-6));
  assert.ok(Math.abs(geometry.patches.reduce((sum, patch) => sum + patch.area, 0) - 2.56) < 1e-5);

  const direct = geometry.patches.map((patch) => ({
    ...patch,
    radiance: evaluateTerraPointLightAtPatch(
      patch,
      { position: [0, 0, 0.2], intensity: [8, 7, 6] },
      [],
    ),
  }));
  assert.ok(direct.some((patch) => patch.radiance.some((channel) => channel > 0)));
  // The selected fixture geometry is a single coplanar quad. It has no
  // face-to-face exchange; this checks the real-GLB inputs but not a nonzero
  // transport case (the separate synthetic GI fixture covers that).
  assert.deepEqual(Array.from(solveTerraDiffusePatchGiCpu(direct, geometry.triangles)), [0, 0, 0, 0, 0, 0]);
});
