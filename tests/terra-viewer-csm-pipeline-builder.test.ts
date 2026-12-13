import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraViewerCsmPipelineGroup,
  TERRA_VIEWER_CSM_PIPELINE_VARIANTS,
} from '../src/terra/viewer/lighting/viewer-csm-pipeline-builder.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

test('builds one full pipeline group whose metadata matches the WGSL compiled fraction', async () => {
  const built: string[] = [];
  const group = await createTerraViewerCsmPipelineGroup('cross5', 0.375, async (shader, variant) => {
    assert.ok(shader.includes('terraCascadePcfCross5_0'));
    assert.ok(shader.includes('TERRA_CSM_OVERLAP_FRACTION: f32 = 0.375'));
    assert.ok(shader.includes('terraCascadedDirectionalShadowBlended'));
    built.push(variant);
    return variant;
  });
  assert.equal(group.pattern, 'cross5');
  assert.equal(group.overlapFraction, Math.fround(0.375));
  assert.deepEqual(built, TERRA_VIEWER_CSM_PIPELINE_VARIANTS);
  assert.deepEqual(Object.keys(group.pipelines), [...TERRA_VIEWER_CSM_PIPELINE_VARIANTS]);
});

test('does not publish a candidate until every material/sidedness variant finishes', async () => {
  const deferredByVariant = new Map(TERRA_VIEWER_CSM_PIPELINE_VARIANTS.map(variant => [variant, deferred<string>()]));
  let settled = false;
  const promise = createTerraViewerCsmPipelineGroup('box9', 0.5, async (_shader, variant) =>
    deferredByVariant.get(variant)!.promise,
  ).then(value => { settled = true; return value; });
  await Promise.resolve();
  for (const variant of TERRA_VIEWER_CSM_PIPELINE_VARIANTS.slice(0, -1)) {
    deferredByVariant.get(variant)!.resolve(variant);
  }
  await Promise.resolve();
  assert.equal(settled, false);
  const last = TERRA_VIEWER_CSM_PIPELINE_VARIANTS.at(-1)!;
  deferredByVariant.get(last)!.resolve(last);
  const group = await promise;
  assert.equal(settled, true);
  assert.deepEqual(Object.values(group.pipelines), [...TERRA_VIEWER_CSM_PIPELINE_VARIANTS]);
});

test('a failed variant rejects the whole candidate after all variant jobs settle', async () => {
  const built: string[] = [];
  await assert.rejects(
    createTerraViewerCsmPipelineGroup('box9', 0.25, async (_shader, variant) => {
      built.push(variant);
      if (variant === 'mirrored') throw new Error('candidate compile failed');
      return variant;
    }),
    /candidate compile failed/,
  );
  assert.deepEqual(built, TERRA_VIEWER_CSM_PIPELINE_VARIANTS);
});
