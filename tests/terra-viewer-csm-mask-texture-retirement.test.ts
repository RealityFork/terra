import assert from 'node:assert/strict';
import test from 'node:test';
import { releaseViewerCsmMaskBorrowedTexturesAfterRetirement } from '../src/terra/viewer/lighting/viewer-csm-mask-texture-retirement.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

test('caller-owned MASK textures remain alive until the lifecycle retirement fence resolves', async () => {
  const retirement = deferred<void>();
  let textureReleaseCount = 0;
  let texturesAlive = true;
  const release = releaseViewerCsmMaskBorrowedTexturesAfterRetirement(retirement.promise, () => {
    texturesAlive = false;
    textureReleaseCount += 1;
  });

  await Promise.resolve();
  assert.equal(texturesAlive, true);
  assert.equal(textureReleaseCount, 0);

  retirement.resolve();
  await release;
  assert.equal(texturesAlive, false);
  assert.equal(textureReleaseCount, 1);
});

test('borrowed textures are released once even when lifecycle retirement rejects', async () => {
  const retirement = deferred<void>();
  let textureReleaseCount = 0;
  const release = releaseViewerCsmMaskBorrowedTexturesAfterRetirement(retirement.promise, () => {
    textureReleaseCount += 1;
  });

  retirement.reject(new Error('device queue lost'));
  await release;
  assert.equal(textureReleaseCount, 1);
});
