import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import { lstat, mkdir, mkdtemp, readdir, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { ensureOutputRootDirectory, resolveManifestKey } from '../manifest-path.mjs';

const win32 = path.win32;
const winRoot = 'X:\\fixture\\terra-experimental\\dist';

test('accepts ordinary manifest-relative output keys under win32 rules', () => {
  assert.equal(
    resolveManifestKey(winRoot, 'terra/index.js', win32),
    win32.resolve(winRoot, 'terra', 'index.js'),
  );
  assert.equal(
    resolveManifestKey(winRoot, 'index.d.ts', win32),
    win32.resolve(winRoot, 'index.d.ts'),
  );
});

test('rejects drive-qualified and drive-relative manifest keys without touching targets', () => {
  for (const key of ['C:/outside.js', 'C:outside.js', 'C:/../outside.js']) {
    assert.throws(() => resolveManifestKey(winRoot, key, win32), /escapes dist|Unsafe path/);
  }
});

test('rejects single backslashes so manifest keys stay POSIX canonical', () => {
  const backslash = String.fromCharCode(92);
  assert.throws(() => resolveManifestKey(winRoot, 'foo' + backslash + 'bar.js', win32), /Unsafe path/);
  assert.equal(
    resolveManifestKey(winRoot, 'foo/bar.js', win32),
    win32.resolve(winRoot, 'foo', 'bar.js'),
  );
});

test('rejects UNC and rooted paths under win32 rules', () => {
  const backslash = String.fromCharCode(92);
  const unc = backslash + backslash + ['server', 'share', 'outside.js'].join(backslash);
  for (const key of ['//server/share/outside.js', unc, '/outside.js']) {
    assert.throws(() => resolveManifestKey(winRoot, key, win32), /escapes dist|Unsafe path/);
  }
});

test('rejects traversal while preserving harmless dot-dot-prefixed names', () => {
  assert.throws(() => resolveManifestKey(winRoot, '../outside.js', win32), /Unsafe path/);
  assert.equal(
    resolveManifestKey(winRoot, '..cached/output.js', win32),
    win32.resolve(winRoot, '..cached', 'output.js'),
  );
});

test('creates a missing output root and rejects non-directory roots', async () => {
  const temporaryRoot = await mkdtemp(path.join(tmpdir(), 'terra-output-root-'));
  try {
    const outputRoot = path.join(temporaryRoot, 'dist');
    await ensureOutputRootDirectory(outputRoot);
    assert.equal((await lstat(outputRoot)).isDirectory(), true);

    const fileRoot = path.join(temporaryRoot, 'not-a-directory');
    await writeFile(fileRoot, 'sentinel');
    await assert.rejects(ensureOutputRootDirectory(fileRoot), /real directory/);
  } finally {
    await rm(temporaryRoot, { recursive: true, force: true });
  }
});

test('rejects a symlink or junction output root without touching its target', async (t) => {
  const temporaryRoot = await mkdtemp(path.join(tmpdir(), 'terra-output-link-'));
  try {
    const target = path.join(temporaryRoot, 'outside');
    const outputRoot = path.join(temporaryRoot, 'dist');
    await mkdir(target);
    try {
      await symlink(target, outputRoot, process.platform === 'win32' ? 'junction' : 'dir');
    } catch (error) {
      if (['EPERM', 'EACCES', 'ENOTSUP', 'EOPNOTSUPP'].includes(error?.code)) {
        t.skip('This OS or account does not permit creating the temporary symlink/junction.');
        return;
      }
      throw error;
    }

    await assert.rejects(ensureOutputRootDirectory(outputRoot), /real directory/);
    assert.equal((await lstat(outputRoot)).isSymbolicLink(), true);
    assert.deepEqual(await readdir(target), []);
  } finally {
    await rm(temporaryRoot, { recursive: true, force: true });
  }
});
