import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { constants } from 'node:fs';
import { copyFile, lstat, mkdir, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

// Rehearse a source install before the first push. Include pending files and exclude
// ignored build output. Never run npm ci in the developer's checkout.
const root = fileURLToPath(new URL('../', import.meta.url));
const npm = process.env.npm_execpath;
if (!npm) throw new Error('Run npm run test:checkout from the Terra repository');
const files = execFileSync('git', ['ls-files', '-z', '--cached', '--others', '--exclude-standard'], {
  cwd: root, encoding: 'utf8',
}).split('\0').filter(Boolean);
const manifest = 'packages/terra-experimental/package.json';
const sandbox = await mkdtemp(join(tmpdir(), 'terra-source-'));

function run(...args) {
  execFileSync(process.execPath, [npm, ...args], {
    cwd: sandbox,
    stdio: 'inherit',
    env: { ...process.env, INIT_CWD: sandbox, npm_config_audit: 'false', npm_config_fund: 'false' },
  });
}

try {
  const folders = new Set();
  for (const file of files) {
    const source = join(root, file);
    const dest = resolve(sandbox, file);
    assert.ok(dest.startsWith(sandbox + sep) && (await lstat(source)).isFile(), 'Unexpected checkout path ' + file);
    if (!folders.has(dirname(dest))) {
      await mkdir(dirname(dest), { recursive: true });
      folders.add(dirname(dest));
    }
    await copyFile(source, dest, constants.COPYFILE_EXCL);
  }
  console.log('Checking', files.length, 'files from the Git checkout and pending changes');
  run('ci', '--ignore-scripts', '--prefer-offline');
  run('run', 'build');
  const readManifest = async folder => JSON.parse(await readFile(join(folder, manifest), 'utf8'));
  assert.deepEqual(await readManifest(sandbox), await readManifest(root), 'Rebuild package metadata before committing');
  run('run', 'build:gallery');
  run('run', 'test:files', '--', 'tests/repository/*.test.ts');
  console.log('PASS isolated source install, package manifest, gallery and repository checks');
} finally {
  await rm(sandbox, { recursive: true, force: true, maxRetries: 3 });
}
