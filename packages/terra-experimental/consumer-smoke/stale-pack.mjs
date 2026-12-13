import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const packageRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const distRoot = join(packageRoot, 'dist');
const manifestPath = join(packageRoot, '.terra-generated-dist.json');
const packageJsonPath = join(packageRoot, 'package.json');
const npmCli = process.env.npm_execpath;
if (!npmCli) throw new Error('Run this smoke through npm run test:stale-pack.');
const staleKey = 'terra/__stale-generated-smoke-' + process.pid + '.js';
const stalePath = join(distRoot, ...staleKey.split('/'));
const staleBytes = Buffer.from('// generated only by stale-pack smoke test\n');
const sha256 = (value) => createHash('sha256').update(value).digest('hex');
const originalManifest = await readFile(manifestPath, 'utf8');
const originalPackage = await readFile(packageJsonPath, 'utf8');
let created = false;
let buildCompleted = false;
let injectedManifest;
let injectedPackage;

try {
  try { await stat(stalePath); throw new Error('Stale fixture path already exists; refusing to overwrite.'); }
  catch (error) { if (error?.code !== 'ENOENT') throw error; }
  await writeFile(stalePath, staleBytes, { flag: 'wx' });
  created = true;
  const manifest = JSON.parse(originalManifest);
  manifest.files[staleKey] = sha256(staleBytes);
  manifest.packageFiles = [...manifest.packageFiles, 'dist/' + staleKey].sort();
  const packageJson = JSON.parse(originalPackage);
  packageJson.files = manifest.packageFiles;
  injectedManifest = JSON.stringify(manifest, null, 2) + '\n';
  injectedPackage = JSON.stringify(packageJson, null, 2) + '\n';
  await writeFile(manifestPath, injectedManifest);
  await writeFile(packageJsonPath, injectedPackage);

  execFileSync(process.execPath, [join(packageRoot, 'build.mjs')], { cwd: packageRoot, stdio: 'inherit' });
  buildCompleted = true;
  await assert.rejects(stat(stalePath), 'owned stale generated module must be pruned');
  const packText = execFileSync(process.execPath, [npmCli, 'pack', '--dry-run', '--json', '--ignore-scripts'], {
    cwd: packageRoot, encoding: 'utf8', env: { ...process.env, npm_config_offline: 'true' }, stdio: ['ignore', 'pipe', 'inherit'],
  });
  const packed = JSON.parse(packText)[0];
  assert.ok(!packed.files.some((file) => file.path === 'dist/' + staleKey), 'stale generated module must not enter npm pack');
  console.log('PASS stale generated output is pruned and excluded from the next npm pack');
} finally {
  if (created) {
    try {
      const current = await readFile(stalePath);
      if (sha256(current) !== sha256(staleBytes)) {
        throw new Error('Stale smoke output was modified; refusing to remove it.');
      }
      await rm(stalePath);
    } catch (error) {
      if (error?.code !== 'ENOENT') throw error;
    }
  }
  if (!buildCompleted) {
    const currentManifest = await readFile(manifestPath, 'utf8');
    const currentPackage = await readFile(packageJsonPath, 'utf8');
    if (currentManifest !== originalManifest && currentManifest !== injectedManifest) {
      throw new Error('Generated-output manifest changed outside this smoke; refusing to restore it.');
    }
    if (currentPackage !== originalPackage && currentPackage !== injectedPackage) {
      throw new Error('Package metadata changed outside this smoke; refusing to restore it.');
    }
    if (currentManifest === injectedManifest) await writeFile(manifestPath, originalManifest);
    if (currentPackage === injectedPackage) await writeFile(packageJsonPath, originalPackage);
  }
}
