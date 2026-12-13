import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, extname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ensureOutputRootDirectory, resolveManifestKey } from './manifest-path.mjs';
import { stageAgentKit } from './agent-kit.mjs';

const packageRoot = dirname(fileURLToPath(import.meta.url));
const projectRoot = resolve(packageRoot, '../..');
const outputRoot = join(packageRoot, 'dist');
const legacyTerraModules = [
  'animation-player', 'animation',
  'cluster-cull-gpu', 'cluster-hierarchy-visibility', 'cluster-hierarchy',
  'cluster-index-compaction-workgroup', 'cluster-index-compaction', 'cluster-visibility',
  'device', 'diffuse-ibl-shader', 'diffuse-ibl', 'frustum', 'glb', 'gltf-accessor',
  'gltf-animated-scene', 'gltf-animation', 'gltf-cluster-scene', 'gltf-compute-skinning',
  'gltf-cpu-skinning', 'gltf-images', 'gltf-materials', 'gltf-scene', 'gltf-skinned-scene',
  'gltf-skinning-gpu', 'gltf-skinning', 'gltf-static-mesh', 'gltf-static-scene',
  'gltf-tangents', 'gltf-textured-scene', 'index', 'lod', 'mesh-clusters',
  'mesh-lod-preparation', 'mesh-simplify-representative-bound', 'mesh-simplify',
  'normal-transform', 'pbr-lighting', 'pbr', 'scene-graph', 'texture',
];
const legacyGeneratedKeys = [
  'index.d.ts', 'math.d.ts', 'math.js',
  ...legacyTerraModules.flatMap((name) => ['terra/' + name + '.d.ts', 'terra/' + name + '.js']),
].sort();
const legacyGeneratedKeySet = new Set(legacyGeneratedKeys);
const manifestPath = join(packageRoot, '.terra-generated-dist.json');
const compilerPath = join(projectRoot, 'node_modules/typescript/bin/tsc');
const compilerPackage = JSON.parse(await readFile(join(projectRoot, 'node_modules/typescript/package.json'), 'utf8'));
const [major, minor] = compilerPackage.version.split('.').map(Number);
if (major < 5 || (major === 5 && minor < 7)) {
  throw new Error('Terra package build needs TypeScript 5.7+ for rewriteRelativeImportExtensions.');
}

async function walk(directory) {
  let entries;
  try {
    entries = await readdir(directory, { withFileTypes: true });
  } catch (error) {
    if (error?.code === 'ENOENT') return [];
    throw error;
  }
  const files = [];
  for (const entry of entries) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) files.push(...await walk(path));
    else if (entry.isFile()) files.push(path);
    else throw new Error('Unexpected non-file package output: ' + path);
  }
  return files.sort();
}

function relativeKey(root, file) {
  return relative(root, file).replaceAll('\\', '/');
}



function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

async function getFileMap(root) {
  const files = await walk(root);
  const map = new Map();
  for (const file of files) {
    map.set(relativeKey(root, file), await readFile(file));
  }
  return map;
}

function sortedPackageFileList(files) {
  return [
    'README.md',
    ...[...files.keys()].map((key) => 'dist/' + key),
  ].sort();
}

function sameStrings(left, right) {
  return Array.isArray(left) && left.length === right.length && left.every((value, index) => value === right[index]);
}

async function verifyEmittedFiles(stagingRoot) {
  const declarationFiles = (await walk(stagingRoot)).filter((path) => path.endsWith('.d.ts'));
  const declarationImport = /(\bfrom\s*|\bimport\s*\(\s*)(['"])(\.{1,2}\/[^'"]+)\.ts\2/g;
  const unrewrittenImport = /\b(?:from\s*|import\s*\(\s*)['"]\.{1,2}\/[^'"]+\.ts['"]/;
  for (const path of declarationFiles) {
    const source = await readFile(path, 'utf8');
    const rewritten = source.replace(declarationImport, '$1$2$3.js$2');
    if (unrewrittenImport.test(rewritten)) {
      throw new Error('Unrewritten relative .ts declaration import in ' + relative(stagingRoot, path));
    }
    if (rewritten !== source) await writeFile(path, rewritten, 'utf8');
  }

  for (const entry of ['index', 'render']) {
    await writeFile(join(stagingRoot, entry + '.d.ts'),
      `/// <reference types="@webgpu/types" />\nexport * from './terra/${entry}.js';\n`,
      'utf8');
  }

  // TypeScript preserves Vite raw shader imports. Emit self-contained ESM
  // shader modules so installed Terra works without Vite's loader.
  const sourceRoot = join(projectRoot, 'src');
  const initialRuntime = (await walk(stagingRoot)).filter(path => extname(path) === '.js');
  for (const path of initialRuntime) {
    const source = await readFile(path, 'utf8');
    const rawImports = [...source.matchAll(/\bfrom\s+(['"])(\.{1,2}\/[^'"]+\.wgsl)\?raw\1/g)];
    // TypeScript rewrites imports but preserves Worker URLs.
    const workerUrls = /\bnew URL\((['"])(\.{1,2}\/[^'"]+-worker-entry)\.ts\1,\s*import\.meta\.url\)/g;
    const sourceDir = resolve(sourceRoot, dirname(relative(stagingRoot, path)));
    let output = source;
    for (const [url, quote, workerEntry] of source.matchAll(workerUrls)) {
      const specifier = workerEntry + '.js';
      const key = relativeKey(stagingRoot, resolve(dirname(path), specifier));
      const stagedWorker = resolveManifestKey(stagingRoot, key);
      if (!(await stat(stagedWorker)).isFile()) throw new Error('Invalid staged Worker entry: ' + key);
      output = output.replace(url, 'new URL(' + quote + specifier + quote + ', import.meta.url)');
    }
    for (const match of rawImports) {
      const specifier = match[2];
      const shaderSource = resolve(sourceDir, specifier);
      if (relativeKey(sourceRoot, shaderSource).startsWith('../')) throw new Error('WGSL source escapes the package source root');
      const target = resolveManifestKey(stagingRoot, relativeKey(stagingRoot, resolve(dirname(path), specifier + '.js')));
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, 'export default ' + JSON.stringify(await readFile(shaderSource, 'utf8')) + ';\n', 'utf8');
      output = output.replace(match[0], 'from ' + match[1] + specifier + '.js' + match[1]);
    }
    if (output !== source) await writeFile(path, output, 'utf8');
  }
  const runtimeFiles = (await walk(stagingRoot)).filter((path) => extname(path) === '.js');
  const moduleSpecifier = /\bfrom\s*(['"])([^'"]+)\1|\bimport\s*\(\s*(['"])([^'"]+)\3\s*\)|\bimport\s*(['"])([^'"]+)\5/g;
  const forbiddenRuntimeImport = /(?:from\s*|import\s*(?:\(\s*)?)['"][^'"]*(?:three|pixi)[^'"]*['"]/i;
  for (const path of runtimeFiles) {
    const source = await readFile(path, 'utf8');
    if (forbiddenRuntimeImport.test(source)) {
      throw new Error('Three/Pixi runtime import found in ' + relative(stagingRoot, path));
    }
    for (const match of source.matchAll(moduleSpecifier)) {
      const specifier = match[2] ?? match[4] ?? match[6];
      if (!specifier.startsWith('.')) {
        throw new Error('Unexpected external runtime import ' + specifier + ' in ' + relative(stagingRoot, path));
      }
      const resolved = resolve(dirname(path), specifier);
      const info = await stat(resolved);
      if (!info.isFile()) throw new Error('Runtime import does not resolve to a file: ' + specifier);
    }
  }
}

async function readPreviousManifest() {
  try {
    const text = await readFile(manifestPath, 'utf8');
    const value = JSON.parse(text);
    if (value.format !== 'terra-generated-dist-v1' || !value.files || typeof value.files !== 'object' ||
        Array.isArray(value.files) || !Array.isArray(value.packageFiles)) {
      throw new Error('Invalid Terra output manifest; refusing to prune package files.');
    }
    return value;
  } catch (error) {
    if (error?.code === 'ENOENT') return undefined;
    throw error;
  }
}

const stagingRoot = await mkdtemp(join(packageRoot, '.terra-stage-'));
const stagedOutput = join(stagingRoot, 'dist');
try {
  execFileSync(process.execPath, [compilerPath, '-p', join(packageRoot, 'tsconfig.build.json'), '--outDir', stagedOutput], {
    cwd: projectRoot,
    stdio: 'inherit',
  });
  await verifyEmittedFiles(stagedOutput);
  for (const file of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) {
    await writeFile(join(stagedOutput, file), await readFile(join(projectRoot, file)));
  }

  await stageAgentKit(projectRoot, stagedOutput);
  const stagedFiles = await getFileMap(stagedOutput);
  const packageFiles = sortedPackageFileList(stagedFiles);
  const stagedHashes = Object.fromEntries([...stagedFiles].map(([key, bytes]) => [key, sha256(bytes)]));
  await ensureOutputRootDirectory(outputRoot);
  const packageJsonPath = join(packageRoot, 'package.json');
  const packageJson = JSON.parse(await readFile(packageJsonPath, 'utf8'));
  const previousManifest = await readPreviousManifest();
  const existingFiles = await getFileMap(outputRoot);
  let previousHashes;

  if (previousManifest) {
    if (!sameStrings(packageJson.files, previousManifest.packageFiles)) {
      throw new Error('package.json files list differs from the generated manifest; refusing to overwrite user metadata.');
    }
    previousHashes = previousManifest.files;
    for (const [key, hash] of Object.entries(previousHashes)) {
      resolveManifestKey(outputRoot, key);
      if (typeof hash !== 'string' || !/^[a-f0-9]{64}$/.test(hash)) {
        throw new Error('Invalid generated file hash in manifest: ' + key);
      }
    }
  } else {
    const initialFiles = ['README.md', 'dist/**'];
    const currentPackageFiles = Array.isArray(packageJson.files) ? [...packageJson.files].sort() : [];
    const cleanGeneratedCheckout = existingFiles.size === 0 && sameStrings(currentPackageFiles, packageFiles);
    if (!cleanGeneratedCheckout && !sameStrings(currentPackageFiles, initialFiles)) {
      throw new Error('Package files list matches neither bootstrap metadata nor a clean build; refusing migration.');
    }
    if (resolve(outputRoot) !== resolve(packageRoot, 'dist')) {
      throw new Error('Legacy migration path check failed; refusing to adopt generated output.');
    }
    const recognizedLegacyFiles = [...existingFiles.keys()].filter((key) => legacyGeneratedKeySet.has(key)).sort();
    if (recognizedLegacyFiles.length > 0 && !sameStrings(recognizedLegacyFiles, legacyGeneratedKeys)) {
      throw new Error('Legacy dist does not match the previously verified exact output file list; unknown files are preserved.');
    }
    previousHashes = {};
    for (const key of recognizedLegacyFiles) {
      previousHashes[key] = sha256(existingFiles.get(key));
    }
    // Extra unrecognized files are not adopted or deleted; the package whitelist
    // below keeps them out of npm pack.

  }

  for (const [key, bytes] of existingFiles) {
    const recordedHash = previousHashes[key];
    if (recordedHash !== undefined && sha256(bytes) !== recordedHash) {
      throw new Error('Previously generated output was modified; refusing to overwrite/delete: dist/' + key);
    }
    if (recordedHash === undefined && stagedFiles.has(key)) {
      throw new Error('A user-owned file conflicts with new package output; refusing to overwrite: dist/' + key);
    }
  }

  const staleKeys = Object.keys(previousHashes).filter((key) => !stagedFiles.has(key));
  await ensureOutputRootDirectory(outputRoot);
  // Publication is intentionally non-atomic: interruption can leave a partial dist,
  // which the next run detects through the manifest hashes before overwriting owned files.
  for (const [key, bytes] of stagedFiles) {
    // Packing an unchanged checkout may coincide with readers of the built library.
    if (existingFiles.get(key)?.equals(bytes)) continue;
    const destination = resolveManifestKey(outputRoot, key);
    await mkdir(dirname(destination), { recursive: true });
    await writeFile(destination, bytes);
  }
  for (const key of staleKeys) {
    const stalePath = resolveManifestKey(outputRoot, key);
    try {
      const current = await readFile(stalePath);
      if (sha256(current) !== previousHashes[key]) {
        throw new Error('Generated output changed during synchronization; refusing to remove: dist/' + key);
      }
      await rm(stalePath);
    } catch (error) {
      if (error?.code !== 'ENOENT') throw error;
    }
  }

  if (!sameStrings(packageJson.files, packageFiles)) {
    packageJson.files = packageFiles;
    await writeFile(packageJsonPath, JSON.stringify(packageJson, null, 2) + '\n', 'utf8');
  }
  const manifest = { format: 'terra-generated-dist-v1', files: stagedHashes, packageFiles };
  await writeFile(manifestPath, JSON.stringify(manifest, null, 2) + '\n', 'utf8');
  const prunedCount = staleKeys.length;
  // npm pack --json reserves stdout for its machine-readable result.
  console.error('Built Terra ESM package with TypeScript ' + compilerPackage.version);
  console.error('Generated files: ' + stagedFiles.size + '; stale owned files pruned: ' + prunedCount + '.');
  console.error('Exact npm files whitelist generated; Terra ECS is available through the optional ECS entry.');
} finally {
  await rm(stagingRoot, { recursive: true, force: true });
}
