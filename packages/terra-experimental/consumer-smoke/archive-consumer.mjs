import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { constants } from 'node:fs';
import { copyFile, mkdtemp, mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const packageRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const projectRoot = resolve(packageRoot, '../..');
const outputArg = process.argv.indexOf('--pack-to');
if (outputArg !== -1 && (!process.argv.includes('--browser') || !process.argv[outputArg + 1] || process.argv[outputArg + 1].startsWith('--'))) {
  throw new Error('--pack-to requires --browser and an existing destination directory');
}
const npmCli = process.env.npm_execpath;
if (!npmCli) throw new Error('Run this smoke through npm run test:archive-consumer.');
const tempRoot = await mkdtemp(join(tmpdir(), 'terra-archive-consumer-'));
const consumerRoot = join(tempRoot, 'consumer');
const packedRoot = join(tempRoot, 'packed');

function runNpm(args, cwd) {
  return execFileSync(process.execPath, [npmCli, ...args], {
    cwd,
    encoding: 'utf8',
    env: { ...process.env, npm_config_offline: 'true' },
    stdio: ['ignore', 'pipe', 'inherit'],
  });
}

try {
  await mkdir(consumerRoot, { recursive: true });
  await mkdir(packedRoot, { recursive: true });
  const packJson = runNpm(['pack', '--json', '--pack-destination', packedRoot], packageRoot);
  const packInfo = JSON.parse(packJson)[0];
  const archivePath = join(packedRoot, packInfo.filename);
  const integrity = 'sha512-' + createHash('sha512').update(await readFile(archivePath)).digest('base64');
  assert.equal(integrity, packInfo.integrity, 'packed file integrity');
  const packedPaths = packInfo.files.map((file) => file.path).sort();
  const packageManifest = JSON.parse(await readFile(join(packageRoot, 'package.json'), 'utf8'));
  assert.equal(packInfo.name, '@realityfork/terra');
  assert.equal(packInfo.version, packageManifest.version);
  for (const entry of Object.values(packageManifest.exports)) {
    for (const target of [entry.import, entry.types]) assert.ok(packedPaths.includes(target.slice(2)), target);
  }
  const { files, ...metadata } = packageManifest;
  assert.equal(packageManifest.license, 'MIT');
  assert.deepEqual(
    packedPaths,
    [...files, 'package.json'].sort(),
    'the archive must contain exactly the generated explicit files allowlist plus package.json',
  );
  assert.deepEqual(Object.keys(packageManifest.dependencies ?? {}), [], 'runtime dependencies must remain bundled/local-relative');
  assert.deepEqual(packageManifest.peerDependencies, { '@webgpu/types': '^0.1.74' });
  // The files list is checked against the actual package above. Two migration
  // guides mention other engines by name, but no dependency or export may do so.
  assert.doesNotMatch(JSON.stringify(metadata), /three|pixi/i, 'package metadata must not declare Three/Pixi');
  assert.ok(packedPaths.includes('dist/index.d.ts'));
  assert.ok(packedPaths.includes('dist/terra/index.js'));
  assert.ok(packedPaths.includes('dist/terra/viewer/geometry/viewer-attribute-aware-lod-worker-entry.js'));
  assert.ok(packedPaths.includes('dist/LICENSE'));
  assert.ok(packedPaths.includes('dist/THIRD_PARTY_NOTICES.md'));
  assert.ok(!packedPaths.some(path => path.startsWith('examples/')), 'archive must contain library and types');
  assert.ok(!packedPaths.some((path) => /^(?:src|tests|consumer-smoke)\//.test(path)), 'archive must not include source or tests');
  assert.deepEqual(packedPaths.filter(path => /three|pixi/i.test(path)), [
    'dist/agent-kit/docs/agent/recipes/migrate-pixi.md',
    'dist/agent-kit/docs/agent/recipes/migrate-three.md',
  ], 'only the two migration guides may have Three/Pixi filenames');

  const localWebGpuTypes = resolve(projectRoot, 'node_modules/@webgpu/types');
  await stat(join(localWebGpuTypes, 'package.json'));
  const typePackJson = execFileSync(process.execPath, [npmCli, 'pack', '--json', '--ignore-scripts', '--pack-destination', packedRoot], {
    cwd: localWebGpuTypes,
    encoding: 'utf8',
    env: { ...process.env, npm_config_offline: 'true' },
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  const typeArchivePath = join(packedRoot, JSON.parse(typePackJson)[0].filename);
  await stat(typeArchivePath);
  const webGpuTypesSpec = 'file:' + relative(consumerRoot, typeArchivePath).replaceAll('\\', '/');
  const archiveSpec = 'file:' + relative(consumerRoot, archivePath).replaceAll('\\', '/');
  const consumerPackage = {
    name: 'terra-archive-consumer-smoke',
    version: '0.0.0',
    private: true,
    type: 'module',
    dependencies: {
      '@webgpu/types': webGpuTypesSpec,
      '@realityfork/terra': archiveSpec,
    },
  };
  await writeFile(join(consumerRoot, 'package.json'), JSON.stringify(consumerPackage, null, 2) + '\n');
  await mkdir(join(consumerRoot, 'examples'), { recursive: true });
  const exampleSource = await readFile(join(packageRoot, 'consumer-smoke/fixtures/two-static-scenes.ts'), 'utf8');
  await writeFile(join(consumerRoot, 'examples/two-static-scenes.ts'), exampleSource);
  const fixtureDirectory = join(consumerRoot, 'consumer-smoke/fixtures');
  await mkdir(fixtureDirectory, { recursive: true });
  await copyFile(join(packageRoot, 'consumer-smoke/fixtures/two-dynamic-patch-gi-lights.ts'),
    join(fixtureDirectory, 'two-dynamic-patch-gi-lights.ts'));
  const lodExample = await readFile(join(packageRoot, 'consumer-smoke/fixtures/gpu-lod-camera.ts'), 'utf8');
  await writeFile(join(consumerRoot, 'examples/gpu-lod-camera.ts'), lodExample);
  const hdrExample = await readFile(join(packageRoot, 'consumer-smoke/fixtures/local-rgbe-diffuse.ts'), 'utf8');
  await writeFile(join(consumerRoot, 'examples/local-rgbe-diffuse.ts'), hdrExample);
  await writeFile(join(consumerRoot, 'tsconfig.json'), JSON.stringify({
    compilerOptions: {
      target: 'ES2022',
      module: 'NodeNext',
      moduleResolution: 'NodeNext',
      strict: true,
      skipLibCheck: false,
      noEmit: true,
      types: ['@webgpu/types'],
      lib: ['ES2022', 'DOM'],
    },
    files: ['./consumer-smoke/consumer.mts', './examples/two-static-scenes.ts', './examples/gpu-lod-camera.ts', './examples/local-rgbe-diffuse.ts'],
    include: [],
  }, null, 2) + '\n');
  // Compile this subpath alone so root/render declarations cannot supply ambient GPU types.
  await writeFile(join(consumerRoot, 'browser-graphics.mts'), "export { requestTerraBrowserGraphics } from '@realityfork/terra/browser-graphics';\n");
  await writeFile(join(consumerRoot, 'tsconfig.graphics.json'), JSON.stringify({
    extends: './tsconfig.json', compilerOptions: { types: [] }, files: ['./browser-graphics.mts'],
  }));
  const consumerSource = await readFile(join(packageRoot, 'consumer-smoke/index.ts'), 'utf8');
  await mkdir(join(consumerRoot, 'consumer-smoke'), { recursive: true });
  await writeFile(join(consumerRoot, 'consumer-smoke/consumer.mts'), consumerSource);
  const runtimeSource = [
    "import assert from 'node:assert/strict';",
    "import { fileURLToPath } from 'node:url';",
    "import { dirname, resolve, sep } from 'node:path';",
    "import { createApp } from '@realityfork/terra/runtime';",
    "import { createTerraEcsWorld, defineTerraComponent } from '@realityfork/terra/ecs';",
    "const app = createApp({ fixedStep: 0.025 });",
    "const world = app.root.own(createTerraEcsWorld(), world => world.dispose());",
    "const entity = world.createEntity();",
    "const position = defineTerraComponent('position');",
    "world.set(entity, position, 0);",
    "app.use({ id: 'movement', install({ system }) {",
    "  system({ id: 'move', phase: 'fixed', run: () => world.set(entity, position, world.get(entity, position) + 1) });",
    "} });",
    "app.step(0.05);",
    "assert.equal(world.get(entity, position), 2);",
    "app.dispose();",
    "const { createFrameCapture } = await import('@realityfork/terra/performance');",
    "assert.equal(createFrameCapture().report().frames, 0);",
    "const render = await import('@realityfork/terra/render');",
    "assert.equal(typeof render.createTerraStaticGlbRenderer, 'function');",
    "assert.equal('createApp' in render, false);",
    "const terra = await import('@realityfork/terra');",
    "assert.equal(render.createTerraStaticGlbRenderer, terra.createTerraStaticGlbRenderer);",
    "assert.equal(typeof terra.createTerraSceneInstancePresentation, 'function');",
    "assert.equal(render.createTerraPlane().indices.length, 6);",
    "assert.equal(render.createTerraBox().indices.length, 36);",
    "assert.equal(render.createTerraSphere({ segments: 8, rings: 4 }).indices.length, 144);",
    "assert.equal(render.createTerraPbrMaterial().pbrMetallicRoughness.metallicFactor, 0);",
    "assert.equal(createApp, terra.createApp);",
    "assert.equal('createTerraCharacterModule' in render, false);",
    "const collision = terra.createTerraStaticCollision([-5,0,-5, 5,0,-5, 0,0,5], [0,1,2]);",
    "const character = terra.createTerraCharacterController({collision, feet:[0,0,0]});",
    "const game = createApp({fixedStep:0.025});",
    "game.use(terra.createTerraCharacterModule({controller:character,input:()=>({movement:[1,0]})}));",
    "game.step(0.025);",
    "assert.equal(character.state.feet[0], 0.125);",
    "assert.equal(character.state.grounded, true);",
    "game.dispose();",
    "assert.equal(typeof terra.createTerraTerrain, 'function');",
    "assert.equal(typeof terra.createTerraTerrainModule, 'function');",
    "assert.equal('createTerraTerrainModule' in render, false);",
    "const terrainGrid = render.createTerraTerrainClipmap({gridOrigin:[0,0,0],spacing:1,cells:16,levels:2,domain:{minX:0,minZ:0,maxX:32,maxZ:32}});",
    "assert.ok(terrainGrid.update([16,0,16],1,()=>0).indices.length > 0);",
    "const packageUrl = import.meta.resolve('@realityfork/terra');",
    "const packagePath = fileURLToPath(packageUrl);",
    "const installedRoot = resolve(dirname(fileURLToPath(import.meta.url)), 'node_modules/@realityfork/terra');",
    "assert.ok(packagePath.startsWith(installedRoot + sep), 'ESM import must resolve inside the installed archive');",
    "assert.ok(!/[/\\\\]src[/\\\\]terra[/\\\\]/.test(packagePath), 'ESM import must not resolve to repository source');",
    "for (const name of ['Node','parseGLB','resolveLocalGltfFilesToGlb','resolveGltfFileListPackage','createTerraMaskAlphaMipChain','clusterTriangleMesh','createClusterCullGpuResources','createClusterIndexCompactionResources','createClusterIndexWorkgroupCompactionResources','createGltfGpuSkinningDeformer','createGltfPunctualLightGpuBuffer','prepareGltfPunctualLightGpuData','evaluateGltfPunctualPbrDirectSum','SsaoGpuPass','validateSsaoGpuSize','createTerraBloomGpuResources','createEdgeAaGpuPass','validateEdgeAaGpuConfig','validateEdgeAaLdrPixels','createGpuTimingProfiler','createTerraPatchDiffuseGiGpuPass','validateTerraPatchGiGpuCapacity']) assert.equal(typeof terra[name], 'function', name);",
    "assert.equal(typeof terra.projectTerraRgbeDiffuseEnvironment, 'function');",
    "const hdr = [...new TextEncoder().encode('#?RADIANCE\\nFORMAT=32-bit_rle_rgbe\\n\\n-Y 4 +X 8\\n')];",
    "for (let row = 0; row < 4; row++) hdr.push(2,2,0,8,136,64,136,96,136,128,136,128);",
    "const sh = terra.projectTerraRgbeDiffuseEnvironment(new Uint8Array(hdr));",
    "assert.ok(sh.coefficients instanceof Float64Array && sh.coefficients.length === 27 && sh.coefficients[0] > 0);",
    "assert.equal(typeof terra.TERRA_PBR_LIGHTING_WGSL, 'string');",
    "assert.equal(typeof terra.TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX, 'string');",
    "console.log('PASS isolated archive Node ESM import');",
  ].join('\n') + '\n';
  await writeFile(join(consumerRoot, 'runtime.mjs'), runtimeSource);

  runNpm(['install', '--offline', '--ignore-scripts', '--no-package-lock', '--no-audit', '--no-fund'], consumerRoot);
  const installedPackageRoot = join(consumerRoot, 'node_modules/@realityfork/terra');
  await stat(join(installedPackageRoot, 'dist/terra/index.js'));
  await stat(join(installedPackageRoot, 'dist/index.d.ts'));
  const agentKit = join(installedPackageRoot, 'dist/agent-kit');
  const agentMap = await readFile(join(agentKit, 'docs/agent/index.md'), 'utf8');
  await stat(join(agentKit, 'docs/agent/scenarios.md'));
  await stat(join(agentKit, '.agents/skills/terra-project/SKILL.md'));
  const manifest = JSON.parse(await readFile(join(installedPackageRoot, 'package.json'), 'utf8'));
  const documented = Array.from(agentMap.matchAll(/^\| `(@realityfork\/terra[^`]*)` \|/gm), match => match[1]);
  const publicImports = Object.keys(manifest.exports).map(key => manifest.name + key.slice(1));
  assert.deepEqual(documented.sort(), publicImports.sort(), 'Keep the agent map aligned with package exports');
  const bundledCode = join(agentKit, 'docs/agent/code');
  const agentExamples = join(consumerRoot, 'agent-examples');
  await mkdir(agentExamples);
  const recipeFiles = (await readdir(bundledCode)).filter(name => name.endsWith('.ts'));
  assert.ok(recipeFiles.includes('fixed-step.ts') && recipeFiles.includes('first-frame.ts') && recipeFiles.includes('rigid-group.ts'));
  await Promise.all(recipeFiles.map(name => copyFile(join(bundledCode, name), join(agentExamples, name))));
  for (const file of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) {
    assert.equal(await readFile(join(installedPackageRoot, 'dist', file), 'utf8'),
      await readFile(join(projectRoot, file), 'utf8'));
  }
  await assert.rejects(stat(join(installedPackageRoot, 'src')));
  // Exercise the installed client's actual default Worker factory. A stub records
  // its resolved URL without requiring browser WebGPU or starting a real Worker.
  const workerClientPath = join(installedPackageRoot, 'dist/terra/viewer/geometry/viewer-attribute-aware-lod-worker.js');
  const { ViewerAttributeAwareLodWorkerClient } = await import(pathToFileURL(workerClientPath).href);
  let workerUrl;
  const previousWorker = globalThis.Worker;
  globalThis.Worker = class {
    constructor(url, options) {
      workerUrl = url;
      assert.equal(options.type, 'module');
    }
    postMessage() { queueMicrotask(() => this.onerror?.({ message: 'test worker stopped' })); }
    terminate() {}
  };
  try {
    const client = new ViewerAttributeAwareLodWorkerClient();
    await assert.rejects(client.prepare({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
      attributes: {},
    }, { targetTriangleCounts: [1] }), /test worker stopped/);
    client.dispose();
    assert.ok(workerUrl instanceof URL);
    assert.equal(fileURLToPath(workerUrl), join(installedPackageRoot, 'dist/terra/viewer/geometry/viewer-attribute-aware-lod-worker-entry.js'));
    await stat(fileURLToPath(workerUrl));
  } finally {
    if (previousWorker === undefined) delete globalThis.Worker;
    else globalThis.Worker = previousWorker;
  }
  execFileSync(process.execPath, [
    resolve(projectRoot, 'node_modules/typescript/bin/tsc'),
    '-p', join(consumerRoot, 'tsconfig.json'),
  ], { cwd: consumerRoot, stdio: 'inherit' });
  execFileSync(process.execPath, [join(consumerRoot, 'runtime.mjs')], { cwd: consumerRoot, stdio: 'inherit' });
  execFileSync(process.execPath, [resolve(projectRoot, 'node_modules/typescript/bin/tsc'), '-p', 'tsconfig.graphics.json'],
    { cwd: consumerRoot, stdio: 'inherit' });
  const agentOutput = join(consumerRoot, 'agent-output');
  execFileSync(process.execPath, [
    resolve(projectRoot, 'node_modules/typescript/bin/tsc'), '--strict', '--target', 'ES2022',
    '--module', 'NodeNext', '--lib', 'ES2022,DOM', '--types', '@webgpu/types', '--outDir', agentOutput,
    ...recipeFiles.map(name => join(agentExamples, name)),
  ], { cwd: consumerRoot, stdio: 'inherit' });
  const { runFixedStepSessions } = await import(pathToFileURL(join(agentOutput, 'fixed-step.js')).href);
  assert.deepEqual(runFixedStepSessions(), [0.2, 0.2]);
  const { inspectWorldCut } = await import(pathToFileURL(join(agentOutput, 'world-cut.js')).href);
  assert.deepEqual(inspectWorldCut(), {
    far: { desired: ['coarse'], drawn: ['coarse'] },
    nearPending: { desired: ['west', 'east'], drawn: ['coarse'] },
    nearReady: { desired: ['west', 'east'], drawn: ['west', 'east'] },
    retreat: { desired: ['coarse'], drawn: ['coarse'] },
  });
  const kitChecks = join(consumerRoot, 'agent-kit.mjs');
  await copyFile(join(packageRoot, 'consumer-smoke/fixtures/agent-kit.mjs'), kitChecks);
  execFileSync(process.execPath, [kitChecks], { cwd: consumerRoot, stdio: 'inherit' });
  const gameRecipes = join(consumerRoot, 'game-recipes.mjs');
  await copyFile(join(packageRoot, 'consumer-smoke/fixtures/game-recipes.mjs'), gameRecipes);
  execFileSync(process.execPath, [gameRecipes], { cwd: consumerRoot, stdio: 'inherit' });
  console.log('PASS offline archive consumer: NodeNext types, ESM imports and agent recipes');
  if (process.argv.includes('--browser') || process.argv.includes('--demo')) {
    const { runBrowserConsumer } = await import('./browser-consumer.mjs');
    await runBrowserConsumer({ consumerRoot, projectRoot, bundledCode, demo: process.argv.includes('--demo'),
      software: process.argv.includes('--software'), soak: process.argv.includes('--soak'), channel: process.env.TERRA_BROWSER_CHANNEL });
  }
  if (outputArg !== -1) {
    const directory = resolve(process.env.INIT_CWD ?? process.cwd(), process.argv[outputArg + 1]);
    const destination = join(directory, packInfo.filename);
    await copyFile(archivePath, destination, constants.COPYFILE_EXCL);
    console.log('Verified package:', destination, integrity);
  }
} finally {
  await rm(tempRoot, { recursive: true, force: true });
}
