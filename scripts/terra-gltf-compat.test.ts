import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { classifyTerraFailure, compareAsset, createExternalResourceFunction, discoverAssets } from './terra-gltf-compat.ts';
import { GltfSkinnedSceneError } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';

function minimalGlb(overrides: Record<string, unknown> = {}): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0' },
    nodes: [],
    meshes: [],
    skins: [],
    scenes: [{ nodes: [] }],
    scene: 0,
    ...overrides,
  }));
  const chunkLength = (json.byteLength + 3) & ~3;
  const bytes = new Uint8Array(20 + chunkLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, bytes.byteLength, true);
  view.setUint32(12, chunkLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20);
  bytes.set(json, 20);
  return bytes;
}

test('marks known subset rejections separately from invalid data and API misuse', () => {
  assert.equal(classifyTerraFailure(new GltfSkinnedSceneError('at least one skin is required')).status, 'expected-unsupported');
  assert.equal(classifyTerraFailure(new GltfSkinnedSceneError('COLOR_0 is outside this adapter\'s supported subset')).status, 'expected-unsupported');
  assert.equal(classifyTerraFailure(new StaticMeshError('primitive uses unsupported mode 1; TRIANGLES required')).status, 'expected-unsupported');
  assert.equal(classifyTerraFailure(new GltfSkinnedSceneError('asset.minVersion must not exceed asset.version')).status, 'import-error');
  assert.equal(classifyTerraFailure(new StaticMeshError('accessor index out of range')).status, 'import-error');
  assert.equal(classifyTerraFailure(new Error('adapter setup failed')).status, 'import-error');
});

test('compares a local fixture using a mock validator without installing it', async () => {
  const root = await mkdtemp(join(tmpdir(), 'terra-gltf-compat-'));
  const assetPath = join(root, 'minimal.glb');
  const bytes = minimalGlb();
  await writeFile(assetPath, bytes);
  let validatorCalled = false;
  try {
    const result = await compareAsset(assetPath, {
      async validateBytes(received, options) {
        validatorCalled = true;
        assert.deepEqual(received, bytes);
        assert.equal(options?.format, 'glb');
        assert.equal(options?.writeTimestamp, false);
        assert.equal(options?.maxIssues, 0);
        assert.equal(options?.uri, 'minimal.glb');
        assert.equal(options?.externalResourceFunction, undefined);
        return { issues: { numErrors: 0, numWarnings: 0 } };
      },
    });
    assert.equal(validatorCalled, true);
    assert.equal(result.asset, 'minimal.glb');
    assert.match(result.sha256 as string, /^[0-9a-f]{64}$/);
    assert.deepEqual(result.terra, {
      staticScene: { status: 'supported' },
      skinnedScene: {
        status: 'expected-unsupported',
        error: 'at least one skin is required',
        errorType: 'GltfSkinnedSceneError',
      },
    });
    assert.deepEqual((result.validator as { issues: unknown }).issues, { numErrors: 0, numWarnings: 0 });
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('classifies actual importer subset failures apart from malformed GLB errors', async () => {
  const root = await mkdtemp(join(tmpdir(), 'terra-gltf-compat-classify-'));
  const validator = { async validateBytes() { return { issues: { numErrors: 0 } }; } };
  try {
    const malformedPath = join(root, 'malformed.glb');
    await writeFile(malformedPath, minimalGlb({ asset: { version: 'broken' } }));
    const malformed = await compareAsset(malformedPath, validator);
    const malformedTerra = malformed.terra as Record<string, { status: string }>;
    assert.equal(malformedTerra.staticScene.status, 'import-error');
    assert.equal(malformedTerra.skinnedScene.status, 'import-error');

    const skinPath = join(root, 'skin.glb');
    await writeFile(skinPath, minimalGlb({ skins: [{}] }));
    const skin = await compareAsset(skinPath, validator);
    const skinTerra = skin.terra as Record<string, { status: string; error?: string }>;
    assert.equal(skinTerra.staticScene.status, 'expected-unsupported');
    assert.match(skinTerra.staticScene.error ?? '', /skins are unsupported/);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('discovers only local glTF and GLB inputs recursively', async () => {
  const root = await mkdtemp(join(tmpdir(), 'terra-gltf-compat-files-'));
  try {
    await mkdir(join(root, 'nested'));
    await writeFile(join(root, 'b.gltf'), '{}');
    await writeFile(join(root, 'nested', 'a.glb'), minimalGlb());
    await writeFile(join(root, 'ignore.bin'), new Uint8Array([1]));
    assert.deepEqual(await discoverAssets(root), [join(root, 'b.gltf'), join(root, 'nested', 'a.glb')]);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('external glTF resources stay local and cannot escape through traversal or symlinks', async (context) => {
  const root = await mkdtemp(join(tmpdir(), 'terra-gltf-compat-uri-'));
  const assetDirectory = join(root, 'model');
  const assetPath = join(assetDirectory, 'scene.gltf');
  const insidePath = join(assetDirectory, 'buffer.bin');
  const outsidePath = join(root, 'outside.bin');
  try {
    await mkdir(assetDirectory);
    await writeFile(assetPath, '{}');
    await writeFile(insidePath, new Uint8Array([1, 2, 3]));
    await writeFile(outsidePath, new Uint8Array([4, 5, 6]));
    const readExternal = createExternalResourceFunction(assetPath);
    assert.deepEqual(await readExternal('buffer.bin'), new Uint8Array([1, 2, 3]));
    await assert.rejects(readExternal('../outside.bin'), /escapes the asset directory/);
    await assert.rejects(readExternal('..%2Foutside.bin'), /escapes the asset directory/);
    await assert.rejects(readExternal('https://example.invalid/buffer.bin'), /network or non-file URI/);
    await assert.rejects(readExternal('file:///outside.bin'), /network or non-file URI/);
    await assert.rejects(readExternal('data:application/octet-stream;base64,AA=='), /network or non-file URI/);
    await assert.rejects(readExternal('\\\\server\\share\\buffer.bin'), /network or non-file URI/);

    const linkPath = join(assetDirectory, 'linked.bin');
    try {
      await symlink(outsidePath, linkPath, 'file');
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code === 'EPERM' || code === 'EACCES' || code === 'ENOTSUP') {
        context.skip('Host does not permit creating a symlink for the containment check');
        return;
      }
      throw error;
    }
    await assert.rejects(readExternal('linked.bin'), /escapes the asset directory/);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('passes the official validator local external-resource callback shape for glTF JSON', async () => {
  const root = await mkdtemp(join(tmpdir(), 'terra-gltf-compat-json-'));
  const assetPath = join(root, 'scene.gltf');
  try {
    await writeFile(assetPath, '{}');
    await writeFile(join(root, 'buffer.bin'), new Uint8Array([7]));
    let called = false;
    const result = await compareAsset(assetPath, {
      async validateBytes(bytes, options) {
        called = true;
        assert.deepEqual(bytes, new TextEncoder().encode('{}'));
        assert.equal(options?.format, 'gltf');
        assert.equal(options?.writeTimestamp, false);
        assert.equal(options?.maxIssues, 0);
        assert.equal(options?.uri, 'scene.gltf');
        assert.deepEqual(
          await options?.externalResourceFunction?.('buffer.bin'),
          new Uint8Array([7]),
        );
        return { issues: { numErrors: 0, numWarnings: 1 } };
      },
    });
    assert.equal(called, true);
    assert.equal((result.validator as { status: string }).status, 'completed');
    assert.equal(((result.terra as Record<string, { status: string }>).staticScene).status, 'unsupported-format');
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
