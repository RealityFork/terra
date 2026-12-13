import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  GltfFileListPackageError,
  resolveGltfFileListPackage,
  type GltfPackageFile,
  type GltfPackageFileList,
} from '../src/terra/gltf/gltf-filelist-package.ts';

function packageFile(name: string, bytes: Uint8Array | string, webkitRelativePath = ''): GltfPackageFile {
  const blob = new Blob([typeof bytes === 'string' ? bytes : bytes]);
  Object.defineProperties(blob, {
    name: { value: name },
    webkitRelativePath: { value: webkitRelativePath },
  });
  return blob as GltfPackageFile;
}

function mockFileList(files: readonly GltfPackageFile[]): GltfPackageFileList {
  return {
    length: files.length,
    item: (index) => files[index] ?? null,
  };
}

function simpleGltf(uri = 'mesh/positions.bin', bufferLength = 36): string {
  return JSON.stringify({
    asset: { version: '2.0' },
    buffers: [{ uri, byteLength: bufferLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bufferLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  });
}

const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
const positionsBytes = new Uint8Array(positions.buffer.slice(0));

test('uses webkitRelativePath to resolve nested package files and creates a self-contained GLB', async () => {
  const files = mockFileList([
    packageFile('scene.gltf', simpleGltf(), 'bundle/models/scene.gltf'),
    packageFile('positions.bin', positionsBytes, 'bundle/models/mesh/positions.bin'),
  ]);
  const result = await resolveGltfFileListPackage(files);
  assert.equal(result.gltfPath, 'bundle/models/scene.gltf');
  assert.equal(result.resourceFileCount, 1);
  const parsed = parseGLB(result.glb);
  assert.deepEqual((parsed.json.buffers as Array<{ uri?: string }>)[0]?.uri, undefined);
  assert.deepEqual(new Float32Array(parsed.bin!.buffer, parsed.bin!.byteOffset, 9), positions);
});

test('uses caller-supplied relative names when FileList entries have no webkitRelativePath', async () => {
  const files = mockFileList([
    packageFile('scene.gltf', simpleGltf(), ''),
    packageFile('positions.bin', positionsBytes, ''),
  ]);
  const result = await resolveGltfFileListPackage(files, {
    explicitPaths: ['models/scene.gltf', 'models/mesh/positions.bin'],
  });
  assert.equal(result.gltfPath, 'models/scene.gltf');
  const bin = parseGLB(result.glb).bin!;
  assert.deepEqual(new Float32Array(bin.buffer, bin.byteOffset, 9), positions);
});

test('requires an explicit selection when the package contains multiple glTF files', async () => {
  const files = mockFileList([
    packageFile('one.gltf', simpleGltf(), 'pkg/one.gltf'),
    packageFile('two.gltf', simpleGltf(), 'pkg/two.gltf'),
    packageFile('positions.bin', positionsBytes, 'pkg/mesh/positions.bin'),
  ]);
  await assert.rejects(resolveGltfFileListPackage(files), /multiple \.gltf files/);
  await assert.rejects(
    resolveGltfFileListPackage(files, { selectedGltfPath: 'pkg/missing.gltf' }),
    /selected \.gltf path was not found/,
  );
  const result = await resolveGltfFileListPackage(files, { selectedGltfPath: 'pkg/two.gltf' });
  assert.equal(result.gltfPath, 'pkg/two.gltf');
});

test('reports duplicate paths, missing glTF selection and missing referenced companion resources', async () => {
  const duplicate = mockFileList([
    packageFile('scene.gltf', simpleGltf(), 'pkg/scene.gltf'),
    packageFile('positions.bin', positionsBytes, 'pkg/mesh/positions.bin'),
    packageFile('copy.bin', positionsBytes, 'pkg/mesh/positions.bin'),
  ]);
  await assert.rejects(resolveGltfFileListPackage(duplicate), /duplicate package path/);

  await assert.rejects(
    resolveGltfFileListPackage(mockFileList([packageFile('readme.txt', 'read me')])),
    GltfFileListPackageError,
  );

  const missing = mockFileList([packageFile('scene.gltf', simpleGltf(), 'pkg/scene.gltf')]);
  await assert.rejects(resolveGltfFileListPackage(missing), /was not supplied/);
});

test('preflights file count before accessing entries or reading blobs, including the allowed boundary', async () => {
  let itemCalls = 0, fileReads = 0;
  const gltf = packageFile('scene.gltf', simpleGltf());
  const binary = packageFile('positions.bin', positionsBytes);
  for (const file of [gltf, binary]) {
    const read = file.arrayBuffer.bind(file);
    Object.defineProperty(file, 'arrayBuffer', { value: () => { fileReads++; return read(); } });
  }
  const tooMany: GltfPackageFileList = {
    length: 3,
    item(index) { itemCalls++; return [gltf, binary, binary][index] ?? null; },
  };
  await assert.rejects(resolveGltfFileListPackage(tooMany, { maxResourceFiles: 1 }), /maxResourceFiles/);
  assert.equal(itemCalls, 0);
  assert.equal(fileReads, 0);
  const boundary: GltfPackageFileList = {
    length: 2,
    item(index) { itemCalls++; return [gltf, binary][index] ?? null; },
  };
  const resolved = await resolveGltfFileListPackage(boundary, {
    maxResourceFiles: 1, explicitPaths: ['scene.gltf', 'mesh/positions.bin'],
  });
  assert.equal(itemCalls, 2);
  assert.equal(fileReads, 2);
  const bin = parseGLB(resolved.glb).bin!;
  assert.deepEqual(new Float32Array(bin.buffer, bin.byteOffset, 9), positions);
});

test('rejects malformed FileList length and explicit path count mismatches', async () => {
  await assert.rejects(
    resolveGltfFileListPackage({ length: -1 }),
    /non-negative safe length/,
  );
  await assert.rejects(
    resolveGltfFileListPackage(mockFileList([packageFile('scene.gltf', simpleGltf())]), { explicitPaths: [] }),
    /explicitPaths length must match/,
  );
});
