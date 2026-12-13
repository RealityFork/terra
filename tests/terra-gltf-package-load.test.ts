import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveGltfPackageAndLoadIfCurrent } from '../src/terra/gltf/gltf-package-load.ts';

const documentBytes = new TextEncoder().encode(JSON.stringify({
  asset: { version: '2.0' },
  scenes: [{ nodes: [] }],
  scene: 0,
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

class PackageFile extends Blob {
  readonly name = 'scene.gltf';
  constructor(readBytes?: Promise<ArrayBuffer>) {
    super([documentBytes]);
    if (readBytes) this.arrayBuffer = () => readBytes;
  }
}

function fileList(path: string, file: Blob): FileList {
  const packageFile = Object.assign(file, { name: 'scene.gltf', webkitRelativePath: path });
  return {
    0: packageFile,
    length: 1,
    item(index: number) { return index === 0 ? packageFile : null; },
  } as unknown as FileList;
}

test('a newer folder package wins when an older .gltf read resolves later', async () => {
  const oldRead = deferred<ArrayBuffer>();
  let currentRequest = 1;
  const loaded: string[] = [];
  const created: string[] = [];
  const oldRequest = resolveGltfPackageAndLoadIfCurrent(
    fileList('first/scene.gltf', new PackageFile(oldRead.promise)),
    'first/scene.gltf',
    () => currentRequest === 1,
    (resolved) => {
      created.push(resolved.gltfPath);
      return resolved.gltfPath;
    },
    (path) => { loaded.push(path); },
  );

  currentRequest = 2;
  const newRequest = resolveGltfPackageAndLoadIfCurrent(
    fileList('second/scene.gltf', new PackageFile()),
    'second/scene.gltf',
    () => currentRequest === 2,
    (resolved) => {
      created.push(resolved.gltfPath);
      return resolved.gltfPath;
    },
    (path) => { loaded.push(path); },
  );
  assert.equal(await newRequest, true);
  oldRead.resolve(documentBytes.buffer.slice(documentBytes.byteOffset, documentBytes.byteOffset + documentBytes.byteLength));
  assert.equal(await oldRequest, false);
  assert.deepEqual(created, ['second/scene.gltf']);
  assert.deepEqual(loaded, ['second/scene.gltf']);
});

test('a regular GLB selection invalidates an in-flight package before its file is handed to loadGLB', async () => {
  const delayedRead = deferred<ArrayBuffer>();
  let currentRequest = 7;
  let packageFileCreated = false;
  const loadCalls: string[] = [];
  const packageRequest = resolveGltfPackageAndLoadIfCurrent(
    fileList('package/scene.gltf', new PackageFile(delayedRead.promise)),
    'package/scene.gltf',
    () => currentRequest === 7,
    () => {
      packageFileCreated = true;
      return 'generated-package.glb';
    },
    (name) => { loadCalls.push(name); },
  );

  currentRequest += 1; // loadGLB(file) takes a new request id for the selected .glb.
  loadCalls.push('selected.glb');
  delayedRead.resolve(documentBytes.buffer.slice(documentBytes.byteOffset, documentBytes.byteOffset + documentBytes.byteLength));
  assert.equal(await packageRequest, false);
  assert.equal(packageFileCreated, false);
  assert.deepEqual(loadCalls, ['selected.glb']);
});
