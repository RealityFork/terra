import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareViewerSceneShadows } from '../src/terra/viewer/viewer-scene-shadow-preparation.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
async function fixture() {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url)));
  const fileBytes = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const parsed = parseStaticSceneGLB(fileBytes);
  const document = parseGLB(fileBytes).json;
  let current = true;
  const directionalCalls: any[] = [], csmCalls: any[] = [], messages: string[] = [];
  const input: any = {
    fileBytes, parsed: { ...parsed, animations: [] }, gltfDocument: document, bounds: { center: [0, 0, 0], radius: 2 },
    requestId: 1, isCurrent: () => current, hasClip: false, sceneHasMorphSkin: false, sceneHasSkins: false,
    sceneHasMorphTargets: false, sceneHasPbrUv1: false, sceneHasNormalOcclusionUv: false,
    maskTextures: new Map(), whiteFallback: {}, morphCsmPipelinesReady: () => true,
    async prepareDirectional(...args: any[]) { directionalCalls.push(args); },
    async prepareCsm(...args: any[]) { csmCalls.push(args); },
    setDirectionalUnavailable(value: string) { messages.push(value); },
    setCsmUnavailable(value: string) { messages.push(value); },
  };
  return { input, directionalCalls, csmCalls, messages, stale() { current = false; } };
}

test('static scene prepares directional then CSM with borrowed masks and same request', async () => {
  const env = await fixture();
  assert.equal(await prepareViewerSceneShadows(env.input), 'ready');
  assert.equal(env.directionalCalls.length, 1);
  assert.equal(env.csmCalls.length, 1);
  assert.equal(env.csmCalls[0]![3], env.input.maskTextures);
  assert.equal(env.csmCalls[0]![4], env.input.whiteFallback);
  assert.equal(env.csmCalls[0]![6], env.input.requestId);
  assert.equal(env.messages.length, 0);
});

test('late directional completion after scene replacement never starts CSM', async () => {
  const env = await fixture();
  const pending = deferred<void>();
  env.input.prepareDirectional = () => pending.promise;
  const result = prepareViewerSceneShadows(env.input);
  env.stale();
  pending.resolve();
  assert.equal(await result, 'stale');
  assert.equal(env.csmCalls.length, 0);
  assert.equal(env.messages.length, 0);
});

test('unsupported skin and UV scenes retain direct fallback with explicit reasons', async () => {
  const env = await fixture();
  env.input.sceneHasNormalOcclusionUv = true;
  assert.equal(await prepareViewerSceneShadows(env.input), 'ready');
  assert.equal(env.directionalCalls.length, 0);
  assert.equal(env.csmCalls.length, 0);
  assert.equal(env.messages.length, 2);
  assert.ok(env.messages.every(value => value.includes('normal/occlusion')));
});
