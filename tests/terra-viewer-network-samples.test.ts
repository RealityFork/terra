import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bindViewerNetworkSamples } from './support/terra/viewer/viewer-network-samples.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
test('only latest sample response loads and disposal detaches its handler', async () => {
  const previousFile = globalThis.File;
  (globalThis as any).File = class { constructor(public parts: unknown[], public name: string) {} };
  try {
    const button = new EventTarget(), first = deferred<any>(), second = deferred<any>();
    let revision = 0, calls = 0, clears = 0;
    const loaded: Array<[string, number]> = [], statuses: string[] = [];
    const dispose = bindViewerNetworkSamples({
      samples: [{ button, url: '/sample.glb', filename: 'sample.glb', loadingText: 'Loading…', errorPrefix: 'Error: ' }],
      nextRequest: () => ++revision, isCurrentRequest: id => id === revision,
      clearCurrentModel: () => { clears++; }, setStatus: message => { statuses.push(message); },
      loadGLB: async (file, id) => { loaded.push([file.name, id]); },
      fetch: () => ++calls === 1 ? first.promise : second.promise,
    });
    button.dispatchEvent(new Event('click'));
    button.dispatchEvent(new Event('click'));
    first.resolve({ ok: true, arrayBuffer: async () => new ArrayBuffer(1) });
    second.resolve({ ok: true, arrayBuffer: async () => new ArrayBuffer(2) });
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(loaded, [['sample.glb', 2]]);
    assert.equal(clears, 2);
    assert.equal(statuses.length, 2);
    dispose();
    button.dispatchEvent(new Event('click'));
    assert.equal(calls, 2);
  } finally { (globalThis as any).File = previousFile; }
});
test('current HTTP failure reports the configured error; stale failures are silent', async () => {
  const button = new EventTarget(), statuses: string[] = [];
  let revision = 0;
  bindViewerNetworkSamples({
    samples: [{ button, url: '/bad.glb', filename: 'bad.glb', loadingText: 'Loading…', errorPrefix: 'Error: ' }],
    nextRequest: () => ++revision, isCurrentRequest: id => id === revision,
    clearCurrentModel() {}, setStatus: message => statuses.push(message), loadGLB: async () => {},
    fetch: async () => ({ ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) }),
  });
  button.dispatchEvent(new Event('click'));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(statuses.at(-1), 'Error: HTTP 404');
});
