import { test } from 'node:test';
import assert from 'node:assert/strict';
import { activateViewerPunctualScene, type ViewerPunctualSceneActivationContext } from '../src/terra/viewer/lighting/viewer-punctual-scene-activation.ts';

function setup() {
  let current = true;
  let disposed = 0, transferred = 0, installed = 0;
  const shadowMessages: string[] = [];
  const candidate = {
    state: 'ready' as const, rendererMirrored: true, shadowError: '',
    transferOwnership() { transferred++; return { integration: { sceneController: {} } }; },
    async dispose() { disposed++; },
  };
  const context: ViewerPunctualSceneActivationContext = {
    hasExtension: true, device: {} as GPUDevice, fileBytes: new ArrayBuffer(0), sceneIndex: null, drawItems: [],
    materialLayout: {} as GPUBindGroupLayout, modelLayout: {} as GPUBindGroupLayout, format: 'rgba8unorm',
    sceneHasUnlitMaterials: false, isCurrentRequest: () => current, isCurrentDevice: () => current,
    installOwners: (_owners, mirrored) => { assert.equal(mirrored, true); installed++; },
    releaseShadow: message => { shadowMessages.push(message); },
    lightToggle: {} as HTMLInputElement, lightStatus: {} as HTMLElement, shadowToggle: {} as HTMLInputElement,
    shadowSource: {} as HTMLSelectElement, shadowStatus: {} as HTMLElement,
    prepare: (async () => candidate) as any,
  };
  return { context, candidate, shadowMessages, counts: () => ({ disposed, transferred, installed }), stale: () => { current = false; } };
}

test('shadow source options use the select ownerDocument', async () => {
  const x = setup();
  const options: any[] = [];
  (x.context as any).shadowSource = {
    ownerDocument: { createElement(tag: string) { assert.equal(tag, 'option'); return {}; } },
    replaceChildren(option: any) { options.push(option); }, add(option: any) { options.push(option); },
  };
  (x.context as any).prepare = async () => ({ state: 'ready', rendererMirrored: true,
    transferOwnership: () => ({ integration: { sceneController: {} }, shadowPipelines: {},
      shadowAdapter: { sources: [{ name: 'Lamp', kind: 'point', nodeIndex: 3, lightIndex: 2 }] } }), dispose: async () => {} });
  await activateViewerPunctualScene(x.context);
  assert.deepEqual(options.map(o => [o.textContent, o.value]),
    [['Select a point or spot source', ''], ['Lamp · point · node 3', '2']]);
  assert.equal(x.context.shadowToggle.disabled, false);
});

test('successful transfer keeps light owner and reports even an empty shadow error', async () => {
  const x = setup();
  await activateViewerPunctualScene(x.context);
  assert.deepEqual(x.counts(), { disposed: 0, transferred: 1, installed: 1 });
  assert.deepEqual(x.shadowMessages, ['Unavailable · ']);
});

test('stale and failed transfer dispose only untransferred candidate', async () => {
  const stale = setup();
  (stale.context as any).prepare = async () => { stale.stale(); return stale.candidate; };
  await activateViewerPunctualScene(stale.context);
  assert.deepEqual(stale.counts(), { disposed: 1, transferred: 0, installed: 0 });
  const failure = setup();
  failure.candidate.transferOwnership = () => { throw new Error('transfer'); };
  await activateViewerPunctualScene(failure.context);
  assert.deepEqual(failure.counts(), { disposed: 1, transferred: 0, installed: 0 });
  assert.equal(failure.context.lightStatus.textContent, 'Unavailable · transfer');
});
