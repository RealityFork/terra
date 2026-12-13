import test from 'node:test';
import assert from 'node:assert/strict';
import { bindViewerGltfPackageControls } from '../src/terra/viewer/viewer-gltf-package-controls.ts';

test('package selection handles zero, one and multiple scenes, invalidates requests and disposes listeners', () => {
  const oldDocument = globalThis.document;
  (globalThis as any).document = { createElement: () => ({ value: '', textContent: '' }) };
  const makeTarget = () => {
    const listeners = new Map<string, () => void>();
    return { listeners, addEventListener(name: string, listener: () => void) { listeners.set(name, listener); },
      removeEventListener(name: string) { listeners.delete(name); } };
  };
  const input: any = { ...makeTarget(), files: [] };
  const scene: any = { ...makeTarget(), value: '', disabled: false, children: [] as any[],
    replaceChildren() { this.children = []; }, append(option: any) { this.children.push(option); } };
  const loadButton: any = { ...makeTarget(), disabled: false };
  const status: any = { textContent: '' };
  let request = 0, clears = 0;
  const dispose = bindViewerGltfPackageControls({ input, scene, loadButton, status,
    nextRequest: () => ++request, isCurrent: id => id === request,
    clearCurrentModel: () => { clears += 1; }, setStatus() {}, async loadGLB() {},
  });
  try {
    input.listeners.get('change')!();
    assert.equal(scene.disabled, true);
    assert.equal(loadButton.disabled, true);
    assert.match(status.textContent, /Choose a folder/);
    input.files = [{ name: 'scene.gltf', webkitRelativePath: 'folder/scene.gltf' }, { name: 'mesh.bin' }];
    input.listeners.get('change')!();
    assert.equal(scene.value, 'folder/scene.gltf');
    assert.equal(scene.disabled, true);
    assert.equal(loadButton.disabled, false);
    input.files = [{ name: 'a.gltf' }, { name: 'b.GLTF' }];
    input.listeners.get('change')!();
    assert.equal(scene.value, '');
    assert.equal(scene.disabled, false);
    assert.equal(loadButton.disabled, true);
    assert.equal(scene.children.length, 3);
    scene.value = 'b.GLTF';
    scene.listeners.get('change')!();
    assert.equal(loadButton.disabled, false);
    assert.equal(request, 4);
    assert.equal(clears, 0);
    dispose();
    assert.equal(input.listeners.size + scene.listeners.size + loadButton.listeners.size, 0);
  } finally {
    (globalThis as any).document = oldDocument;
  }
});
