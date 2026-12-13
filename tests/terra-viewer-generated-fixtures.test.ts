import { test } from 'node:test';
import assert from 'node:assert/strict';
import { File } from 'node:buffer';
import { bindViewerGeneratedFixtures, type ViewerGeneratedFixturesContext } from './support/terra/viewer/viewer-generated-fixtures.ts';

test('fixture listeners preserve toggle and request semantics and dispose cleanly', async () => {
  const oldFile = globalThis.File;
  (globalThis as any).File = File;
  try {
    const keys = ['textureTransform', 'pbrTextureTransform', 'pbrUv1', 'normalOcclusionUv', 'alphaPicking',
      'attributeAwareLod', 'skinning', 'skinningShowcase', 'skinningColor', 'skinningPnt',
      'morphSkinPnt', 'morph', 'morphColor', 'punctual', 'animatedPunctual', 'emissiveStrength'];
    const buttons = Object.fromEntries(keys.map(key => [key, new EventTarget()])) as any;
    const toggles = Object.fromEntries(['textureTransform', 'pbrUv1', 'normalOcclusionUv', 'alphaPicking', 'skinning', 'morph']
      .map(key => [key, { checked: false }])) as any;
    const events: string[] = [];
    const loads: Array<[File, number | undefined]> = [];
    let seq = 0;
    let rejectLoad!: (error: Error) => void;
    const ctx: ViewerGeneratedFixturesContext = {
      buttons, toggles, skinningStatus: {} as HTMLElement, morphStatus: {} as HTMLElement,
      invalidatePicking: () => { events.push('invalidate'); },
      nextRequest: () => ++seq, isCurrentRequest: id => id === seq,
      clearCurrentModel: () => { events.push('clear'); },
      setStatus: message => { events.push(message); },
      loadGLB: (file, id) => {
        loads.push([file as unknown as File, id]);
        if (file.name.includes('emissive-strength')) return new Promise<void>((_, reject) => { rejectLoad = reject; });
        return Promise.resolve();
      },
    };
    const dispose = bindViewerGeneratedFixtures(ctx);
    buttons.pbrUv1.dispatchEvent(new Event('click'));
    assert.equal(toggles.pbrUv1.checked, true);
    assert.equal(toggles.textureTransform.checked, false);
    assert.equal(loads[0][1], 1);
    buttons.alphaPicking.dispatchEvent(new Event('click'));
    assert.equal(toggles.alphaPicking.checked, true);
    assert.equal(toggles.textureTransform.checked, true);
    assert.equal(events[0], 'invalidate');
    assert.equal(loads[1][1], undefined);
    buttons.morphSkinPnt.dispatchEvent(new Event('click'));
    assert.equal(toggles.skinning.checked, true);
    assert.equal(toggles.morph.checked, true);
    buttons.punctual.dispatchEvent(new Event('click'));
    assert.equal(loads[3][1], 2);
    assert.ok(events.includes('clear'));
    buttons.emissiveStrength.dispatchEvent(new Event('click'));
    seq++;
    rejectLoad(new Error('stale'));
    await Promise.resolve();
    assert.equal(events.some(message => message.includes('stale')), false);
    dispose();
    buttons.pbrUv1.dispatchEvent(new Event('click'));
    assert.equal(loads.length, 5);
    assert.ok(loads.every(([file]) => file.size > 0 && file.type === 'model/gltf-binary'));
  } finally { (globalThis as any).File = oldFile; }
});
