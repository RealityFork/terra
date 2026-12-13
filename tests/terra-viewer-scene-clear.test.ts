import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clearViewerScene, type ViewerSceneClearContext } from '../src/terra/viewer/viewer-scene-clear.ts';

test('scene clear preserves retirement ordering, captures fences and resets controls', () => {
  const calls: string[] = [];
  const mask = Promise.resolve();
  const hiZ = Promise.resolve();
  const elements = new Map<string, any>();
  const controls = new Proxy({}, { get(_target, key: string) {
    if (!elements.has(key)) elements.set(key, { checked: true, disabled: false, dataset: {}, hidden: true, textContent: '' });
    return elements.get(key);
  }});
  const ctx = new Proxy({ controls, hiZRetirement: hiZ, csmRendererUnavailableReason: '',
    hasSkinningPipeline: true, hasSsaoPipeline: false, specularAvailableWithoutScene: false,
    hasNormalOcclusionPipeline: true, hasPbrUv1Pipeline: false,
    releaseCsmCasters() { calls.push('releaseCsmCasters'); return mask; },
    retireDrawResources(a: unknown, b: unknown) {
      calls.push('retireDrawResources'); assert.equal(a, mask); assert.equal(b, hiZ);
    },
  }, { get(target, key: string) {
    if (key in target) return (target as any)[key];
    return () => { calls.push(key); };
  } }) as unknown as ViewerSceneClearContext;
  clearViewerScene(ctx);
  assert.deepEqual(calls, [
    'releasePunctual', 'clearHiZReferences', 'releaseSkinning', 'releaseMorphing', 'releaseCsmCasters',
    'setCsmUnavailableReason', 'releaseAttributeAwareLod', 'clearSceneFeatures', 'resetCamera', 'resetLodHistory',
    'resetPointer', 'releaseSsao', 'releaseDirectionalShadow', 'setDirectionalShadowUnavailable',
    'releaseClusters', 'clearHiZReferences', 'releaseWorkgroupCompaction', 'clearPicking', 'retireDrawResources',
    'clearSceneReferences', 'resetDrawMode', 'resetAnimation', 'resetBounds', 'updateOrbitStatus', 'resetCounts', 'updateSsaoStatus',
  ]);
  assert.equal(elements.get('hizToggle').checked, false);
  assert.equal(elements.get('gpuSkinningToggle').disabled, false);
  assert.equal(elements.get('ssaoToggle').disabled, true);
  assert.equal(elements.get('specularIblToggle').disabled, true);
  assert.equal(elements.get('pickResult').dataset.state, 'idle');
  assert.equal(elements.get('hint').hidden, false);
  assert.match(elements.get('csmStatus').textContent, /Load a static scene/);
});
