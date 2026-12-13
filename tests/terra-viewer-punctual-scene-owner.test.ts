import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerPunctualSceneOwner } from '../src/terra/viewer/lighting/viewer-punctual-scene-owner.ts';

test('scene replacement captures owners and waits for shadow retirement despite rejection', async () => {
  {
    let settle!: (value?: any) => void;
    let reject!: (error: Error) => void;
    const fence = new Promise<void>((resolve, fail) => { settle = resolve; reject = fail; });
    const calls: string[] = [];
    const context: any = {
      invalidateShadow: () => calls.push('invalidate'),
      resetShadow: () => fence,
      lightToggle: {}, lightStatus: {}, shadowToggle: {},
      shadowSource: { ownerDocument: { createElement: () => ({}) }, replaceChildren() {} }, shadowStatus: {},
    };
    const owner = createViewerPunctualSceneOwner(context);
    const input = (id: string): any => ({
      integration: { async dispose() { calls.push('light-' + id); } },
      shadowAdapter: { async dispose() { calls.push('adapter-' + id); } },
      shadowPipelines: { dispose() { calls.push('pipelines-' + id); throw new Error('cleanup'); } },
      scene: {}, nodeCount: 2, mirrored: true,
    });
    owner.install(input('old'));
    assert.equal(owner.state.punctualShadowSceneGeneration, 1);
    owner.release();
    owner.install(input('new'));
    assert.equal(owner.state.punctualShadowSceneGeneration, 2);
    assert.equal(owner.state.activePunctualNodeCount, 2);
    assert.deepEqual(calls, ['invalidate', 'light-old']);
    reject(new Error('fence'));
    await owner.state.punctualShadowRetirement;
    assert.deepEqual(calls, ['invalidate', 'light-old', 'pipelines-old', 'adapter-old']);
    assert.ok(owner.state.activePunctualLightIntegration);
    assert.ok(owner.state.activePunctualShadowAdapter);
    void settle;
  }
});
