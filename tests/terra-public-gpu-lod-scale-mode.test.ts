import test from 'node:test';
import assert from 'node:assert/strict';
import { requireScaleLodMode, scaleLodOptions } from './terra-public-gpu-lod-scale-mode.ts';

test('mode opt-in and observed GPU LOD mode agree or fail closed', () => {
  assert.deepEqual(scaleLodOptions('legacy'), { mode: 'legacy', options: { gpuLod: true } });
  assert.deepEqual(scaleLodOptions('compact'), { mode: 'compact', options: { gpuLod: true, gpuLodCompaction: true } });
  assert.throws(() => scaleLodOptions('unknown'), /Unknown/);
  requireScaleLodMode('legacy', { mode: 'gpu-indirect', reason: null });
  requireScaleLodMode('compact', { mode: 'gpu-indirect', reason: null, compacted: true });
  assert.throws(() => requireScaleLodMode('compact', { mode: 'gpu-indirect', reason: null }), /Unexpected/);
  assert.throws(() => requireScaleLodMode('legacy', { mode: 'gpu-indirect', reason: null, compacted: true }), /Unexpected/);
  assert.throws(() => requireScaleLodMode('compact', { mode: 'direct-fallback', reason: 'unsupported' }), /unsupported/);
});
