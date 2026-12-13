import assert from 'node:assert/strict';
import test from 'node:test';
import { TerraStaticRendererPatchGiDiagnosticsAdapter } from '../src/terra/renderer/static/static-renderer-patch-gi-diagnostics.ts';
import type {
  TerraPatchGiGpuDiagnosticsFrameStatus,
  TerraPatchGiGpuDiagnosticsPollResult,
} from '../src/terra/gi/patch/patch-gi-gpu-diagnostics.ts';

const ready = { rendererState: 'ready' as const, patchGiState: 'ready' as const };
const available: TerraPatchGiGpuDiagnosticsPollResult = {
  status: 'available',
  frameIndex: 2,
  unit: 'nanoseconds',
  passes: [
    { label: 'solve', durationNanoseconds: 10 },
    { label: 'temporal', durationNanoseconds: 4 },
    { label: 'spatial', durationNanoseconds: 8 },
    { label: 'interpolation', durationNanoseconds: 6 },
  ],
};

test('disabled baseline reports disabled without retaining frame data', () => {
  const adapter = new TerraStaticRendererPatchGiDiagnosticsAdapter(false);
  adapter.recordFrameStatus({ status: 'pending', frameIndex: 4 });
  assert.deepEqual(adapter.poll(ready), [{ state: 'disabled' }]);
});

test('unsupported selected scene and renderer lifecycle take precedence over old diagnostics', () => {
  const adapter = new TerraStaticRendererPatchGiDiagnosticsAdapter(true);
  adapter.recordFrameStatus({ status: 'pending', frameIndex: 1 });
  assert.deepEqual(adapter.poll({
    rendererState: 'ready',
    patchGiState: 'unsupported',
    reason: 'textured material is not supported',
  }), [{ state: 'unsupported', reason: 'textured material is not supported' }]);
  assert.deepEqual(adapter.poll({
    rendererState: 'lost',
    patchGiState: 'lost',
    reason: 'device removed',
  }), [{ state: 'lost', reason: 'device removed' }]);
  assert.deepEqual(adapter.poll({
    rendererState: 'disposed',
    patchGiState: 'disposed',
  }), [{ state: 'disposed' }]);
});

test('latest pending frame remains visible until an asynchronous result arrives', () => {
  const adapter = new TerraStaticRendererPatchGiDiagnosticsAdapter(true);
  adapter.recordFrameStatus({ status: 'pending', frameIndex: 2 });
  assert.deepEqual(adapter.poll(ready), [{ state: 'pending', frameIndex: 2 }]);
  assert.deepEqual(adapter.poll(ready, [available]), [{
    state: 'available',
    frameIndex: 2,
    unit: 'nanoseconds',
    passes: available.status === 'available' ? available.passes : [],
  }]);
  assert.deepEqual(adapter.poll(ready), [{ state: 'idle' }]);
});

test('older completion and current pending frame are both represented without duplicate pending', () => {
  const adapter = new TerraStaticRendererPatchGiDiagnosticsAdapter(true);
  adapter.recordFrameStatus({ status: 'pending', frameIndex: 3 });
  const old: TerraPatchGiGpuDiagnosticsPollResult = { status: 'stale', frameIndex: 2, ageFrames: 5 };
  assert.deepEqual(adapter.poll(ready, [old]), [
    { state: 'stale', frameIndex: 2, ageFrames: 5 },
    { state: 'pending', frameIndex: 3 },
  ]);
});

test('dropped/unavailable frame states are reported once and stale is explicit', () => {
  const adapter = new TerraStaticRendererPatchGiDiagnosticsAdapter(true);
  adapter.recordFrameStatus({ status: 'dropped', reason: 'timestamp readback ring is full' });
  assert.deepEqual(adapter.poll(ready), [{ state: 'dropped', reason: 'timestamp readback ring is full' }]);
  assert.deepEqual(adapter.poll(ready), [{ state: 'idle' }]);

  const unavailable: TerraPatchGiGpuDiagnosticsFrameStatus = {
    status: 'unavailable',
    reason: 'timestamp-query is unsupported or was not enabled on the device',
  };
  adapter.recordFrameStatus(unavailable);
  assert.deepEqual(adapter.poll(ready), [{
    state: 'unavailable',
    reason: 'timestamp-query is unsupported or was not enabled on the device',
  }]);
  assert.deepEqual(adapter.poll(ready, [{ status: 'stale', frameIndex: 6, ageFrames: 5 }]), [
    { state: 'stale', frameIndex: 6, ageFrames: 5 },
  ]);
});

test('idle selected renderer state does not leak a previous pending reservation', () => {
  const adapter = new TerraStaticRendererPatchGiDiagnosticsAdapter(true);
  adapter.recordFrameStatus({ status: 'pending', frameIndex: 7 });
  assert.deepEqual(adapter.poll({
    rendererState: 'ready',
    patchGiState: 'idle',
  }), [{ state: 'idle' }]);
  assert.deepEqual(adapter.poll(ready), [{ state: 'idle' }]);
});
