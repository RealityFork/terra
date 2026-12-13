import assert from 'node:assert/strict';
import test from 'node:test';
import {
  adaptTerraTaaHistoryForViewer,
  type TerraTaaViewerResetReason,
} from '../src/terra/postprocess/taa-viewer-adapter.ts';
import type {
  TerraTaaFrameBuffers,
  TerraTaaHistoryGpuController,
  TerraTaaHistoryFrameResult,
  TerraTaaHistoryStatus,
} from '../src/terra/postprocess/taa-history-gpu.ts';
import type { TerraTaaFrameBuffers as ResolveBuffers } from '../src/terra/postprocess/taa-history-gpu.ts';

const color = { tag: 'current-color' } as unknown as GPUBuffer;
const depth = { tag: 'current-depth' } as unknown as GPUBuffer;
const motion = { tag: 'motion' } as unknown as GPUBuffer;
const resolved = { tag: 'resolved-output' } as unknown as GPUBuffer;
const input: TerraTaaFrameBuffers = { currentColor: color, currentDepth: depth, motion };

class FakeController implements TerraTaaHistoryGpuController {
  status: TerraTaaHistoryStatus = 'ready';
  historyValid = false;
  width = 8;
  height = 8;
  ownedBytes = 0;
  error: unknown;
  resetCount = 0;
  submitCount = 0;
  disposeCount = 0;
  resizeImplementation: (width: number, height: number) => Promise<boolean> =
    async (width, height) => { this.width = width; this.height = height; this.historyValid = false; return true; };
  disposeImplementation: () => Promise<void> = async () => {};

  submitFrame(_buffers: ResolveBuffers): TerraTaaHistoryFrameResult {
    this.submitCount++;
    const used = this.historyValid;
    this.historyValid = true;
    return Object.freeze({ outputColor: resolved, historyUsed: used, frameIndex: this.submitCount - 1, bypassed: false });
  }
  reset(): void {
    this.resetCount++;
    this.historyValid = false;
  }
  resize(width: number, height: number): Promise<boolean> {
    return this.resizeImplementation(width, height);
  }
  dispose(): Promise<void> {
    this.disposeCount++;
    this.status = 'disposed';
    return this.disposeImplementation();
  }
}

test('adapter requires explicit eligibility and fails open while invalidating history for unsupported modes', () => {
  const controller = new FakeController();
  const adapter = adaptTerraTaaHistoryForViewer(controller);
  const first = adapter.submitFrame(input, { eligible: true });
  assert.equal(first.outputColor, resolved);
  assert.equal(first.historyUsed, false);
  assert.equal(first.bypassed, false);
  const second = adapter.submitFrame(input, { eligible: true });
  assert.equal(second.historyUsed, true);

  const unsupported = adapter.submitFrame(input, { eligible: false });
  assert.equal(unsupported.outputColor, color);
  assert.equal(unsupported.bypassed, true);
  assert.equal(unsupported.reason, 'unsupported-frame');
  assert.equal(adapter.historyValid, false);
  assert.equal(adapter.lastResetReason, 'unsupported-frame');
  assert.equal(controller.resetCount, 1);

  const recovered = adapter.submitFrame(input, { eligible: true });
  assert.equal(recovered.outputColor, resolved);
  assert.equal(recovered.historyUsed, false);
  assert.equal(controller.submitCount, 3);
});

test('camera cuts and explicit resets invalidate one history transition without losing the reset reason', () => {
  const controller = new FakeController();
  const adapter = adaptTerraTaaHistoryForViewer(controller);
  adapter.submitFrame(input, { eligible: true });
  const cut = adapter.submitFrame(input, { eligible: true, resetReason: 'camera-cut' });
  assert.equal(cut.historyUsed, false);
  assert.equal(cut.resetReason, 'camera-cut');
  adapter.submitFrame(input, { eligible: true });
  assert.equal(adapter.historyValid, true);
  assert.equal(adapter.lastResetReason, 'camera-cut');

  adapter.resetHistory('scene-replaced');
  assert.equal(adapter.historyValid, false);
  assert.equal(adapter.lastResetReason, 'scene-replaced');
  const afterScene = adapter.submitFrame(input, { eligible: true });
  assert.equal(afterScene.historyUsed, false);
});

test('resize commits dimensions transactionally and records a history reset only on success', async () => {
  const controller = new FakeController();
  const adapter = adaptTerraTaaHistoryForViewer(controller);
  adapter.submitFrame(input, { eligible: true });

  controller.resizeImplementation = async () => false;
  assert.equal(await adapter.resize(16, 8), false);
  assert.equal(adapter.width, 8);
  assert.equal(adapter.historyValid, true);
  assert.equal(adapter.error, undefined);

  controller.resizeImplementation = async (width, height) => {
    controller.width = width;
    controller.height = height;
    controller.historyValid = false;
    return true;
  };
  assert.equal(await adapter.resize(16, 8), true);
  assert.equal(adapter.width, 16);
  assert.equal(adapter.height, 8);
  assert.equal(adapter.historyValid, false);
  assert.equal(adapter.lastResetReason, 'resize');
});

test('dispose waits for an in-flight resize, is idempotent, and prevents stale post-dispose submissions', async () => {
  const controller = new FakeController();
  let finishResize!: (value: boolean) => void;
  let finishDispose!: () => void;
  controller.resizeImplementation = () => new Promise<boolean>(resolve => { finishResize = resolve; });
  controller.disposeImplementation = () => new Promise<void>(resolve => { finishDispose = resolve; });
  const adapter = adaptTerraTaaHistoryForViewer(controller);
  const resize = adapter.resize(16, 8);
  const firstDispose = adapter.dispose();
  const secondDispose = adapter.dispose();
  assert.equal(firstDispose, secondDispose);
  assert.equal(adapter.status, 'disposed');
  assert.equal(controller.disposeCount, 0, 'controller disposal waits for the in-flight resize');
  const stale = adapter.submitFrame(input, { eligible: true });
  assert.equal(stale.outputColor, color);
  assert.equal(stale.bypassed, true);
  assert.equal(stale.reason, 'disposed');

  finishResize(true);
  assert.equal(await resize, true);
  await Promise.resolve();
  assert.equal(controller.disposeCount, 1);
  finishDispose();
  await firstDispose;
  await adapter.dispose();
  assert.equal(controller.disposeCount, 1);
});

test('resize rejection fails open and dispose eventually releases controller ownership', async () => {
  const controller = new FakeController();
  const adapter = adaptTerraTaaHistoryForViewer(controller);
  const error = new Error('resize allocation failed');
  controller.resizeImplementation = async () => { throw error; };
  assert.equal(await adapter.resize(16, 8), false);
  assert.equal(adapter.error, error);
  assert.equal(adapter.width, 8);
  await adapter.dispose();
  assert.equal(controller.disposeCount, 1);
});

test('controller bypass and thrown submit both return current color and invalidate history', () => {
  const controller = new FakeController();
  const adapter = adaptTerraTaaHistoryForViewer(controller);
  controller.submitFrame = () => {
    controller.historyValid = false;
    controller.error = new Error('validation');
    return Object.freeze({ outputColor: color, historyUsed: false, frameIndex: 0, bypassed: true });
  };
  const bypass = adapter.submitFrame(input, { eligible: true });
  assert.equal(bypass.outputColor, color);
  assert.equal(bypass.reason, 'controller-bypass');
  assert.equal(bypass.bypassed, true);

  controller.submitFrame = () => { throw new Error('unexpected'); };
  const thrown = adapter.submitFrame(input, { eligible: true });
  assert.equal(thrown.outputColor, color);
  assert.equal(thrown.bypassed, true);
  assert.equal(adapter.historyValid, false);
});

test('reset reasons are restricted to the declared viewer invalidation cases', () => {
  const reasons: TerraTaaViewerResetReason[] = [
    'camera-cut', 'scene-replaced', 'resize', 'mode-change', 'unsupported-frame', 'manual',
  ];
  assert.equal(reasons.length, 6);
});
