import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerPositionLodDemo } from './terra-viewer-position-lod.browser.ts';

test('browser demo scenario selects fewer triangles at the farther camera distance', async () => {
  const context = {
    clearRect() {},
    fillStyle: '',
    font: '',
    fillRect() {},
    fillText() {},
    strokeStyle: '',
    lineWidth: 0,
    beginPath() {},
    moveTo() {},
    lineTo() {},
    stroke() {},
  } as unknown as CanvasRenderingContext2D;
  const canvas = {
    width: 960,
    height: 340,
    getContext(type: string) { return type === '2d' ? context : null; },
  } as unknown as HTMLCanvasElement;
  const status = { textContent: '' } as HTMLElement;

  const demo = await createViewerPositionLodDemo(canvas, status, 50);
  assert.ok(demo.report.nearTriangleCount > demo.report.farTriangleCount);
  assert.ok(demo.report.nearScreenError > demo.report.farScreenError);
  assert.ok(Number.isFinite(demo.report.pixelTolerance));
  demo.updateCameraDistance(demo.report.farDistance);
  assert.match(status.textContent ?? '', /farther camera uses fewer triangles/);
  assert.match(status.textContent ?? '', /px error/);
});
