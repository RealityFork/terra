import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerEdgeAaController,
  ViewerEdgeAaFrameInvalidatedError,
  type ViewerEdgeAaControllerOptions,
} from '../src/terra/viewer/effects/viewer-edge-aa-controller.ts';
import type { EdgeAaTextureResources, EdgeAaTextureResourcesConfig } from '../src/terra/postprocess/edge-aa-texture-resources.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function setup() {
  const events: string[] = [];
  let readyWidth: number | undefined;
  let readyHeight: number | undefined;
  let isLost = false;
  let isDisposed = false;
  let nextResize: (() => Promise<boolean>) | undefined;
  let encodeError: unknown;
  const sourceView = { label: 'tone-map intermediate view' } as unknown as GPUTextureView;
  const canvasView = { label: 'canvas view' } as unknown as GPUTextureView;
  const encoder = {} as GPUCommandEncoder;
  const resources: EdgeAaTextureResources = {
    get ready() { return readyWidth !== undefined && !isLost && !isDisposed; },
    get disposed() { return isDisposed; },
    get deviceLost() { return isLost; },
    get width() { return readyWidth; },
    get height() { return readyHeight; },
    get sourceTexture() { return undefined; },
    get sourceView() { return this.ready ? sourceView : undefined; },
    get pass() { return undefined; },
    get footprintBytes() { return 0; },
    get cleanupError() { return undefined; },
    isReadyFor(width, height) { return this.ready && readyWidth === width && readyHeight === height; },
    async resize(width, height) {
      events.push('resize:' + width + 'x' + height);
      const result = nextResize ? await nextResize() : true;
      if (result && !isLost && !isDisposed) { readyWidth = width; readyHeight = height; }
      return result;
    },
    updateOptions() { events.push('options'); },
    encode(actualEncoder, target, width, height) {
      events.push('encode:' + width + 'x' + height + ':' + (target === canvasView));
      assert.equal(actualEncoder, encoder);
      if (encodeError !== undefined) throw encodeError;
    },
    dispose() { isDisposed = true; events.push('dispose'); },
  };
  const options: ViewerEdgeAaControllerOptions = {
    resourceFactory(_device: GPUDevice, config: EdgeAaTextureResourcesConfig) {
      assert.equal(config.sourceFormat, 'bgra8unorm');
      assert.equal(config.outputFormat, 'bgra8unorm');
      assert.equal(config.colorSpace, 'srgb');
      return resources;
    },
  };
  const controller = createViewerEdgeAaController(
    {} as GPUDevice,
    { width: 4, height: 4, colorSpace: 'srgb', sourceFormat: 'bgra8unorm', outputFormat: 'bgra8unorm' },
    options,
  );
  return {
    controller, resources, events, sourceView, canvasView, encoder,
    setLost(value: boolean) { isLost = value; },
    setNextResize(value: (() => Promise<boolean>) | undefined) { nextResize = value; },
    setEncodeError(value: unknown) { encodeError = value; },
  };
}

test('rejects viewer color-space or source/output format mismatches before allocating resources', () => {
  const factory = { resourceFactory() { throw new Error('factory must not run'); } };
  assert.throws(() => createViewerEdgeAaController(
    {} as GPUDevice,
    { width: 4, height: 4, colorSpace: 'linear', sourceFormat: 'bgra8unorm', outputFormat: 'bgra8unorm' },
    factory,
  ), /declared srgb/);
  assert.throws(() => createViewerEdgeAaController(
    {} as GPUDevice,
    { width: 4, height: 4, colorSpace: 'srgb', sourceFormat: 'rgba8unorm', outputFormat: 'bgra8unorm' },
    factory,
  ), /formats must match/);
});

test('disabled path tone-maps directly to canvas and emits no AA pass', () => {
  const mock = setup();
  const frame = mock.controller.beginFrame(4, 4, mock.canvasView);
  assert.equal(frame.toneMapTargetView, mock.canvasView);
  assert.equal(frame.appliesEdgeAa, false);
  assert.equal(frame.encodeAfterToneMap(mock.encoder), false);
  assert.deepEqual(mock.events, []);
});

test('enable uses one matching intermediate and records AA after tone map', async () => {
  const mock = setup();
  assert.equal(await mock.controller.setEnabled(true), true);
  assert.equal(mock.controller.status, 'ready');
  const frame = mock.controller.beginFrame(4, 4, mock.canvasView);
  assert.equal(frame.toneMapTargetView, mock.sourceView);
  assert.equal(frame.appliesEdgeAa, true);
  assert.equal(frame.encodeAfterToneMap(mock.encoder), true);
  assert.deepEqual(mock.events, ['resize:4x4', 'encode:4x4:true']);
});

test('a selected frame plan stays internally consistent if the toggle changes before postpass recording', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  const frame = mock.controller.beginFrame(4, 4, mock.canvasView);
  assert.equal(frame.appliesEdgeAa, true);
  await mock.controller.setEnabled(false);
  assert.equal(frame.toneMapTargetView, mock.sourceView);
  assert.equal(frame.encodeAfterToneMap(mock.encoder), true);
  assert.equal(mock.controller.beginFrame(4, 4, mock.canvasView).toneMapTargetView, mock.canvasView);
});

test('pending resize immediately selects direct fallback and switches only after complete candidate commit', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  const pending = deferred<boolean>();
  mock.setNextResize(() => pending.promise);
  const resize = mock.controller.resize(8, 6);
  assert.equal(mock.controller.status, 'preparing');
  const during = mock.controller.beginFrame(8, 6, mock.canvasView);
  assert.equal(during.toneMapTargetView, mock.canvasView);
  assert.equal(during.encodeAfterToneMap(mock.encoder), false);
  pending.resolve(true);
  assert.equal(await resize, true);
  assert.equal(mock.controller.status, 'ready');
  const after = mock.controller.beginFrame(8, 6, mock.canvasView);
  assert.equal(after.toneMapTargetView, mock.sourceView);
  assert.equal(after.encodeAfterToneMap(mock.encoder), true);
});

test('failed resize retains old resources but uses direct path for requested size', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  mock.setNextResize(async () => { throw new Error('deferred allocation validation'); });
  assert.equal(await mock.controller.resize(8, 6), false);
  assert.equal(mock.controller.status, 'fallback');
  assert.match(String(mock.controller.error), /deferred allocation validation/);
  const newSize = mock.controller.beginFrame(8, 6, mock.canvasView);
  assert.equal(newSize.toneMapTargetView, mock.canvasView);
  assert.equal(newSize.encodeAfterToneMap(mock.encoder), false);
  const oldSize = mock.controller.beginFrame(4, 4, mock.canvasView);
  assert.equal(oldSize.toneMapTargetView, mock.canvasView);
  assert.equal(oldSize.encodeAfterToneMap(mock.encoder), false);
  mock.setNextResize(undefined);
  assert.equal(await mock.controller.resize(4, 4), true);
  assert.equal(mock.controller.status, 'ready');
});

test('disable during pending resize cancels use of late candidate', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  const pending = deferred<boolean>();
  mock.setNextResize(() => pending.promise);
  const resizing = mock.controller.resize(7, 5);
  assert.equal(await mock.controller.setEnabled(false), false);
  pending.resolve(true);
  assert.equal(await resizing, false);
  assert.equal(mock.controller.status, 'disabled');
  const frame = mock.controller.beginFrame(7, 5, mock.canvasView);
  assert.equal(frame.toneMapTargetView, mock.canvasView);
  assert.equal(frame.encodeAfterToneMap(mock.encoder), false);
});

test('resize invalidating a selected AA target throws so caller cannot submit a partial frame', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  const selected = mock.controller.beginFrame(4, 4, mock.canvasView);
  mock.setNextResize(async () => true);
  assert.equal(await mock.controller.resize(8, 6), true);
  assert.equal(selected.toneMapTargetView, mock.sourceView);
  assert.throws(
    () => selected.encodeAfterToneMap(mock.encoder),
    (error: unknown) => error instanceof ViewerEdgeAaFrameInvalidatedError && /discard its command encoder/.test(error.message),
  );
  const next = mock.controller.beginFrame(8, 6, mock.canvasView);
  assert.equal(next.toneMapTargetView, mock.sourceView);
  assert.equal(next.encodeAfterToneMap(mock.encoder), true);
});

test('device loss falls back and dispose is idempotent', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  mock.setLost(true);
  assert.equal(mock.controller.status, 'device-lost');
  const frame = mock.controller.beginFrame(4, 4, mock.canvasView);
  assert.equal(frame.toneMapTargetView, mock.canvasView);
  assert.equal(frame.encodeAfterToneMap(mock.encoder), false);
  mock.controller.dispose();
  mock.controller.dispose();
  assert.equal(mock.controller.status, 'disposed');
  assert.deepEqual(mock.events.filter((event) => event === 'dispose'), ['dispose']);
});

test('encode failure propagates and routes later frames through direct fallback', async () => {
  const mock = setup();
  await mock.controller.setEnabled(true);
  const frame = mock.controller.beginFrame(4, 4, mock.canvasView);
  const error = new Error('pass encode failed');
  mock.setEncodeError(error);
  assert.throws(() => frame.encodeAfterToneMap(mock.encoder), error);
  assert.equal(mock.controller.status, 'fallback');
  const nextFrame = mock.controller.beginFrame(4, 4, mock.canvasView);
  assert.equal(nextFrame.toneMapTargetView, mock.canvasView);
  assert.equal(nextFrame.encodeAfterToneMap(mock.encoder), false);
});
