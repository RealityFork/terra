import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerDiffuseEnvironmentController } from '../src/terra/viewer/effects/viewer-diffuse-environment-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}

function fixture() {
  let cancelled = 0;
  const workerRequests: unknown[][] = [];
  const writes: unknown[][] = [];
  const ctx = {
    terra: {}, diffuseShUniformBuffer: {}, diffuseIblEnabled: true,
    activeSpecularEnvironment: undefined, activeSpecularForFrame: undefined,
    initialState: { viewerDiffuseCoefficients: new Float32Array(36), viewerDiffuseEnvironmentLabel: 'baseline',
      viewerDiffuseEnvironmentSourceName: 'baseline', viewerDiffuseHdrBytes: undefined as Uint8Array | undefined,
      viewerDiffuseEnvironmentYaw: 0, diffuseHdrRequestSequence: 0 }, specularEnvironmentRevision: 0,
    viewerDiffuseEnvironmentSource: { linearRgb: new Float32Array(12), width: 2, height: 2 },
    viewerProceduralDiffuseCoefficients: new Float32Array(36), diffuseIblStatus: { textContent: '' },
    specularIblToggle: { checked: false }, diffuseHdrYaw: { value: '0', valueAsNumber: 0 },
    diffuseHdrStatus: { textContent: '' }, diffuseHdrFile: { value: 'chosen' },
    MAX_VIEWER_HDR_INPUT_BYTES: 16 * 1024 * 1024, MAX_VIEWER_HDR_PIXELS: 512 * 1024,
    writeDiffuseIblBuffer: (...args: unknown[]) => writes.push(args),
    cancelViewerSpecularRequest: () => { cancelled++; },
    prepareViewerSpecularEnvironment: async (...args: unknown[]) => { workerRequests.push(args); },
    updateSpecularIblStatus() {},
  };
  const controller = createViewerDiffuseEnvironmentController(ctx as any);
  return { ctx, controller, writes, workerRequests, get cancelled() { return cancelled; } };
}

test('generated HDR is projected and committed to the viewer diffuse buffer', () => {
  const f = fixture();
  const bytes = f.controller.generatedDiffuseHdrFixture();
  f.controller.applyLocalDiffuseHdr(bytes, 'fixture', 0);
  assert.match(f.controller.state.viewerDiffuseEnvironmentLabel, /fixture \(32×16\)/);
  assert.equal(f.controller.state.viewerDiffuseHdrBytes, bytes);
  assert.equal(f.writes.length, 1);
  assert.match(f.ctx.diffuseIblStatus.textContent, /Enabled/);
});

test('late file read cannot replace a newer reset environment', async () => {
  const f = fixture();
  const read = deferred<ArrayBuffer>();
  const file = { size: 100, name: 'old.hdr', arrayBuffer: () => read.promise };
  const loading = f.controller.loadLocalDiffuseHdr(file as File);
  f.controller.resetDiffuseHdrEnvironment();
  read.resolve(new ArrayBuffer(0));
  await loading;
  assert.equal(f.controller.state.viewerDiffuseEnvironmentLabel, 'procedural 128×64');
  assert.equal(f.controller.state.viewerDiffuseHdrBytes, undefined);
  assert.equal(f.writes.length, 1);
  assert.equal(f.cancelled, 2);
});

test('oversize selection cancels prior specular work before rejecting without reading', async () => {
  const f = fixture();
  let reads = 0;
  await f.controller.loadLocalDiffuseHdr({ size: f.ctx.MAX_VIEWER_HDR_INPUT_BYTES + 1, name: 'large.hdr',
    arrayBuffer: async () => { reads++; return new ArrayBuffer(0); } } as File);
  assert.equal(f.cancelled, 1);
  assert.equal(reads, 0);
  assert.equal(f.controller.state.viewerDiffuseEnvironmentLabel, 'baseline');
  assert.match(f.ctx.diffuseHdrStatus.textContent, /exceeds/);
});

test('specular mode delegates HDR generation with revision and retains existing diffuse state', () => {
  const f = fixture();
  f.ctx.specularIblToggle.checked = true;
  const bytes = f.controller.generatedDiffuseHdrFixture();
  f.controller.applyLocalDiffuseHdr(bytes, 'new.hdr', 0);
  assert.equal(f.workerRequests.length, 1);
  assert.deepEqual(f.workerRequests[0], [bytes, 'new.hdr', 1, 0]);
  assert.equal(f.controller.state.viewerDiffuseEnvironmentLabel, 'baseline');
  assert.equal(f.writes.length, 0);
});
