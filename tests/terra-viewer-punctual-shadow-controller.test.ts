import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerPunctualShadowController, type ViewerPunctualShadowFrameState, type ViewerPunctualShadowInput } from '../src/terra/viewer/lighting/viewer-punctual-shadow-controller.ts';
import type { TerraPunctualShadowSceneAdapter, TerraPunctualShadowSceneFrame } from '../src/terra/gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
const modes = {
  directPbrEnabled: true, directionalShadowActive: false, cascadedShadowActive: false, ssaoActive: false,
  clusterActive: false, workgroupCompactActive: false, skinningActive: false, morphActive: false,
  mirrorWindingCompatible: true, hizActive: false, specularIblActive: false, attributeAwareLodActive: false,
};
function fixture() {
  const update = deferred<TerraPunctualShadowSceneFrame>();
  const fence = deferred<void>();
  const adapter = { sources: [], updateFrame: () => update.promise } as unknown as TerraPunctualShadowSceneAdapter;
  const device = { lost: new Promise(() => {}), queue: { onSubmittedWorkDone: () => fence.promise } } as unknown as GPUDevice;
  let input: ViewerPunctualShadowInput = {
    device, adapter, pipelines: { errors: {}, dispose() {} }, sceneUniformBuffer: {} as GPUBuffer,
    diffuseShUniformBuffer: {} as GPUBuffer, sceneGeneration: 7, requested: false, sourceValue: '',
    punctualLightEnabled: true, modes, lightingMode: 'punctual-direct', getNodeWorldMatrix: () => undefined,
  };
  const published: ViewerPunctualShadowFrameState[] = [];
  const ui: string[] = [];
  const controller = createViewerPunctualShadowController({
    read: () => input, publish: state => published.push(state), setUi: state => ui.push(state.status),
  });
  const result = { mode: 'baseline', sceneGeneration: 7, frameVersion: 1, casters: [],
    selection: { kind: 'none' } } as unknown as TerraPunctualShadowSceneFrame;
  return { controller, published, ui, update, fence, result, setInput: (next: ViewerPunctualShadowInput) => { input = next; }, getInput: () => input };
}
test('publishes baseline plan only for current frame and retires on disposal', async () => {
  const f = fixture();
  const pending = f.controller.update();
  f.update.resolve(f.result);
  await pending;
  assert.equal(f.published.at(-1)?.plan?.mode, 'direct-baseline');
  assert.ok(f.ui.length);
  let done = false;
  const disposing = f.controller.dispose().then(() => { done = true; });
  await Promise.resolve();
  assert.equal(done, false);
  f.fence.resolve();
  await disposing;
  assert.equal(done, true);
  assert.deepEqual(f.published.at(-1), {});
});
test('selected spot path uploads exact caster bytes and encodes the shadow pass', async () => {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true,
    value: { VERTEX: 1, INDEX: 2, COPY_DST: 4, UNIFORM: 8 } });
  const writes = new Map<GPUBuffer, Uint8Array>();
  const created: Array<GPUBuffer & { destroyed: boolean }> = [];
  const device = {
    lost: new Promise(() => {}), pushErrorScope() {}, popErrorScope: async () => null,
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createBuffer: ({ size }: GPUBufferDescriptor) => {
      const buffer = { size, destroyed: false, destroy() { this.destroyed = true; } } as GPUBuffer & { destroyed: boolean };
      created.push(buffer); return buffer;
    },
    queue: {
      onSubmittedWorkDone: async () => undefined,
      writeBuffer(buffer: GPUBuffer, _offset: number, data: ArrayBufferView) {
        writes.set(buffer, new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
      },
    },
  } as unknown as GPUDevice;
  const matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const identity = { lightIndex: 0, nodeIndex: 3, sceneGeneration: 7, frameVersion: 1 };
  const target = { view: {} as GPUTextureView };
  const lightBuffer = { status: 'ready', lightCount: 1 };
  const positions = new Float32Array([0.25, 1, -2, 3, 4, 5, 6, 7, 8]);
  const indices = new Uint32Array([0, 1, 2]);
  const frame = {
    mode: 'shadow-ready', sceneGeneration: 7, frameVersion: 1, selectedLightIndex: 0, selectedNodeIndex: 3,
    selectedNodeWorldMatrix: matrix, selection: { kind: 'spot', ...identity },
    spotFrame: { enabled: true, validatedForCurrentFrame: true, identity, lightViewProjection: matrix },
    map: { kind: 'spot', target, owner: { status: 'ready', target } },
    lights: [{ type: 'spot' }], lightBuffer,
    casters: [{ positions, indices, worldMatrix: matrix }],
  } as unknown as TerraPunctualShadowSceneFrame;
  const adapter = { sources: [{ lightIndex: 0, nodeIndex: 3, kind: 'spot', name: 'Spot' }],
    updateFrame: async () => frame } as unknown as TerraPunctualShadowSceneAdapter;
  const selected = { writeFrame() {}, createSceneGroup: () => ({}), createReceiverGroup: () => ({}) };
  const input = { device, adapter, pipelines: { spot: selected, errors: {}, dispose() {} },
    sceneUniformBuffer: {}, diffuseShUniformBuffer: {}, sceneGeneration: 7, requested: true, sourceValue: '0',
    punctualLightEnabled: true, modes, lightingMode: 'punctual-direct', getNodeWorldMatrix: () => matrix } as unknown as ViewerPunctualShadowInput;
  let state: ViewerPunctualShadowFrameState = {};
  const controller = createViewerPunctualShadowController({ read: () => input, publish: value => { state = value; }, setUi() {} });
  await controller.update();
  assert.equal(state.plan?.mode, 'selected-shadow');
  assert.deepEqual(writes.get(created[0]!), new Uint8Array(positions.buffer));
  assert.deepEqual(writes.get(created[1]!), new Uint8Array(indices.buffer));
  const calls: string[] = [];
  controller.encodeCasters({ beginRenderPass() { calls.push('begin'); return {
    setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
    drawIndexed(count: number) { calls.push('draw ' + count); }, end() { calls.push('end'); },
  }; } } as unknown as GPUCommandEncoder);
  assert.deepEqual(calls, ['begin', 'draw 3', 'end']);
  await controller.dispose();
  assert.ok(created.every(buffer => buffer.destroyed));
});

test('reset cancels a pending scene frame and the controller remains reusable', async () => {
  const f = fixture();
  const pending = f.controller.update();
  const resetting = f.controller.reset();
  f.update.resolve(f.result);
  await pending;
  await resetting;
  assert.equal(f.published.some(state => state.frame), false);
  await f.controller.update();
  assert.equal(f.published.at(-1)?.plan?.mode, 'direct-baseline');
  f.fence.resolve();
  await f.controller.dispose();
});

test('failed setup updates status without changing disabled control', async () => {
  const f = fixture();
  const failedAdapter = { sources: [], updateFrame: async () => { throw new Error('setup failed'); } } as unknown as TerraPunctualShadowSceneAdapter;
  const ui: Array<{ status: string; disabled?: boolean }> = [];
  const input = { ...f.getInput(), adapter: failedAdapter };
  const controller = createViewerPunctualShadowController({ read: () => input, publish() {}, setUi: value => ui.push(value) });
  await controller.update();
  assert.match(ui[0]!.status, /setup failed/);
  assert.equal(ui[0]!.disabled, undefined);
  f.fence.resolve();
  await controller.dispose();
});

test('cancelled scene request never publishes an old frame', async () => {
  const f = fixture();
  const pending = f.controller.update();
  f.setInput({ ...f.getInput(), sceneGeneration: 8 });
  f.controller.invalidate();
  f.update.resolve(f.result);
  await pending;
  assert.equal(f.published.some(state => state.frame), false);
  assert.equal(f.ui.length, 0);
  f.fence.resolve();
  await f.controller.dispose();
});
