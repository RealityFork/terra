import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildTerraPunctualLightAnimatedDemoGlb,
  buildTerraPunctualLightDemoGlb,
} from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { createTerraPunctualShadowSceneAdapter, type TerraPunctualShadowSceneFrame } from '../src/terra/gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';
import {
  commitTerraPunctualShadowRequestCandidate,
  createTerraPunctualShadowRequestEpoch,
  planTerraPunctualShadowViewerFrame,
  resolveTerraPunctualShadowViewerUiState,
} from '../src/terra/gltf/lighting/gltf-punctual-shadow-viewer-planner.ts';
import type { TerraPunctualViewerModeState } from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';

class BufferMock {
  readonly bytes: Uint8Array<ArrayBuffer>;
  destroyed = false;
  constructor(readonly size: number) { this.bytes = new Uint8Array(new ArrayBuffer(size)); }
  destroy(): void { this.destroyed = true; }
}
class TextureMock {
  destroyed = false;
  constructor(readonly descriptor: GPUTextureDescriptor) {}
  createView(): GPUTextureView { return {} as GPUTextureView; }
  destroy(): void { this.destroyed = true; }
}
function fakeDevice() {
  let resolveLoss!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLoss = resolve; });
  const device = {
    lost,
    limits: { maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20, maxStorageBuffersPerShaderStage: 4,
      maxTextureDimension2D: 2048, maxTextureArrayLayers: 256 },
    pushErrorScope() {}, popErrorScope: async () => null,
    createBuffer: (descriptor: GPUBufferDescriptor) => new BufferMock(descriptor.size) as unknown as GPUBuffer,
    createTexture: (descriptor: GPUTextureDescriptor) => new TextureMock(descriptor) as unknown as GPUTexture,
    queue: {
      writeBuffer(target: GPUBuffer, offset: number, data: ArrayBuffer | ArrayBufferView) {
        const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        (target as unknown as BufferMock).bytes.set(bytes, offset);
      },
      onSubmittedWorkDone: async () => undefined,
    },
  } as unknown as GPUDevice;
  return { device, lose: () => resolveLoss({ reason: 'unknown', message: 'test loss' } as GPUDeviceLostInfo) };
}
const modes = (): TerraPunctualViewerModeState => ({
  directPbrEnabled: true, directionalShadowActive: false, cascadedShadowActive: false,
  ssaoActive: false, clusterActive: false, workgroupCompactActive: false,
  skinningActive: false, morphActive: false, mirrorWindingCompatible: true,
  hizActive: false, specularIblActive: false, attributeAwareLodActive: false,
});
async function makeAdapter(animated = true) {
  const { device, lose } = fakeDevice();
  const adapter = await createTerraPunctualShadowSceneAdapter(device,
    animated ? buildTerraPunctualLightAnimatedDemoGlb() : buildTerraPunctualLightDemoGlb(), { mapDimension: 16 });
  return { adapter, lose };
}
async function pointFrame(adapter: Awaited<ReturnType<typeof createTerraPunctualShadowSceneAdapter>>, version = 1, time = 0) {
  return adapter.updateFrame({ sceneGeneration: 41, frameVersion: version, selectedLightIndex: 1, selectedNodeIndex: 3, timeSeconds: time });
}
function input(shadowFrame: TerraPunctualShadowSceneFrame, overrides: Record<string, unknown> = {}) {
  return {
    requested: true,
    modes: modes(),
    mainFrame: {
      lightingMode: 'punctual-direct' as const,
      sceneGeneration: shadowFrame.sceneGeneration,
      frameVersion: shadowFrame.frameVersion,
      lightBuffer: shadowFrame.lightBuffer,
      selectedNodeWorldMatrix: shadowFrame.selectedNodeWorldMatrix,
    },
    shadowFrame,
    selectedLightIndex: shadowFrame.selectedLightIndex,
    selectedNodeIndex: shadowFrame.selectedNodeIndex,
    ...overrides,
  };
}

test('deferred caster candidate is discarded after viewer request invalidation and current candidate commits', async () => {
  const epoch = createTerraPunctualShadowRequestEpoch();
  const staleStamp = epoch.capture();
  let resolveSetup!: (value: { buffers: BufferMock[] }) => void;
  const deferredSetup = new Promise<{ buffers: BufferMock[] }>(resolve => { resolveSetup = resolve; });
  const staleBuffer = new BufferMock(64);
  let stalePublished = false;
  const pending = deferredSetup.then(candidate => commitTerraPunctualShadowRequestCandidate(
    epoch.isCurrent(staleStamp), candidate,
    () => { stalePublished = true; },
    value => { for (const buffer of value.buffers) buffer.destroy(); },
  ));

  // Toggle, selected-source, animation-reset, and scene-release handlers share this invalidation epoch.
  epoch.invalidate();
  resolveSetup({ buffers: [staleBuffer] });
  assert.equal(await pending, false);
  assert.equal(stalePublished, false);
  assert.equal(staleBuffer.destroyed, true);

  const currentStamp = epoch.capture();
  let currentPublished = false;
  const currentBuffer = new BufferMock(64);
  assert.equal(commitTerraPunctualShadowRequestCandidate(
    epoch.isCurrent(currentStamp), { buffers: [currentBuffer] },
    () => { currentPublished = true; },
    value => { for (const buffer of value.buffers) buffer.destroy(); },
  ), true);
  assert.equal(currentPublished, true);
  assert.equal(currentBuffer.destroyed, false);
});

test('viewer planner selects exactly the current point or spot source and emits matching shader variant', async () => {
  const { adapter } = await makeAdapter();
  try {
    const point = await pointFrame(adapter, 1, 0);
    const pointPlan = planTerraPunctualShadowViewerFrame(input(point));
    assert.equal(pointPlan.mode, 'selected-shadow');
    assert.equal(pointPlan.kind, 'point');
    assert.equal(pointPlan.selectedLightIndex, 1);
    assert.equal(pointPlan.selectedNodeIndex, 3);
    assert.equal(pointPlan.shaderVariant?.kind, 'point');
    assert.equal(pointPlan.map, point.map);
    assert.equal(resolveTerraPunctualShadowViewerUiState(true, pointPlan, adapter.sources).checked, true);
    assert.deepEqual(adapter.sources.map(source=>[source.lightIndex,source.nodeIndex,source.kind]),[[1,3,'point'],[2,4,'spot']]);

    const spot = await adapter.updateFrame({ sceneGeneration: 41, frameVersion: 2, selectedLightIndex: 2, selectedNodeIndex: 4, timeSeconds: 1 });
    const spotPlan = planTerraPunctualShadowViewerFrame(input(spot, { selectedLightIndex: 2, selectedNodeIndex: 4 }));
    assert.equal(spotPlan.mode, 'selected-shadow');
    assert.equal(spotPlan.kind, 'spot');
    assert.equal(spotPlan.shaderVariant?.kind, 'spot');
    assert.equal(resolveTerraPunctualShadowViewerUiState(true, spotPlan, adapter.sources).status, 'Ready · selected spot source shadow is active.');
  } finally { await adapter.dispose(); }
});

test('planner fails open when direct frame, buffer object, source/node, or scene/frame identity differs', async () => {
  const { adapter } = await makeAdapter();
  try {
    const frame = await pointFrame(adapter);
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, { requested: false })).mode, 'direct-baseline');
    assert.match(planTerraPunctualShadowViewerFrame(input(frame, { requested: false })).reason!, /disabled/);
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, { selectedNodeIndex: 4 })).mode, 'direct-baseline');
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, { selectedLightIndex: 2 })).mode, 'direct-baseline');
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, {
      mainFrame: { ...input(frame).mainFrame, frameVersion: 2 },
    })).mode, 'direct-baseline');
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, {
      mainFrame: { ...input(frame).mainFrame, sceneGeneration: 42 },
    })).mode, 'direct-baseline');
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, {
      mainFrame: { ...input(frame).mainFrame, lightingMode: 'fallback' },
    })).mode, 'direct-baseline');
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame, {
      mainFrame: { ...input(frame).mainFrame, lightBuffer: { status: 'ready' } },
    })).mode, 'direct-baseline');
    const wrongMatrix = new Float32Array(frame.selectedNodeWorldMatrix!);
    wrongMatrix[12] += 1;
    const movedMainNode = planTerraPunctualShadowViewerFrame(input(frame, {
      mainFrame: { ...input(frame).mainFrame, selectedNodeWorldMatrix: wrongMatrix },
    }));
    assert.equal(movedMainNode.mode, 'direct-baseline');
    assert.match(movedMainNode.reason!, /node transform/);
    assert.equal(resolveTerraPunctualShadowViewerUiState(true,
      planTerraPunctualShadowViewerFrame(input(frame, { selectedNodeIndex: 4 })),adapter.sources).checked, false);
    const unavailable=resolveTerraPunctualShadowViewerUiState(true,planTerraPunctualShadowViewerFrame(input(frame)),[]);
    assert.equal(unavailable.checked,false);
    assert.equal(unavailable.disabled,true);
  } finally { await adapter.dispose(); }
});

test('all incompatible viewer paths gate selected shadows to baseline', async () => {
  const { adapter } = await makeAdapter();
  try {
    const frame = await pointFrame(adapter);
    const unsupported: Array<keyof TerraPunctualViewerModeState> = [
      'directionalShadowActive', 'cascadedShadowActive', 'ssaoActive', 'clusterActive',
      'workgroupCompactActive', 'skinningActive', 'morphActive', 'hizActive',
      'specularIblActive', 'attributeAwareLodActive',
    ];
    for (const field of unsupported) {
      const gateModes = { ...modes(), [field]: true } as TerraPunctualViewerModeState;
      const plan = planTerraPunctualShadowViewerFrame(input(frame, { modes: gateModes }));
      assert.equal(plan.mode, 'direct-baseline', field + ' must suppress point/spot shadow binding');
      assert.ok(plan.reason);
    }
    const badWinding = planTerraPunctualShadowViewerFrame(input(frame, {
      modes: { ...modes(), mirrorWindingCompatible: false },
    }));
    assert.equal(badWinding.mode, 'direct-baseline');
    assert.match(badWinding.reason!, /mirror winding/);
  } finally { await adapter.dispose(); }
});

test('scene replacement, animated frame changes, stale maps and device loss are identity gates', async () => {
  const { adapter, lose } = await makeAdapter();
  try {
    const frame0 = await pointFrame(adapter, 1, 0);
    const plan0 = planTerraPunctualShadowViewerFrame(input(frame0));
    assert.equal(plan0.mode, 'selected-shadow');
    const frame1 = await pointFrame(adapter, 2, 1);
    const plan1 = planTerraPunctualShadowViewerFrame(input(frame1));
    assert.equal(plan1.mode, 'selected-shadow');
    assert.equal(plan1.frameVersion, 2);
    assert.notDeepEqual(frame0.pointFrame?.position, frame1.pointFrame?.position);
    assert.equal(planTerraPunctualShadowViewerFrame(input(frame0, {
      mainFrame: { ...input(frame0).mainFrame, frameVersion: 2 },
    })).mode, 'direct-baseline');

    lose(); await Promise.resolve(); await Promise.resolve();
    const lostPlan = planTerraPunctualShadowViewerFrame(input(frame1));
    assert.equal(lostPlan.mode, 'direct-baseline');
    assert.match(lostPlan.reason!, /unavailable|mismatch|stale/);
  } finally { await adapter.dispose(); }
});
