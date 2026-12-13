import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  buildTerraPunctualLightAnimatedDemoGlb,
  buildTerraPunctualLightDemoGlb,
} from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import {
  createTerraPunctualShadowSceneAdapter,
  type TerraPunctualShadowSceneAdapter,
} from '../src/terra/gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';

class FakeBuffer {
  readonly bytes: Uint8Array<ArrayBuffer>;
  destroyed = false;
  constructor(readonly size: number) { this.bytes = new Uint8Array(new ArrayBuffer(size)); }
  destroy(): void { this.destroyed = true; }
}
class FakeTexture {
  readonly views: unknown[] = [];
  destroyed = false;
  constructor(readonly descriptor: GPUTextureDescriptor) {}
  createView(descriptor?: GPUTextureViewDescriptor): GPUTextureView {
    const view = { descriptor };
    this.views.push(view);
    return view as unknown as GPUTextureView;
  }
  destroy(): void { this.destroyed = true; }
}
function fakeDevice() {
  let lose!: (info: GPUDeviceLostInfo) => void;
  let fence: Promise<void> = Promise.resolve();
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lose = resolve; });
  const buffers: FakeBuffer[] = [];
  const textures: FakeTexture[] = [];
  const scopes: string[] = [];
  let writes = 0;
  let failNextWrite = false;
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxStorageBuffersPerShaderStage: 4,
      maxTextureDimension2D: 2048,
      maxTextureArrayLayers: 256,
    },
    lost,
    pushErrorScope: (kind: string) => { scopes.push(kind); },
    popErrorScope: async () => { scopes.pop(); return null; },
    createBuffer: (descriptor: GPUBufferDescriptor) => {
      const buffer = new FakeBuffer(descriptor.size); buffers.push(buffer); return buffer as unknown as GPUBuffer;
    },
    createTexture: (descriptor: GPUTextureDescriptor) => {
      const texture = new FakeTexture(descriptor); textures.push(texture); return texture as unknown as GPUTexture;
    },
    queue: {
      writeBuffer: (target: GPUBuffer, offset: number, source: ArrayBuffer | ArrayBufferView) => {
        if (failNextWrite) { failNextWrite = false; throw new Error('mock writeBuffer failure'); }
        const buffer = target as unknown as FakeBuffer;
        const sourceBytes = source instanceof ArrayBuffer
          ? new Uint8Array(source)
          : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
        buffer.bytes.set(sourceBytes, offset); writes++;
      },
      onSubmittedWorkDone: () => fence,
    },
  } as unknown as GPUDevice;
  return {
    device, buffers, textures, scopes,
    get writes() { return writes; },
    failWrite() { failNextWrite = true; },
    lose() { lose({ reason: 'unknown', message: 'test device loss' } as GPUDeviceLostInfo); },
    setFence(value: Promise<void>) { fence = value; },
  };
}
function floats(buffer: FakeBuffer): Float32Array {
  return new Float32Array(buffer.bytes.buffer, buffer.bytes.byteOffset, buffer.bytes.byteLength / 4);
}
function packGlb(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const align4 = (value: number) => Math.ceil(value / 4) * 4;
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonBytes = align4(json.byteLength), binBytes = align4(binary.byteLength);
  const total = 12 + 8 + jsonBytes + 8 + binBytes;
  const result = new Uint8Array(total), view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonBytes, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonBytes); result.set(json, 20);
  const binHeader = 20 + jsonBytes;
  view.setUint32(binHeader, binBytes, true); view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(binary, binHeader + 8);
  return result;
}
async function create(bytes = buildTerraPunctualLightDemoGlb(), mapDimension = 32) {
  const control = fakeDevice();
  const adapter = await createTerraPunctualShadowSceneAdapter(control.device, bytes, { mapDimension });
  return { control, adapter };
}
function update(adapter: TerraPunctualShadowSceneAdapter, frameVersion: number, light: number, node: number, timeSeconds?: number) {
  return adapter.updateFrame({ sceneGeneration: 7, frameVersion, selectedLightIndex: light, selectedNodeIndex: node, timeSeconds });
}

test('selected point/spot shadow map follows the same animated scene and OPAQUE caster instances', async () => {
  const { control, adapter } = await create(buildTerraPunctualLightAnimatedDemoGlb());
  try {
    assert.equal(adapter.status, 'ready');
    const start = await update(adapter, 1, 1, 3, 0);
    assert.equal(start.mode, 'shadow-ready');
    assert.equal(start.selection.kind, 'point');
    assert.equal(start.selection.lightIndex, 1);
    assert.equal(start.selection.nodeIndex, 3);
    assert.equal(start.pointFrame?.validatedForCurrentFrame, true);
    assert.equal(start.map?.kind, 'point');
    assert.equal(start.casters.length, 1);
    assert.equal(start.casters[0]!.nodeIndex, 1);
    assert.equal(start.casters[0]!.cullMode, 'none');
    assert.equal(start.casters[0]!.indices.length % 3, 0);
    const initialCasterMatrix = start.casters[0]!.worldMatrix;
    assert.equal(start.lightBuffer?.lightCount, 3);
    assert.equal(start.map?.target.byteLength, 32 * 32 * 6 * 4);
    assert.deepEqual(start.pointFrame?.position.map(Math.fround), [2.25, Math.fround(2.1), 2]);
    const firstTexture = start.map?.target.texture as unknown as FakeTexture;

    adapter.importedScene!.scene.getNode(1)!.setLocalMatrix(new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0.5,0,0,1]));
    const movedPoint = await update(adapter, 2, 1, 3, 1);
    assert.equal(movedPoint.mode, 'shadow-ready');
    assert.notDeepEqual(movedPoint.casters[0]!.worldMatrix, initialCasterMatrix);
    assert.equal(movedPoint.casters[0]!.worldMatrix[12], Math.fround(0.75));
    assert.equal(movedPoint.pointFrame?.identity.frameVersion, 2);
    assert.deepEqual(movedPoint.pointFrame?.position.map(Math.fround), [0.25, Math.fround(2.1), 2]);
    assert.equal(control.writes, 2, 'light buffer uploads initial and changed animated node pose');
    assert.notDeepEqual(movedPoint.pointFrame?.faceViewProjections, start.pointFrame?.faceViewProjections);

    const spot = await update(adapter, 3, 2, 4, 1);
    assert.equal(spot.mode, 'shadow-ready');
    assert.equal(spot.selection.kind, 'spot');
    assert.equal(spot.spotFrame?.identity.nodeIndex, 4);
    assert.equal(spot.map?.kind, 'spot');
    assert.equal(spot.map?.target.width, 32);
    assert.equal(firstTexture.destroyed, true, 'switching selected light kind retires the old map');
    assert.equal(adapter.activeMap?.kind, 'spot');
    assert.equal(adapter.activeMap?.byteLength, 32 * 32 * 4);

    const directOnly = await update(adapter, 4, 0, 2, 1);
    assert.equal(directOnly.mode, 'baseline');
    assert.equal(directOnly.selection.kind, 'none');
    assert.equal(directOnly.map, undefined);
    assert.equal(adapter.activeMap, undefined);
    assert.equal((spot.map?.target.texture as unknown as FakeTexture).destroyed, true);
  } finally {
    await adapter.dispose();
  }
  assert.equal(adapter.status, 'disposed');
  assert.equal(control.scopes.length, 0);
});

test('unchanged animation frame does not reupload lights but receives a fresh frame identity', async () => {
  const { control, adapter } = await create(buildTerraPunctualLightAnimatedDemoGlb());
  try {
    const first = await update(adapter, 10, 1, 3, 0.5);
    const writes = control.writes;
    const again = await update(adapter, 11, 1, 3, 0.5);
    assert.equal(first.mode, 'shadow-ready');
    assert.equal(again.mode, 'shadow-ready');
    assert.equal(again.pointFrame?.identity.frameVersion, 11);
    assert.equal(control.writes, writes);
    assert.equal(again.map?.target.texture, first.map?.target.texture);
  } finally { await adapter.dispose(); }
});

test('MASK/BLEND caster subset and mismatched selected node fail open without truncating lights', async () => {
  const glb = buildTerraPunctualLightDemoGlb();
  const parsed = parseGLB(glb);
  const document = structuredClone(parsed.json) as unknown as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  materials[0]!.alphaMode = 'BLEND';
  const blended = packGlb(document, parsed.bin!);
  const { adapter } = await create(blended);
  try {
    const blendFrame = await update(adapter, 1, 1, 3);
    assert.equal(blendFrame.mode, 'baseline');
    assert.match(blendFrame.reason!, /non-OPAQUE/);
    assert.equal(blendFrame.casters.length, 0);
    assert.equal(adapter.activeMap, undefined);
  } finally { await adapter.dispose(); }

  const second = await create();
  try {
    const mismatch = await update(second.adapter, 1, 1, 4);
    assert.equal(mismatch.mode, 'baseline');
    assert.equal(mismatch.selection.kind, 'none');
    assert.match(mismatch.reason!, /requested point light node/);
    assert.equal(second.adapter.activeMap, undefined);
  } finally { await second.adapter.dispose(); }
});

test('requested GLB scene uses only its light bindings and caster instances', async () => {
  const source = parseGLB(buildTerraPunctualLightDemoGlb());
  const document = structuredClone(source.json) as unknown as Record<string, unknown>;
  const nodes = document.nodes as Array<Record<string, unknown>>;
  nodes.push(
    { name: 'Second scene caster', mesh: 0 },
    { name: 'Second scene point', translation: [-3, 4, 1], extensions: { KHR_lights_punctual: { light: 1 } } },
  );
  const scenes = document.scenes as Array<Record<string, unknown>>;
  scenes.push({ name: 'Selected point-only shadow scene', nodes: [5, 6] });
  const bytes = packGlb(document, source.bin!);
  const control = fakeDevice();
  const adapter = await createTerraPunctualShadowSceneAdapter(control.device, bytes, { sceneIndex: 1, mapDimension: 16 });
  try {
    assert.deepEqual(adapter.sources.map(source=>[source.lightIndex,source.nodeIndex,source.kind]),[[0,6,'point']]);
    const frame = await adapter.updateFrame({ sceneGeneration: 3, frameVersion: 1, selectedLightIndex: 0, selectedNodeIndex: 6 });
    assert.equal(frame.mode, 'shadow-ready');
    assert.equal(frame.lights?.length, 1);
    assert.equal(frame.selectedLightIndex, 0);
    assert.equal(frame.selectedNodeIndex, 6);
    assert.equal(frame.casters.length, 1);
    assert.equal(frame.casters[0]!.nodeIndex, 5);
    assert.deepEqual(frame.pointFrame?.position, [-3, 4, 1]);
  } finally { await adapter.dispose(); }
});

test('failed animated light-buffer update retires stale shadow and does not expose old bindings', async () => {
  const { control, adapter } = await create(buildTerraPunctualLightAnimatedDemoGlb());
  try {
    const ready = await update(adapter, 1, 1, 3, 0);
    assert.equal(ready.mode, 'shadow-ready');
    const oldTexture = ready.map?.target.texture as unknown as FakeTexture;
    control.failWrite();
    const failed = await update(adapter, 2, 1, 3, 1);
    assert.equal(failed.mode, 'baseline');
    assert.match(failed.reason!, /mock writeBuffer failure/);
    assert.equal(failed.lightBuffer, undefined);
    assert.equal(failed.map, undefined);
    assert.equal(adapter.activeMap, undefined);
    assert.equal(oldTexture.destroyed, true);
  } finally { await adapter.dispose(); }
});

test('invalid time and resource limits return baseline or reject before GPU allocation', async () => {
  const control = fakeDevice();
  await assert.rejects(createTerraPunctualShadowSceneAdapter(control.device, buildTerraPunctualLightDemoGlb(), { mapDimension: 1025 }), /mapDimension/);
  assert.equal(control.textures.length, 0);
  const { adapter } = await create();
  try {
    const invalid = await adapter.updateFrame({ sceneGeneration: 7, frameVersion: 1, selectedLightIndex: 1, selectedNodeIndex: 3, timeSeconds: Number.NaN });
    assert.equal(invalid.mode, 'baseline');
    assert.match(invalid.reason!, /timeSeconds/);
    assert.equal(adapter.activeMap, undefined);
  } finally { await adapter.dispose(); }
});

test('device loss hides light and shadow bindings and disposal drains owned resources', async () => {
  const { control, adapter } = await create();
  const frame = await update(adapter, 1, 1, 3);
  assert.equal(frame.mode, 'shadow-ready');
  const texture = frame.map?.target.texture as unknown as FakeTexture;
  control.lose(); await Promise.resolve(); await Promise.resolve();
  assert.equal(adapter.status, 'device-lost');
  const lostFrame = await update(adapter, 2, 1, 3);
  assert.equal(lostFrame.mode, 'baseline');
  await adapter.dispose();
  assert.equal(texture.destroyed, true);
  assert.equal(adapter.status, 'disposed');
});
