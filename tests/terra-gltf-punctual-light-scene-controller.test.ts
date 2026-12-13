import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  buildTerraPunctualLightAnimatedDemoGlb,
  buildTerraPunctualLightDemoGlb,
} from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import {
  createTerraPunctualLightSceneController,
  type TerraPunctualLightSceneController,
} from '../src/terra/gltf/lighting/gltf-punctual-light-scene-controller.ts';

class FakeGpuBuffer {
  readonly bytes: Uint8Array<ArrayBuffer>;
  destroyed = false;
  constructor(readonly size: number) { this.bytes = new Uint8Array(new ArrayBuffer(size)); }
  destroy(): void { this.destroyed = true; }
}
interface FakeDeviceControl {
  device: GPUDevice;
  buffers: FakeGpuBuffer[];
  writes: number;
  failNextWrite: boolean;
  resolveLoss(): void;
  setQueueFence(promise: Promise<void>): void;
}
function fakeDevice(): FakeDeviceControl {
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  let queueFence: Promise<void> = Promise.resolve();
  const buffers: FakeGpuBuffer[] = [];
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const control: FakeDeviceControl = {
    device: undefined as unknown as GPUDevice,
    buffers,
    writes: 0,
    failNextWrite: false,
    resolveLoss: () => resolveLost({ reason: 'unknown', message: 'mock loss' } as GPUDeviceLostInfo),
    setQueueFence: (promise) => { queueFence = promise; },
  };
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxStorageBuffersPerShaderStage: 4,
    },
    lost,
    pushErrorScope: () => undefined,
    popErrorScope: async () => null,
    createBuffer: (descriptor: GPUBufferDescriptor) => {
      const buffer = new FakeGpuBuffer(descriptor.size);
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    queue: {
      writeBuffer: (bufferValue: GPUBuffer, offset: number, source: ArrayBuffer | ArrayBufferView) => {
        if (control.failNextWrite) {
          control.failNextWrite = false;
          throw new Error('mock writeBuffer failure');
        }
        const buffer = bufferValue as unknown as FakeGpuBuffer;
        const sourceBytes = source instanceof ArrayBuffer
          ? new Uint8Array(source)
          : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
        buffer.bytes.set(sourceBytes, offset);
        control.writes += 1;
      },
      onSubmittedWorkDone: () => queueFence,
    },
  } as unknown as GPUDevice;
  control.device = device;
  return control;
}
function localTranslation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1]);
}
function readFirstLightPosition(buffer: FakeGpuBuffer): number[] {
  const data = new Float32Array(buffer.bytes.buffer, buffer.bytes.byteOffset, buffer.bytes.byteLength / 4);
  return [data[4]!, data[5]!, data[6]!];
}
function packGlb(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const align4 = (value: number) => Math.ceil(value / 4) * 4;
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonBytes = align4(json.byteLength);
  const binBytes = align4(binary.byteLength);
  const total = 12 + 8 + jsonBytes + 8 + binBytes;
  const result = new Uint8Array(total);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonBytes, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonBytes); result.set(json, 20);
  const binHeader = 20 + jsonBytes;
  view.setUint32(binHeader, binBytes, true); view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(binary, binHeader + 8);
  return result;
}
async function controllerFor(
  control: FakeDeviceControl,
  bytes = buildTerraPunctualLightDemoGlb(),
  options: { sceneIndex?: number; maxLights?: number } = {},
): Promise<TerraPunctualLightSceneController> {
  return createTerraPunctualLightSceneController(control.device, bytes, options);
}

test('controller imports selected scene and uploads only after punctual node world matrices change', async () => {
  const control = fakeDevice();
  const controller = await controllerFor(control);
  try {
    assert.equal(controller.status, 'direct-ready');
    assert.ok(controller.importedScene);
    assert.equal(controller.lightBuffer?.lightCount, 3);
    assert.equal(controller.uploadCount, 1);
    assert.equal(control.writes, 1);

    const unchanged = controller.updateFrame();
    assert.equal(unchanged.mode, 'punctual-direct');
    assert.equal(unchanged.uploaded, false);
    assert.equal(controller.uploadCount, 1);
    assert.equal(control.writes, 1);

    const pointNode = controller.importedScene!.scene.getNode(3)!;
    pointNode.setLocalMatrix(localTranslation(0, 2, 2));
    const changed = controller.updateFrame();
    assert.equal(changed.mode, 'punctual-direct');
    assert.equal(changed.uploaded, true);
    assert.equal(controller.uploadCount, 2);
    assert.equal(control.writes, 2);
    const backing = control.buffers[0]!;
    assert.deepEqual(readFirstLightPosition(backing), [0,0,0]); // Directional record remains first.
    const data = new Float32Array(backing.bytes.buffer);
    assert.equal(data[24], 0.25);
    assert.ok(Math.abs(data[25]! - 2.1) < 1e-6);
    assert.equal(data[26], 2);
  } finally {
    await controller.dispose();
  }
});

test('direct-mode gates hide the GPU set and resume without uploading when transforms stayed still', async () => {
  const control = fakeDevice();
  const controller = await controllerFor(control);
  try {
    const gated = controller.updateFrame({ directLightingEligible: false, fallbackReason: 'shadow pass active' });
    assert.equal(gated.mode, 'fallback');
    assert.equal(gated.reason, 'shadow pass active');
    assert.equal(gated.lights, undefined);
    assert.equal(controller.lightBuffer, undefined);

    const resumed = controller.updateFrame({ directLightingEligible: true });
    assert.equal(resumed.mode, 'punctual-direct');
    assert.equal(resumed.uploaded, false);
    assert.equal(controller.lightBuffer?.lightCount, 3);
    assert.equal(control.writes, 1);
  } finally {
    await controller.dispose();
  }
});

test('failed changed-transform upload returns caller fallback and retries the same matrices', async () => {
  const control = fakeDevice();
  const controller = await controllerFor(control);
  try {
    controller.importedScene!.scene.getNode(3)!.setLocalMatrix(localTranslation(-1, 2, 2));
    control.failNextWrite = true;
    const failed = controller.updateFrame();
    assert.equal(failed.mode, 'fallback');
    assert.match(failed.reason!, /mock writeBuffer failure/);
    assert.equal(failed.lights, undefined);
    assert.equal(controller.lightBuffer, undefined);

    const recovered = controller.updateFrame();
    assert.equal(recovered.mode, 'punctual-direct');
    assert.equal(recovered.uploaded, true);
    assert.equal(controller.status, 'direct-ready');
    assert.equal(controller.uploadCount, 2);
    assert.equal(control.writes, 2);
  } finally {
    await controller.dispose();
  }
});

test('light bindings outside the selected GLB scene are omitted and empty scenes fall back', async () => {
  const source = parseGLB(buildTerraPunctualLightDemoGlb());
  const document = structuredClone(source.json) as unknown as Record<string, unknown>;
  const nodes = document.nodes as Array<Record<string, unknown>>;
  nodes.push({
    name: 'Point light in scene two',
    translation: [1, 2, 3],
    extensions: { KHR_lights_punctual: { light: 1 } },
  });
  document.scenes = [
    { name: 'Geometry and three lights', nodes: [0] },
    { name: 'Separate point-only scene', nodes: [5] },
    { name: 'Empty scene', nodes: [] },
  ];
  document.scene = 0;
  const bytes = packGlb(document, source.bin!);
  const control = fakeDevice();
  const sceneZero = await controllerFor(control, bytes, { sceneIndex: 0 });
  const sceneOne = await controllerFor(control, bytes, { sceneIndex: 1 });
  const empty = await controllerFor(control, bytes, { sceneIndex: 2 });
  try {
    assert.equal(sceneZero.status, 'direct-ready');
    assert.equal(sceneZero.lightBuffer?.lightCount, 3);
    assert.equal(sceneOne.status, 'direct-ready');
    assert.equal(sceneOne.lightBuffer?.lightCount, 1);
    assert.equal(empty.status, 'fallback');
    assert.match(empty.reason!, /no node-bound punctual lights/);
    assert.equal(empty.lightBuffer, undefined);
  } finally {
    await Promise.all([sceneZero.dispose(), sceneOne.dispose(), empty.dispose()]);
  }
});

test('core GLB animation moves point and spot nodes and skips unchanged poses', async () => {
  const control = fakeDevice();
  const controller = await controllerFor(control, buildTerraPunctualLightAnimatedDemoGlb());
  try {
    assert.equal(controller.status, 'direct-ready');
    assert.equal(controller.importedScene?.animations.length, 1);
    const clip = controller.importedScene!.animations[0]!;
    assert.equal(clip.duration, 1);

    clip.update(0);
    const start = controller.updateFrame();
    assert.equal(start.mode, 'punctual-direct');
    assert.equal(start.uploaded, false);
    assert.equal(controller.uploadCount, 1);

    clip.update(1);
    const end = controller.updateFrame();
    assert.equal(end.mode, 'punctual-direct');
    assert.equal(end.uploaded, true);
    assert.equal(controller.uploadCount, 2);
    const floats = new Float32Array(control.buffers[0]!.bytes.buffer);
    assert.equal(floats[24], 0.25);
    assert.equal(floats[44], 1.25);

    clip.update(1);
    const repeated = controller.updateFrame();
    assert.equal(repeated.uploaded, false);
    assert.equal(controller.uploadCount, 2);

    clip.update(0.5);
    const middle = controller.updateFrame();
    assert.equal(middle.mode, 'punctual-direct');
    assert.equal(middle.uploaded, true);
    assert.equal(controller.uploadCount, 3);
    const midFloats = new Float32Array(control.buffers[0]!.bytes.buffer);
    assert.equal(midFloats[24], 1.25);
    assert.equal(midFloats[44], -0.25);
  } finally {
    await controller.dispose();
  }
});

test('device loss and idempotent disposal return an explicit fallback', async () => {
  const control = fakeDevice();
  const controller = await controllerFor(control);
  control.resolveLoss();
  await Promise.resolve();
  await Promise.resolve();
  const lost = controller.updateFrame();
  assert.equal(lost.mode, 'fallback');
  assert.equal(lost.status, 'device-lost');
  assert.equal(lost.lights, undefined);
  assert.equal(controller.lightBuffer, undefined);

  let resolveFence!: () => void;
  control.setQueueFence(new Promise<void>((resolve) => { resolveFence = resolve; }));
  const first = controller.dispose();
  const second = controller.dispose();
  let complete = false;
  void second.then(() => { complete = true; });
  await Promise.resolve();
  assert.equal(complete, false);
  resolveFence();
  await Promise.all([first, second]);
  assert.equal(controller.status, 'disposed');
  assert.equal(controller.updateFrame().mode, 'fallback');
});
