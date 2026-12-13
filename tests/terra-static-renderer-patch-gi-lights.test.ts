import assert from 'node:assert/strict';
import test from 'node:test';
import {
  packTerraPatchGiPbrDirectLights,
  type TerraPatchGiPbrBridgeFrame,
} from '../src/terra/gi/patch/patch-gi-pbr-bridge.ts';
import {
  createTerraStaticRendererPatchGiLightsBinding,
  TerraStaticRendererPatchGiLightsError,
  TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES,
} from '../src/terra/renderer/static/static-renderer-patch-gi-lights.ts';
import type { ViewerPatchGiDirectLight } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

type MockBuffer = GPUBuffer & { readonly descriptor: GPUBufferDescriptor; readonly bytes: Uint8Array; destroyCount: number };
type MockGroup = GPUBindGroup & { readonly descriptor: GPUBindGroupDescriptor };

function mockDevice(options: { readonly bindGroupFailure?: boolean; readonly limits?: Partial<GPUSupportedLimits> } = {}) {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2 },
  });
  const events: string[] = [];
  const buffers: MockBuffer[] = [];
  const bindGroups: MockGroup[] = [];
  const scopeStack: string[] = [];
  const writes: Array<{ buffer: MockBuffer; offset: number; bytes: Uint8Array }> = [];
  let loseResolve!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { loseResolve = resolve; });
  const limits = {
    maxBindGroups: 4,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageBufferBindingSize: 1 << 20,
    maxBufferSize: 1 << 20,
    ...options.limits,
  };
  const device = {
    limits,
    lost,
    queue: {
      writeBuffer(buffer: MockBuffer, offset: number, data: ArrayBuffer | ArrayBufferView) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data).slice()
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
        writes.push({ buffer, offset, bytes });
        buffer.bytes.set(bytes, offset);
      },
    },
    pushErrorScope(filter: GPUErrorFilter) {
      scopeStack.push(filter);
      events.push('push:' + filter);
    },
    popErrorScope() {
      const filter = scopeStack.pop();
      events.push('pop:' + filter);
      return Promise.resolve(null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = {
        descriptor,
        bytes: new Uint8Array(descriptor.size),
        destroyCount: 0,
        destroy() { this.destroyCount += 1; },
      };
      buffers.push(buffer as MockBuffer);
      return buffer;
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      if (options.bindGroupFailure) throw new Error('mock bind-group failure');
      const group = { descriptor };
      bindGroups.push(group as MockGroup);
      return group;
    },
  } as unknown as GPUDevice;
  return {
    device, events, buffers, bindGroups, scopeStack, writes,
    lose() { loseResolve({ message: 'mock device lost' } as GPUDeviceLostInfo); },
  };
}

function point(x: number): ViewerPatchGiDirectLight {
  return Object.freeze({
    kind: 'point' as const,
    light: Object.freeze({
      position: Object.freeze([x, 1, 2]) as readonly [number, number, number],
      intensity: Object.freeze([4, 3, 2]) as readonly [number, number, number],
    }),
  });
}
function directional(): ViewerPatchGiDirectLight {
  return Object.freeze({
    kind: 'directional' as const,
    light: Object.freeze({
      directionToLight: Object.freeze([0, 1, 0]) as readonly [number, number, number],
      irradiance: Object.freeze([1, 2, 3]) as readonly [number, number, number],
    }),
  });
}

function bridgeFrame(
  lights: readonly ViewerPatchGiDirectLight[],
  patchCount = 2,
  surfaceBuffer: GPUBuffer = { size: patchCount * 16 } as GPUBuffer,
): TerraPatchGiPbrBridgeFrame {
  const snapshot = Object.freeze([...lights]);
  const packet = packTerraPatchGiPbrDirectLights(snapshot);
  return {
    rasterScene: { patchCount } as TerraPatchGiPbrBridgeFrame['rasterScene'],
    giFrame: {
      patchCount,
      surfaceSampleCount: patchCount,
      directLights: snapshot,
      surfaceRadianceBuffer: surfaceBuffer,
    } as unknown as TerraPatchGiPbrBridgeFrame['giFrame'],
    directLights: packet,
  };
}

const layout = {} as GPUBindGroupLayout;

test('allocates one bounded 400-byte storage buffer and updates it from the exact GI light snapshot', async () => {
  const mock = mockDevice();
  const surfaceBuffer = { size: 32 } as GPUBuffer;
  const initial = bridgeFrame([point(0), directional()], 2, surfaceBuffer);
  const binding = await createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, initial);
  assert.equal(TERRA_STATIC_RENDERER_PATCH_GI_LIGHTS_MAX_BYTES, 400);
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]!.descriptor.size, 400);
  assert.deepEqual(mock.events, ['push:validation', 'push:out-of-memory', 'pop:out-of-memory', 'pop:validation']);
  assert.equal(mock.scopeStack.length, 0);
  const entries = Array.from(mock.bindGroups[0]!.descriptor.entries);
  assert.equal(entries.length, 2);
  assert.equal(entries[0]!.binding, 0);
  assert.equal(entries[1]!.binding, 1);
  assert.equal((entries[1]!.resource as GPUBufferBinding).buffer, mock.buffers[0]);

  const next = bridgeFrame([directional(), point(0.5)], 2, surfaceBuffer);
  binding.update(next);
  assert.equal(mock.writes.length, 2, 'initial upload and one update');
  assert.equal(mock.writes[1]!.buffer, mock.buffers[0]);
  assert.equal(mock.writes[1]!.offset, 0);
  assert.equal(mock.writes[1]!.bytes.byteLength, next.directLights.byteLength);
  assert.deepEqual(
    [...new Float32Array(mock.writes[1]!.bytes.buffer, mock.writes[1]!.bytes.byteOffset, mock.writes[1]!.bytes.byteLength / 4)],
    [...packTerraPatchGiPbrDirectLights(next.giFrame.directLights).data],
  );
  binding.dispose();
  binding.dispose();
  assert.equal(mock.buffers[0]!.destroyCount, 1);
});

test('explicit expanded surface count binds all samples and rejects later mismatch', async () => {
  const mock = mockDevice();
  const surface = { size: 48 } as GPUBuffer;
  const base = bridgeFrame([point(0)], 2, surface);
  const expanded = { ...base, giFrame: { ...base.giFrame, surfaceSampleCount: 3 } } as TerraPatchGiPbrBridgeFrame;
  await assert.rejects(createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, expanded), /sample counts/);
  assert.equal(mock.buffers.length, 0, 'default path still requires one sample per source patch');
  const binding = await createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, expanded, { surfaceSampleCount:3 });
  const entries = Array.from(mock.bindGroups[0]!.descriptor.entries);
  assert.equal((entries[0]!.resource as GPUBufferBinding).size, 48);
  binding.update(expanded);
  const countBefore = mock.writes.length;
  assert.throws(() => binding.update(base), /sample counts/);
  assert.equal(mock.writes.length, countBefore);
  binding.dispose();
  await assert.rejects(createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, expanded, { surfaceSampleCount:129 }), /sample counts/);
  await assert.rejects(createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, expanded, { surfaceSampleCount:1 }), /sample counts/);
});

test('zero lights use a zero-count packet without exceeding the fixed allocation', async () => {
  const mock = mockDevice();
  const frame = bridgeFrame([]);
  const binding = await createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, frame);
  assert.equal(mock.writes[0]!.bytes.byteLength, 16);
  assert.equal(new DataView(mock.writes[0]!.bytes.buffer).getFloat32(0, true), 0);
  assert.equal(mock.buffers[0]!.descriptor.size, 400);
  binding.dispose();
});

test('mismatched canonical packet, patch mapping, and over-cap lights fail before upload', async () => {
  const mock = mockDevice();
  const frame = bridgeFrame([point(0)]);
  const binding = await createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, frame);
  const writesBefore = mock.writes.length;

  const packetMismatch = bridgeFrame([point(1)]);
  await assert.rejects(
    async () => binding.update({ ...packetMismatch, directLights: frame.directLights }),
    /differs from the canonical GI snapshot/,
  );
  const countMismatch = bridgeFrame([point(1)], 3, frame.giFrame.surfaceRadianceBuffer);
  await assert.rejects(async () => binding.update(countMismatch), /surface output buffer or patch count/);
  assert.equal(mock.writes.length, writesBefore);
  binding.dispose();

  const eightLights = bridgeFrame(Array.from({ length: 8 }, (_, index) => point(index)));
  const tooMany = {
    ...eightLights,
    giFrame: {
      ...eightLights.giFrame,
      directLights: Object.freeze(Array.from({ length: 9 }, (_, index) => point(index))),
    },
  } as TerraPatchGiPbrBridgeFrame;
  await assert.rejects(
    createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, tooMany),
    TerraStaticRendererPatchGiLightsError,
  );
  assert.equal(mock.buffers.length, 1, 'rejected input is validated before allocation');
});

test('device limits reject unsupported storage layout before allocation', async () => {
  for (const limits of [
    { maxBindGroups: 3 },
    { maxStorageBuffersPerShaderStage: 1 },
    { maxStorageBufferBindingSize: 399 },
    { maxBufferSize: 399 },
  ]) {
    const mock = mockDevice({ limits });
    await assert.rejects(
      createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, bridgeFrame([point(0)])),
      /limits/,
    );
    assert.equal(mock.buffers.length, 0);
  }
});

test('setup failure rolls back candidate storage and device loss plus dispose destroys it once', async () => {
  const failed = mockDevice({ bindGroupFailure: true });
  await assert.rejects(
    createTerraStaticRendererPatchGiLightsBinding(failed.device, layout, bridgeFrame([point(0)])),
    /could not create/,
  );
  assert.equal(failed.buffers.length, 1);
  assert.equal(failed.buffers[0]!.destroyCount, 1);
  assert.equal(failed.scopeStack.length, 0);

  const mock = mockDevice();
  const binding = await createTerraStaticRendererPatchGiLightsBinding(mock.device, layout, bridgeFrame([point(0)]));
  mock.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(binding.deviceLost, true);
  assert.equal(mock.buffers[0]!.destroyCount, 1);
  assert.throws(() => binding.update(bridgeFrame([point(1)])), /device is lost/);
  binding.dispose();
  assert.equal(mock.buffers[0]!.destroyCount, 1);
});
