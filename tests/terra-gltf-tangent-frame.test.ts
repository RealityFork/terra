import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuTangentFrameOrthogonalizer,
  GltfTangentFrameError,
  GltfTangentFrameStatus,
  orthogonalizeGltfTangentFrameCpu,
} from '../src/terra/gltf/gltf-tangent-frame.ts';

function packed(values: number[]): Float32Array {
  return new Float32Array(values);
}

test('Gram-Schmidt produces a unit tangent orthogonal to the normalized normal and preserves handedness', () => {
  const normals = packed([
    0, 0, 4, 1,
    1, 2, 3, 0,
  ]);
  const tangents = packed([
    3, 0, 2, -1,
    4, -2, 0, 1,
  ]);
  const result = orthogonalizeGltfTangentFrameCpu(normals, tangents);
  assert.equal(result.status, 0);
  for (let vertex = 0; vertex < 2; vertex += 1) {
    const i = vertex * 4;
    const n = [normals[i]!, normals[i + 1]!, normals[i + 2]!];
    const t = [result.tangents[i]!, result.tangents[i + 1]!, result.tangents[i + 2]!];
    const nLength = Math.hypot(...n);
    const tLength = Math.hypot(...t);
    const dot = (n[0]! * t[0]! + n[1]! * t[1]! + n[2]! * t[2]!) / nLength;
    assert.ok(Math.abs(tLength - 1) < 1e-6);
    assert.ok(Math.abs(dot) < 1e-6);
  }
  assert.equal(result.tangents[3], -1);
  assert.equal(result.tangents[7], 1);
});

test('safe scaling handles very large vectors and a small but non-degenerate tangent', () => {
  const normals = packed([
    0, 0, 3e38, 1,
    0, 0, 1, 1,
  ]);
  const tangents = packed([
    2e-20, 0, 2e-20, -1,
    3e38, 0, 3e38, 1,
  ]);
  const result = orthogonalizeGltfTangentFrameCpu(normals, tangents);
  assert.equal(result.status, 0);
  assert.deepEqual(Array.from(result.tangents.slice(0, 4)), [1, 0, 0, -1]);
  assert.deepEqual(Array.from(result.tangents.slice(4, 8)), [1, 0, 0, 1]);
});

test('degenerate and invalid frames set status bits and emit safe xyz while retaining valid handedness', () => {
  const normals = packed([
    0, 0, 1, 0,
    0, 0, 0, 0,
    Number.NaN, 0, 1, 0,
    0, 0, 1, 0,
  ]);
  const tangents = packed([
    0, 0, 3, -1,
    1, 0, 0, 1,
    1, 0, 0, -1,
    1, 0, 0, 0,
  ]);
  const result = orthogonalizeGltfTangentFrameCpu(normals, tangents);
  assert.equal(
    result.status,
    GltfTangentFrameStatus.DegenerateProjectedTangent |
      GltfTangentFrameStatus.DegenerateNormal |
      GltfTangentFrameStatus.InvalidOrNonFinite,
  );
  assert.deepEqual(Array.from(result.tangents), [
    0, 0, 0, -1,
    0, 0, 0, 1,
    0, 0, 0, -1,
    0, 0, 0, 1,
  ]);
});

test('input arrays are snapshotted and SharedArrayBuffer-backed data is rejected', () => {
  const backing = new Float32Array([0, 0, 1, 1]);
  const tangent = new Float32Array([1, 0, 2, -1]);
  const result = orthogonalizeGltfTangentFrameCpu(backing, tangent);
  backing[2] = 0;
  tangent[0] = 0;
  assert.deepEqual(Array.from(result.tangents), [1, 0, 0, -1]);

  if (typeof SharedArrayBuffer !== 'undefined') {
    const shared = new Float32Array(new SharedArrayBuffer(16));
    shared.set([0, 0, 1, 1]);
    assert.throws(
      () => orthogonalizeGltfTangentFrameCpu(shared, new Float32Array([1, 0, 0, 1])),
      /SharedArrayBuffer/,
    );
  }
  assert.throws(
    () => orthogonalizeGltfTangentFrameCpu(new Float32Array([0, 0, 1]), new Float32Array([1, 0, 0])),
    /packed VEC4/,
  );
});

function mockDevice(overrides: Record<string, unknown> = {}) {
  const events: string[] = [];
  const buffers: Array<{ label: string; size: number; destroyed: boolean; destroy(): void }> = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 4,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { label: string; size: number }) {
      const buffer = {
        label: descriptor.label,
        size: descriptor.size,
        destroyed: false,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { buffer.destroyed = true; events.push('destroy:' + descriptor.label); },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule(descriptor: { code: string }) {
      return {
        code: descriptor.code,
        async getCompilationInfo() { return { messages: [] }; },
      };
    },
    async createComputePipelineAsync() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    ...overrides,
  } as unknown as GPUDevice;
  return { device, events, buffers };
}

test('GPU helper preflights limits before allocation and does not claim caller buffer ownership', async () => {
  const mock = mockDevice();
  const normal = { label: 'input normals' } as GPUBuffer;
  const tangent = { label: 'input tangents' } as GPUBuffer;
  await assert.rejects(
    createGltfGpuTangentFrameOrthogonalizer(mock.device, normal, tangent, 8, { maxGpuBufferBytes: 100 }),
    /exceed device limits/,
  );
  assert.equal(mock.buffers.length, 0);

  const helper = await createGltfGpuTangentFrameOrthogonalizer(mock.device, normal, tangent, 3);
  const encoderEvents: string[] = [];
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups(n: number) { encoderEvents.push('dispatch:' + n); },
    end() { encoderEvents.push('end'); },
  };
  const encoder = {
    beginComputePass({ label }: { label: string }) { encoderEvents.push(label); return pass; },
    copyBufferToBuffer() { encoderEvents.push('copy'); },
  } as unknown as GPUCommandEncoder;
  helper.encode(encoder);
  helper.copyStatus(encoder, {} as GPUBuffer, 8);
  assert.deepEqual(encoderEvents, [
    'clear tangent frame status', 'dispatch:1', 'end',
    'Gram–Schmidt tangent frame', 'dispatch:1', 'end',
    'copy',
  ]);
  helper.dispose();
  helper.dispose();
  assert.equal(mock.buffers.filter((buffer) => buffer.destroyed).length, 3);
  assert.ok(mock.events.indexOf('push:out-of-memory') < mock.events.indexOf('push:validation'));
  assert.equal(mock.events.filter((event) => event === 'pop').length, 4);
  assert.throws(() => helper.encode(encoder), /disposed/);
});

test('GPU setup rolls back owned buffers on bind-group failure', async () => {
  const mock = mockDevice({
    createBindGroup() { throw new Error('mock bind failure'); },
  });
  await assert.rejects(
    createGltfGpuTangentFrameOrthogonalizer(
      mock.device,
      { label: 'input normals' } as GPUBuffer,
      { label: 'input tangents' } as GPUBuffer,
      2,
    ),
    (error: unknown) => error instanceof GltfTangentFrameError && /mock bind failure/.test(error.message),
  );
  assert.equal(mock.buffers.length, 3);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});
