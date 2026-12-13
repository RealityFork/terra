import assert from 'node:assert/strict';
import test from 'node:test';
import { makeViewerBuffer } from '../src/terra/viewer/viewer-buffer.ts';

type MockBehavior = {
  mappedRange?: () => ArrayBuffer;
  unmap?: () => void;
  destroy?: () => void;
};

function makeDevice(behavior: MockBehavior = {}) {
  const calls = { destroy: 0, unmap: 0, descriptor: undefined as GPUBufferDescriptor | undefined };
  const buffer = {
    getMappedRange: () => behavior.mappedRange?.() ?? new ArrayBuffer(64),
    unmap: () => {
      calls.unmap += 1;
      behavior.unmap?.();
    },
    destroy: () => {
      calls.destroy += 1;
      behavior.destroy?.();
    },
  };
  const device = {
    createBuffer: (descriptor: GPUBufferDescriptor) => {
      calls.descriptor = descriptor;
      return buffer;
    },
  };
  return { device: device as unknown as GPUDevice, buffer: buffer as unknown as GPUBuffer, calls };
}

test('viewer buffer upload copies the requested typed-array view and returns a live buffer', () => {
  const { device, buffer, calls } = makeDevice();
  const backing = new Float32Array([99, 1.25, -3, 99]);
  const data = backing.subarray(1, 3);
  const result = makeViewerBuffer(device, data, 0x20, 'fixture');
  assert.equal(result, buffer);
  assert.equal(calls.descriptor?.size, data.byteLength);
  assert.equal(calls.descriptor?.mappedAtCreation, true);
  assert.equal(calls.unmap, 1);
  assert.equal(calls.destroy, 0);
});

test('mapped-range failure destroys the created buffer and preserves the cause', () => {
  const cause = new Error('getMappedRange failed');
  const { device, calls } = makeDevice({ mappedRange: () => { throw cause; } });
  assert.throws(() => makeViewerBuffer(device, new Float32Array([1]), 0x20, 'fixture'),
    (error) => error === cause);
  assert.equal(calls.destroy, 1);
  assert.equal(calls.unmap, 0);
});

test('upload failure destroys the buffer and preserves the RangeError', () => {
  const { device, calls } = makeDevice({ mappedRange: () => new ArrayBuffer(0) });
  assert.throws(() => makeViewerBuffer(device, new Float32Array([1]), 0x20, 'fixture'),
    RangeError);
  assert.equal(calls.destroy, 1);
  assert.equal(calls.unmap, 0);
});

test('unmap failure destroys the buffer and preserves the cause even if destroy also throws', () => {
  const cause = new Error('unmap failed');
  const { device, calls } = makeDevice({
    unmap: () => { throw cause; },
    destroy: () => { throw new Error('destroy failed'); },
  });
  assert.throws(() => makeViewerBuffer(device, new Float32Array([1]), 0x20, 'fixture'),
    (error) => error === cause);
  assert.equal(calls.destroy, 1);
  assert.equal(calls.unmap, 1);
});

test('empty viewer buffers fail before allocation', () => {
  const { device, calls } = makeDevice();
  assert.throws(() => makeViewerBuffer(device, new Uint32Array(), 0x10, 'empty'), /empty has no data/);
  assert.equal(calls.descriptor, undefined);
});
