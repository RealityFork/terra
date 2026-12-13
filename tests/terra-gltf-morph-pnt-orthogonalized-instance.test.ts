import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuMorphPntOrthogonalizedInstance,
  type GltfGpuMorphPntOrthogonalizedInstance,
} from '../src/terra/gltf/animation/gltf-morph-pnt-orthogonalized-instance.ts';

function sources() {
  const positionNormal = {
    positions: new Float32Array([-0.8, -0.8, 0, 0.8, -0.8, 0, 0, 0.8, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    targets: [{
      positionDeltas: new Float32Array(9),
      normalDeltas: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]),
    }],
  };
  const tangent = {
    tangents: new Float32Array([1, 1, 0, -1, 1, 1, 0, -1, 1, 1, 0, -1]),
    targets: [new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1])],
  };
  return { positionNormal, tangent };
}

function mockDevice() {
  const events: string[] = [];
  const shaderCodes: string[] = [];
  const buffers: Array<{ label: string; size: number; destroyed: boolean; destroy(): void }> = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    features: { has: () => false },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer(buffer: { label: string }, _offset: number, _data: ArrayBuffer | ArrayBufferView) {
        events.push('write:' + buffer.label);
      },
      submit() { events.push('submit'); },
    },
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
      shaderCodes.push(descriptor.code);
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    async createComputePipelineAsync() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup(_descriptor: { entries?: readonly { resource: { buffer?: { label?: string } } }[] }) {
      events.push('createBindGroup');
      return {};
    },
    createCommandEncoder() {
      events.push('encoder');
      return {
        copyBufferToBuffer(source: { label?: string }, _sourceOffset: number, destination: { label?: string }) {
          events.push('copy:' + (source.label ?? '?') + '->' + (destination.label ?? '?'));
        },
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push('pass:' + (descriptor?.label ?? 'unnamed'));
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { events.push('dispatch'); },
            end() { events.push('passEnd'); },
          };
        },
        beginRenderPass() {
          events.push('renderPass');
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setStencilReference() {},
            setBlendConstant() {},
            drawIndexedIndirect() { events.push('drawIndexedIndirect'); },
            end() { events.push('renderEnd'); },
          };
        },
        finish() { events.push('finish'); return {}; },
      };
    },
  } as unknown as GPUDevice;
  return { device, events, shaderCodes, buffers };
}

const renderPass: GPURenderPassDescriptor = {
  colorAttachments: [{
    view: {} as GPUTextureView,
    loadOp: 'clear',
    storeOp: 'store',
    clearValue: { r: 0, g: 0, b: 0, a: 1 },
  }],
};

async function makeInstance(
  mock: ReturnType<typeof mockDevice>,
  maxInstanceGpuBytes?: number,
): Promise<GltfGpuMorphPntOrthogonalizedInstance> {
  const input = sources();
  return createGltfGpuMorphPntOrthogonalizedInstance(mock.device, input.positionNormal, input.tangent, {
    drawArgs: { indexCount: 3 },
    ...(maxInstanceGpuBytes === undefined ? {} : { maxInstanceGpuBytes }),
  });
}

test('preflights the aggregate P/N/T/frame/gate cap before GPU allocation', async () => {
  const mock = mockDevice();
  await assert.rejects(makeInstance(mock, 200), /aggregate P\/N\/T\/frame\/gate GPU buffers/);
  assert.equal(mock.buffers.length, 0);
});

test('one weight snapshot orders morph, orthogonalization, status gate and indirect draw in one submission', async () => {
  const mock = mockDevice();
  const instance = await makeInstance(mock);
  assert.equal(instance.vertexCount, 3);
  assert.equal(instance.targetCount, 1);
  assert.match(mock.shaderCodes.at(-1)!, /tangentFrameStatus\[0\] != 0u/);
  assert.match(mock.shaderCodes.at(-1)!, /@group\(0\) @binding\(4\) var<uniform> params/);

  instance.submitFrame([0.75], renderPass, (_pass, buffers) => {
    assert.equal(buffers.tangents, instance.drawBuffers.tangents);
    mock.events.push('configureDraw');
  });
  const required = [
    'encoder',
    'pass:clear morph validation status',
    'pass:morph POSITION and NORMAL targets',
    'pass:clear TANGENT morph status',
    'pass:morph TANGENT xyz and preserve w',
    'pass:clear tangent frame status',
    'pass:Gram–Schmidt tangent frame',
    'pass:suppress draw on any P/N/T morph status',
    'renderPass',
    'configureDraw',
    'drawIndexedIndirect',
    'renderEnd',
    'submit',
  ];
  const successfulEncoderStart = mock.events.lastIndexOf('encoder');
  assert.ok(successfulEncoderStart >= 0, 'successful retry must record an encoder');
  const successfulFrameEvents = mock.events.slice(successfulEncoderStart);
  const indices = required.map((label) => successfulFrameEvents.indexOf(label));
  assert.ok(indices.every((index) => index >= 0), 'expected successful frame sequence events to be present');
  assert.deepEqual(indices, [...indices].sort((a, b) => a - b));
  const pnWeightWrite = mock.events.lastIndexOf('write:morph target weights');
  const tangentWeightWrite = mock.events.lastIndexOf('write:morph tangent weights');
  const submitIndex = mock.events.lastIndexOf('submit');
  assert.ok(pnWeightWrite >= 0 && tangentWeightWrite >= 0 &&
    pnWeightWrite < successfulEncoderStart && tangentWeightWrite < successfulEncoderStart);
  assert.ok(successfulEncoderStart < submitIndex);
  assert.equal(mock.events.filter((event) => event === 'drawIndexedIndirect').length, 1);

  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('rejects reentrant submission, recovers after callback failure and defers dispose through submit', async () => {
  const mock = mockDevice();
  const instance = await makeInstance(mock);
  assert.throws(() => instance.submitFrame([0], renderPass, () => { throw new Error('callback failed'); }), /callback failed/);
  assert.equal(mock.events.filter((event) => event === 'submit').length, 0);

  instance.submitFrame([0.25], renderPass, () => {
    assert.throws(() => instance.submitFrame([0], renderPass, () => {}), /not reentrant/);
    instance.dispose();
  });
  const lastSubmit = mock.events.lastIndexOf('submit');
  const firstDestroy = mock.events.findIndex((event) => event.startsWith('destroy:'));
  assert.ok(lastSubmit >= 0 && firstDestroy > lastSubmit);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('validates weight shape and Float32 range before command encoding', async () => {
  const mock = mockDevice();
  const instance = await makeInstance(mock);
  assert.throws(() => instance.submitFrame([Number.NaN], renderPass, () => {}), /finite Float32/);
  assert.throws(() => instance.submitFrame([], renderPass, () => {}), /length must equal target count/);
  assert.equal(mock.events.filter((event) => event === 'encoder').length, 0);
  instance.dispose();
});
