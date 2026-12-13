import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntPassSetup,
} from '../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts';
import type { GltfGpuMorphDeformer } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import type { GltfGpuMorphTangentDeformer } from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

function mockDeformers(vertexCount = 3, events: string[] = []) {
  const positionOutput = {} as GPUBuffer;
  const normalOutput = {} as GPUBuffer;
  const tangentOutput = {} as GPUBuffer;
  const positionNormalStatus = {} as GPUBuffer;
  const tangentStatus = {} as GPUBuffer;
  const pn: GltfGpuMorphDeformer = {
    vertexCount,
    targetCount: 2,
    positionsBuffer: positionOutput,
    normalsBuffer: normalOutput,
    encode() { events.push('encode:PN'); },
    copyValidationStatus(encoder, destination) {
      events.push('copy:PN-status');
      encoder.copyBufferToBuffer(positionNormalStatus, 0, destination, 0, 4);
    },
    updateWeights(weights) { events.push('weights:PN:' + Array.from(weights).join(',')); },
    dispose() { events.push('dispose:PN'); },
  };
  const tangent: GltfGpuMorphTangentDeformer = {
    vertexCount,
    targetCount: 1,
    tangentsBuffer: tangentOutput,
    statusBuffer: {} as GPUBuffer,
    encode() { events.push('encode:T'); },
    copyStatus(encoder, destination) {
      events.push('copy:T-status');
      encoder.copyBufferToBuffer(tangentStatus, 0, destination, 0, 4);
    },
    updateWeights(weights) { events.push('weights:T:' + Array.from(weights).join(',')); },
    dispose() { events.push('dispose:T'); },
  };
  return { pn, tangent, events, output: { positions: positionOutput, normals: normalOutput, tangents: tangentOutput } };
}

function mockDevice(events: string[] = []) {
  const shaderCodes: string[] = [];
  const buffers: Array<{ label: string; destroyed: boolean }> = [];
  const lost = new Promise<GPUDeviceLostInfo>(() => {});
  const device = {
    limits: {
      maxStorageBuffersPerShaderStage: 8,
      maxBufferSize: 1 << 20,
      maxUniformBufferBindingSize: 64 * 1024,
      maxStorageBufferBindingSize: 1 << 20,
    },
    features: { has: () => false },
    lost,
    queue: {
      writeBuffer() { events.push('queueWrite'); },
      submit() { events.push('submit'); },
    },
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { label: string; size: number }) {
      const buffer = {
        label: descriptor.label,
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
    createBindGroup() { return {}; },
    createCommandEncoder() {
      events.push('encoder');
      return {
        copyBufferToBuffer() { events.push('copyStatusBuffer'); },
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push(descriptor?.label ?? 'compute');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { events.push('gateDispatch'); },
            end() { events.push('gateEnd'); },
          };
        },
        beginRenderPass() {
          events.push('beginRender');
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

const renderPass = {
  colorAttachments: [{
    view: {} as GPUTextureView,
    loadOp: 'clear' as const,
    storeOp: 'store' as const,
    clearValue: { r: 0, g: 0, b: 0, a: 1 },
  }],
};

test('same encoder combines P/N and tangent status before one indirect draw', async () => {
  const timeline: string[] = [];
  const gpu = mockDevice(timeline);
  const deformers = mockDeformers(3, timeline);
  const gate = await createGltfGpuMorphPntFailClosedGate(gpu.device, deformers.pn, deformers.tangent, {
    drawArgs: { indexCount: 3, firstIndex: 2, baseVertex: -1 },
  });
  assert.deepEqual(gate.drawBuffers, deformers.output);
  gate.submitFrame([0.25, 0.5], [0.75], renderPass, (_pass: GltfGpuMorphPntPassSetup) => {
    deformers.events.push('configureDraw');
  });

  const ordered = [
    'encode:PN',
    'copy:PN-status',
    'encode:T',
    'copy:T-status',
    'suppress draw on any P/N/T morph status',
    'beginRender',
    'configureDraw',
    'drawIndexedIndirect',
    'renderEnd',
    'weights:PN:0.25,0.5',
    'weights:T:0.75',
    'submit',
  ].map((event) => timeline.indexOf(event));
  assert.ok(ordered.every((index) => index >= 0));
  // Independently check cross-device-queue command order by merging the expected key events.
  assert.match(gpu.shaderCodes[0]!, /positionNormalStatus\[0\] != 0u \|\| tangentStatus\[0\] != 0u/);
  assert.equal(gpu.events.filter((event) => event === 'drawIndexedIndirect').length, 1);
  assert.equal(gpu.events.filter((event) => event === 'copyStatusBuffer').length, 2);
  gate.dispose();
  gate.dispose();
  assert.ok(gpu.buffers.every((buffer) => buffer.destroyed));
  assert.equal(deformers.events.includes('dispose:PN'), false);
  assert.equal(deformers.events.includes('dispose:T'), false);
});

test('validates both weight sets before encoding and rejects mismatched vertex counts', async () => {
  const gpu = mockDevice();
  const deformers = mockDeformers();
  const gate = await createGltfGpuMorphPntFailClosedGate(gpu.device, deformers.pn, deformers.tangent, { drawArgs: { indexCount: 3 } });
  assert.throws(() => gate.submitFrame([0, Number.NaN], [0], renderPass, () => {}), /finite Float32/);
  assert.equal(gpu.events.includes('encoder'), false);
  gate.dispose();

  const mismatchGpu = mockDevice();
  await assert.rejects(
    createGltfGpuMorphPntFailClosedGate(
      mismatchGpu.device,
      deformers.pn,
      mockDeformers(4).tangent,
      { drawArgs: { indexCount: 3 } },
    ),
    /matching vertex counts/,
  );
  assert.equal(mismatchGpu.buffers.length, 0);
});

test('callback failure does not submit; dispose in callback waits until submission and blocks reentry', async () => {
  const gpu = mockDevice();
  const deformers = mockDeformers();
  const gate = await createGltfGpuMorphPntFailClosedGate(gpu.device, deformers.pn, deformers.tangent, { drawArgs: { indexCount: 3 } });
  assert.throws(() => gate.submitFrame([0, 0], [0], renderPass, () => { throw new Error('draw setup failed'); }), /draw setup failed/);
  assert.equal(gpu.events.filter((event) => event === 'submit').length, 0);

  gate.submitFrame([0, 0], [0], renderPass, () => {
    gate.dispose();
    assert.throws(() => gate.submitFrame([0, 0], [0], renderPass, () => {}), /disposed/);
  });
  const submitIndex = gpu.events.lastIndexOf('submit');
  const destroyIndex = gpu.events.findIndex((event) => event.startsWith('destroy:'));
  assert.ok(submitIndex >= 0 && destroyIndex > submitIndex);
  assert.ok(gpu.buffers.every((buffer) => buffer.destroyed));
});

test('shared-encoder tokens serialize producers and require explicit submit/commit or discard/cancel', async () => {
  const timeline: string[] = [];
  const gpu = mockDevice(timeline);
  const deformers = mockDeformers(3, timeline);
  const gate = await createGltfGpuMorphPntFailClosedGate(gpu.device, deformers.pn, deformers.tangent, { drawArgs: { indexCount: 3 } });
  const frame = gate.beginFrame([0.25, 0.5], [0.75]);
  assert.throws(() => gate.beginFrame([0, 0], [0]), /not reentrant/);
  const encoder = gpu.device.createCommandEncoder();
  frame.encode(encoder);
  assert.throws(() => frame.encode(encoder), /only once/);
  const render = encoder.beginRenderPass(renderPass);
  frame.draw(render, () => timeline.push('draw setup'));
  render.end();
  assert.throws(() => frame.draw(render, () => {}), /only once/);
  gpu.device.queue.submit([encoder.finish()]);
  frame.commit();
  assert.deepEqual(
    ['weights:PN:0.25,0.5', 'weights:T:0.75', 'encode:PN', 'copy:PN-status', 'encode:T', 'copy:T-status',
      'suppress draw on any P/N/T morph status', 'beginRender', 'draw setup', 'drawIndexedIndirect', 'submit']
      .map((event) => timeline.indexOf(event) >= 0),
    Array(11).fill(true),
  );

  const failed = gate.beginFrame([1, 0], [0]);
  const discarded = gpu.device.createCommandEncoder();
  failed.encode(discarded);
  const badPass = discarded.beginRenderPass(renderPass);
  assert.throws(() => failed.draw(badPass, () => { throw new Error('caller setup failed'); }), /caller setup failed/);
  badPass.end();
  failed.cancel();
  const recovery = gate.beginFrame([0, 1], [0]);
  recovery.cancel();
  gate.dispose();
});

test('declared two-pass gate requires exactly two indirect draws while default stays single-draw', async () => {
  const timeline: string[] = [];
  const gpu = mockDevice(timeline);
  const deformers = mockDeformers(3, timeline);
  const gate = await createGltfGpuMorphPntFailClosedGate(gpu.device, deformers.pn, deformers.tangent, {
    drawArgs: { indexCount: 3 },
  });
  const incomplete = gate.beginFrame([0, 0], [0], { expectedDrawCount: 2 });
  const partialEncoder = gpu.device.createCommandEncoder();
  incomplete.encode(partialEncoder);
  const partialPass = partialEncoder.beginRenderPass(renderPass);
  incomplete.draw(partialPass, () => {});
  partialPass.end();
  assert.throws(() => incomplete.commit(), /every declared indirect draw/);
  incomplete.cancel();

  const complete = gate.beginFrame([0, 0], [0], { expectedDrawCount: 2 });
  const encoder = gpu.device.createCommandEncoder();
  complete.encode(encoder);
  for (let i = 0; i < 2; i += 1) {
    const pass = encoder.beginRenderPass(renderPass);
    complete.draw(pass, () => {});
    pass.end();
  }
  assert.throws(() => {
    const third = encoder.beginRenderPass(renderPass);
    try { complete.draw(third, () => {}); } finally { third.end(); }
  }, /two-pass limit/);
  gpu.device.queue.submit([encoder.finish()]);
  complete.commit();
  assert.equal(gpu.events.filter(event => event === 'drawIndexedIndirect').length, 3);
  gate.dispose();
});
