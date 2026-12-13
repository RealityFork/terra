import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningPntInstance,
  GltfGpuSkinningPntError,
  GltfGpuSkinningPntStatus,
  skinPntAttributesCpu,
  type GltfGpuSkinningPntSource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';

function source(jointCount = 1, jointIndices = [0, 0, 0, 0], weights = [1, 0, 0, 0]): GltfGpuSkinningPntSource {
  return {
    positions: new Float32Array([0.2, -0.1, 0]),
    normals: new Float32Array([1, 0, 0]),
    tangents: new Float32Array([1, 1, 0, -1]),
    jointIndices0: new Uint32Array(jointIndices),
    weights0: new Float32Array(weights),
    jointCount,
  };
}
function matrix3(a = 1, b = 1, c = 1, tx = 0, ty = 0, tz = 0): Float32Array {
  return new Float32Array([
    a, 0, 0, 0,
    0, b, 0, 0,
    0, 0, c, 0,
    tx, ty, tz, 1,
  ]);
}

test('CPU skins tangent by A, normal by inverse transpose, re-orthogonalizes and keeps handedness for positive parity', () => {
  const result = skinPntAttributesCpu(source(), matrix3(2, 3, 1, 0.5, -0.25, 0.1));
  const expectedPositions = [0.9, -0.55, 0.1];
  result.positions.forEach((value, index) => assert.ok(Math.abs(value - expectedPositions[index]!) < 1e-6));
  assert.deepEqual(Array.from(result.normals), [1, 0, 0]);
  assert.ok(Math.abs(result.tangents[0]!) < 1e-6);
  assert.ok(Math.abs(result.tangents[1]! - 1) < 1e-6);
  assert.ok(Math.abs(result.tangents[2]!) < 1e-6);
  assert.equal(result.tangents[3], -1);
  const dot = result.normals[0]! * result.tangents[0]! +
    result.normals[1]! * result.tangents[1]! +
    result.normals[2]! * result.tangents[2]!;
  assert.ok(Math.abs(dot) < 1e-6);
});

test('CPU preserves a uniform negative-parity frame and rejects mixed or singular transforms', () => {
  assert.throws(() => skinPntAttributesCpu(source(), matrix3(-1, 1, 1)), /allowUniformNegativeParity: true/);
  const reflected = skinPntAttributesCpu(source(), matrix3(-1, 1, 1), { allowUniformNegativeParity: true });
  assert.ok(Math.abs(reflected.positions[0]! + 0.2) < 1e-6);
  assert.ok(Math.abs(reflected.positions[1]! + 0.1) < 1e-6);
  assert.equal(reflected.normals[0], -1);
  assert.ok(Math.abs(reflected.normals[1]!) < 1e-6 && Math.abs(reflected.normals[2]!) < 1e-6);
  assert.ok(Math.abs(reflected.tangents[0]!) < 1e-6);
  assert.ok(Math.abs(reflected.tangents[1]! - 1) < 1e-6);
  assert.equal(reflected.tangents[3], 1);

  assert.throws(
    () => skinPntAttributesCpu(
      source(2, [0, 1, 0, 0], [0.5, 0.5, 0, 0]),
      new Float32Array([...matrix3(), ...matrix3(-1, 1, 1)]),
    ),
    /mixed joint transform parity/,
  );
  const acrossVertices: GltfGpuSkinningPntSource = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 2,
  };
  assert.throws(
    () => skinPntAttributesCpu(acrossVertices, new Float32Array([...matrix3(), ...matrix3(-1, 1, 1)])),
    /mixed primitive transform parity/,
  );
  const translatedReflection: GltfGpuSkinningPntSource = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 2,
  };
  const p1AfterJoint1 = [1, 0];
  const p2AfterJoint0 = [0, 1];
  const signedArea2 = p1AfterJoint1[0]! * p2AfterJoint0[1]! - p1AfterJoint1[1]! * p2AfterJoint0[0]!;
  assert.equal(signedArea2, 1, 'different translations can flip a triangle back to CCW even when both local determinants are negative');
  assert.throws(
    () => skinPntAttributesCpu(translatedReflection, new Float32Array([
      ...matrix3(-1, 1, 1), ...matrix3(-1, 1, 1, 2, 0, 0),
    ])),
    /negative parity requires identical per-vertex JOINTS_0\/WEIGHTS_0/,
  );
  assert.throws(
    () => skinPntAttributesCpu(source(), matrix3(0, 1, 1)),
    /degenerate or outside numeric envelope/,
  );
});

test('CPU validates tangent handedness, influence indices and weights', () => {
  const invalidTangent = source();
  invalidTangent.tangents[3] = 0;
  assert.throws(() => skinPntAttributesCpu(invalidTangent, matrix3()), /W exactly -1 or \+1/);
  const invalidJoint = source(1, [1, 0, 0, 0], [1, 0, 0, 0]);
  assert.throws(() => skinPntAttributesCpu(invalidJoint, matrix3()), /joint index at vertex 0 is out of range/);
  const invalidWeights = source(1, [0, 0, 0, 0], [0, 0, 0, 0]);
  assert.throws(() => skinPntAttributesCpu(invalidWeights, matrix3()), /must sum to one/);
});

function mockDevice() {
  const events: string[] = [];
  const shaders: string[] = [];
  const buffers: Array<{ label: string; size: number; usage: number; destroyed: boolean; destroy(): void }> = [];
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
    createBuffer(descriptor: { label: string; size: number; usage: number }) {
      const buffer = {
        label: descriptor.label,
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: false,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { buffer.destroyed = true; events.push('destroy:' + descriptor.label); },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule(descriptor: { code: string }) {
      shaders.push(descriptor.code);
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline(_descriptor: { label: string }) { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup(descriptor: { entries?: Array<{ binding: number; resource: { buffer: { label?: string } } }> }) {
      events.push('bind:' + descriptor.entries?.map((entry) => entry.resource.buffer.label ?? entry.binding).join(','));
      return {};
    },
    createCommandEncoder() {
      events.push('encoder');
      return {
        copyBufferToBuffer(source: { label?: string }, _so: number, destination: { label?: string }) {
          events.push('copy:' + source.label + '->' + destination.label);
        },
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push('pass:' + descriptor?.label);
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
  return { device, events, shaders, buffers };
}
const renderPass: GPURenderPassDescriptor = {
  colorAttachments: [{
    view: {} as GPUTextureView,
    loadOp: 'clear',
    storeOp: 'store',
    clearValue: { r: 0, g: 0, b: 0, a: 1 },
  }],
};

test('GPU setup enforces aggregate budget before allocation and compiles status-merging gate', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createGltfGpuSkinningPntInstance(mock.device, source(), {
      drawArgs: { indexCount: 3 },
      maxGpuBufferBytes: 10,
    }),
    /aggregate skin P\/N\/T buffers/,
  );
  assert.equal(mock.buffers.length, 0);

  const instance = await createGltfGpuSkinningPntInstance(mock.device, source(), {
    drawArgs: { indexCount: 3 },
  });
  assert.match(mock.shaders.at(-1)!, /skinStatus\[0\] != 0u \|\| tangentStatus\[0\] != 0u/);
  assert.equal(instance.vertexCount, 1);
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('dispose releases the owned PNT source snapshots and reports retained bytes as zero', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuSkinningPntInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  assert.equal(instance.retainedCpuSnapshotBytes, instance.cpuSnapshotBytes);
  assert.ok(instance.retainedCpuSnapshotBytes > 0);
  instance.dispose();
  assert.equal(instance.retainedCpuSnapshotBytes, 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('multiple PNT instances encode and draw in one caller-owned encoder and shared render pass', async () => {
  const mock = mockDevice();
  const first = await createGltfGpuSkinningPntInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  const secondSource = source();
  secondSource.positions[0] += 0.4;
  const second = await createGltfGpuSkinningPntInstance(mock.device, secondSource, { drawArgs: { indexCount: 6, firstIndex: 3 } });
  const firstFrame = first.beginFrame(matrix3(2, 3, 1, 0.1, 0, 0));
  const secondFrame = second.beginFrame(matrix3(1, 2, 1, -0.2, 0, 0));

  assert.throws(() => first.beginFrame(matrix3()), /frame is already pending/);
  const encoder = mock.device.createCommandEncoder();
  firstFrame.encode(encoder);
  secondFrame.encode(encoder);
  const pass = encoder.beginRenderPass(renderPass);
  firstFrame.draw(pass, (_setup, buffers) => {
    assert.equal(buffers.positions, first.drawBuffers.positions);
    mock.events.push('draw-state:first');
  });
  secondFrame.draw(pass, (_setup, buffers) => {
    assert.equal(buffers.positions, second.drawBuffers.positions);
    assert.notEqual(buffers.positions, first.drawBuffers.positions);
    mock.events.push('draw-state:second');
  });
  pass.end();
  mock.device.queue.submit([encoder.finish()]);
  firstFrame.markSubmitted();
  secondFrame.markSubmitted();

  assert.equal(mock.events.filter((event) => event === 'encoder').length, 1);
  assert.equal(mock.events.filter((event) => event === 'renderPass').length, 1);
  assert.equal(mock.events.filter((event) => event === 'drawIndexedIndirect').length, 2);
  assert.equal(mock.events.filter((event) => event === 'submit').length, 1);
  assert.ok(mock.events.indexOf('pass:fail-closed PNT skin draw gate') < mock.events.indexOf('renderPass'));
  assert.ok(mock.events.indexOf('drawIndexedIndirect') < mock.events.indexOf('finish'));
  first.dispose();
  second.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('frame transaction rejects wrong ordering and defers disposal until abort', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuSkinningPntInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  const frame = instance.beginFrame(matrix3());
  const encoder = mock.device.createCommandEncoder();
  assert.throws(() => frame.draw(encoder.beginRenderPass(renderPass), () => {}), /requires a successful encode/);
  frame.encode(encoder);
  assert.throws(() => frame.encode(encoder), /exactly once/);
  instance.dispose();
  assert.ok(mock.buffers.some((buffer) => !buffer.destroyed));
  frame.abort();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.throws(() => instance.beginFrame(matrix3()), /disposed/);
});

test('pose input accessors cannot reenter a same-instance frame before its upload slot is reserved', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuSkinningPntInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  const hostile = {
    length: 16,
    get 0(): number {
      instance.beginFrame(matrix3());
      return 1;
    },
  } as unknown as ArrayLike<number>;
  assert.throws(() => instance.beginFrame(hostile), /frame is already pending/);
  const frame = instance.beginFrame(matrix3());
  frame.abort();
  instance.dispose();
});

test('dispose during shared-pass setup is deferred until the submitted frame is committed', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuSkinningPntInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  const frame = instance.beginFrame(matrix3());
  const encoder = mock.device.createCommandEncoder();
  frame.encode(encoder);
  const pass = encoder.beginRenderPass(renderPass);
  frame.draw(pass, () => {
    instance.dispose();
    assert.ok(mock.buffers.some((buffer) => !buffer.destroyed));
  });
  pass.end();
  mock.device.queue.submit([encoder.finish()]);
  frame.markSubmitted();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('GPU PNT frame exposes winding for uniform parity and retains the fail-closed compute/draw order', async () => {
  const mock = mockDevice();
  const defaults = await createGltfGpuSkinningPntInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  const writesBeforeDefaultReject = mock.events.filter((event) => event.startsWith('write:')).length;
  assert.throws(() => defaults.beginFrame(matrix3(-1, 1, 1)), /allowUniformNegativeParity: true/);
  assert.equal(mock.events.filter((event) => event.startsWith('write:')).length, writesBeforeDefaultReject);
  defaults.dispose();

  const instance = await createGltfGpuSkinningPntInstance(mock.device, source(), {
    drawArgs: { indexCount: 3 },
    allowUniformNegativeParity: true,
  });
  assert.match(mock.shaders.join('\n'), /expectedParity/);
  assert.match(mock.shaders.join('\n'), /w \* f32\(params\.expectedParity\)/);

  let negativeFace: string | undefined;
  instance.submitFrame(matrix3(-1, 1, 1), renderPass, (_pass, buffers, frontFace) => {
    assert.equal(buffers.tangents, instance.drawBuffers.tangents);
    negativeFace = frontFace;
  });
  assert.equal(negativeFace, 'cw');
  assert.ok(mock.events.some((event) => event.startsWith('write:') && event.includes('PNT tangent parameters')));

  let positiveFace: string | undefined;
  instance.submitFrame(matrix3(2, 3, 1), renderPass, (_pass, _buffers, frontFace) => { positiveFace = frontFace; });
  assert.equal(positiveFace, 'ccw');

  const skinCopy = mock.events.findIndex((event) => event.startsWith('copy:skinning validation status->P/N skin status'));
  const tangentCopy = mock.events.findIndex((event) => event.startsWith('copy:PNT tangent status->T skin status'));
  const gate = mock.events.indexOf('pass:fail-closed PNT skin draw gate');
  const render = mock.events.indexOf('renderPass');
  const draw = mock.events.indexOf('drawIndexedIndirect');
  const submit = mock.events.indexOf('submit');
  assert.ok(skinCopy >= 0 && tangentCopy > skinCopy && gate > tangentCopy && render > gate && draw > render && submit > draw);
  assert.equal(mock.events.filter((event) => event === 'drawIndexedIndirect').length, 2);
  assert.equal(instance.cpuSnapshotBytes, 128);
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('GPU pose preflight rejects different primitive parity before queue writes', async () => {
  const mock = mockDevice();
  const twoVertices: GltfGpuSkinningPntSource = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 2,
  };
  const instance = await createGltfGpuSkinningPntInstance(mock.device, twoVertices, { drawArgs: { indexCount: 3 } });
  assert.throws(
    () => instance.beginFrame(new Float32Array([...matrix3(), ...matrix3(-1, 1, 1)])),
    /mixed primitive transform parity/,
  );
  assert.equal(mock.events.includes('encoder'), false);
  assert.equal(mock.events.filter((event) => event.startsWith('write:')).length, 0);
  instance.dispose();
});
