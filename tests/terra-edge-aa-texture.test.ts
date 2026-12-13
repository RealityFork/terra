import assert from 'node:assert/strict';
import test from 'node:test';
import {
  EdgeAaTextureError,
  createEdgeAaTexturePass,
  validateEdgeAaTextureConfig,
} from '../src/terra/postprocess/edge-aa-texture.ts';

const limits = {
  maxTextureDimension2D: 8192,
  maxUniformBufferBindingSize: 65536,
  maxSampledTexturesPerShaderStage: 16,
  maxColorAttachments: 8,
};

test('validates texture dimensions, formats, LDR color-space parameters and device limits', () => {
  const config = validateEdgeAaTextureConfig({ width: 17, height: 9, colorSpace: 'srgb', outputFormat: 'bgra8unorm' }, limits);
  assert.equal(config.pixelCount, 153);
  assert.equal(config.outputFormat, 'bgra8unorm');
  assert.equal(config.strength, 0.25);
  assert.throws(() => validateEdgeAaTextureConfig({ width: 0, height: 1, colorSpace: 'linear', outputFormat: 'rgba8unorm' }), /width/);
  assert.throws(() => validateEdgeAaTextureConfig({ width: 2049, height: 2049, colorSpace: 'linear', outputFormat: 'rgba8unorm' }), /pixel count/);
  assert.throws(() => validateEdgeAaTextureConfig({ width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba16float' as never }), /outputFormat/);
  assert.throws(() => validateEdgeAaTextureConfig({ width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba8unorm', options: { strength: 0.6 } }), /strength/);
  assert.throws(() => validateEdgeAaTextureConfig({ width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba8unorm' }, { ...limits, maxTextureDimension2D: 1 }), /maxTextureDimension2D/);
  assert.throws(() => validateEdgeAaTextureConfig({ width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba8unorm' }, { ...limits, maxUniformBufferBindingSize: 16 }), /uniform/);
});

interface MockBuffer { readonly descriptor: GPUBufferDescriptor; destroyCalls: number; destroy(): void; }
interface MockTexturePassGpu {
  readonly device: GPUDevice;
  readonly buffers: MockBuffer[];
  readonly writes: number[];
  readonly calls: string[];
  setError(error: GPUError | null): void;
}
function mockGpu(): MockTexturePassGpu {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { UNIFORM: 1, COPY_DST: 2 } });
  const buffers: MockBuffer[] = [], writes: number[] = [], calls: string[] = [];
  const scopes: Array<{ filter: GPUErrorFilter; error: GPUError | null }> = [];
  let pendingError: GPUError | null = null;
  const device = {
    limits,
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: { writeBuffer(buffer: MockBuffer, offset: number, data: ArrayBuffer | ArrayBufferView) { writes.push(data.byteLength); calls.push('write'); } },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push({ filter, error: null }); calls.push('push:' + filter); },
    popErrorScope() {
      const scope = scopes.pop()!;
      if (pendingError && pendingError.message.includes(scope.filter)) {
        scope.error = pendingError;
        pendingError = null;
      }
      calls.push('pop:' + scope.filter);
      return Promise.resolve(scope.error);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer: MockBuffer = { descriptor, destroyCalls: 0, destroy() { this.destroyCalls += 1; } };
      buffers.push(buffer);
      calls.push('createBuffer');
      return buffer;
    },
    createShaderModule() {
      calls.push('createShaderModule');
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createRenderPipeline() {
      calls.push('createPipeline');
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { calls.push('createBindGroup'); return {}; },
  } as unknown as GPUDevice;
  return {
    device, buffers, writes, calls,
    setError(error) { pendingError = error; },
  };
}

test('creates one reusable texture pass, records directly to a target and disposes its only owned buffer', async () => {
  const mock = mockGpu();
  const pass = await createEdgeAaTexturePass(mock.device, {} as GPUTextureView, {
    width: 17, height: 9, colorSpace: 'srgb', outputFormat: 'rgba8unorm',
  });
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]!.descriptor.size, 32);
  assert.ok(mock.calls.indexOf('pop:out-of-memory') < mock.calls.indexOf('pop:validation'));
  assert.equal(mock.writes.length, 1);
  const commands: string[] = [];
  const renderPass = {
    setPipeline() { commands.push('pipeline'); },
    setBindGroup(index: number) { commands.push('group:' + index); },
    draw(vertices: number) { commands.push('draw:' + vertices); },
    end() { commands.push('end'); },
  };
  pass.encode({ beginRenderPass(descriptor: GPURenderPassDescriptor) {
    assert.equal(descriptor.colorAttachments?.length, 1);
    assert.equal(descriptor.colorAttachments?.[0]?.loadOp, 'clear');
    commands.push('begin');
    return renderPass;
  } } as unknown as GPUCommandEncoder, {} as GPUTextureView);
  assert.deepEqual(commands, ['begin', 'pipeline', 'group:0', 'draw:3', 'end']);
  pass.updateOptions({ strength: 0, edgeThreshold: 0.2, alphaThreshold: 0.8 });
  assert.equal(mock.writes.length, 2);
  pass.dispose();
  pass.dispose();
  assert.equal(pass.disposed, true);
  assert.equal(mock.buffers[0]!.destroyCalls, 1);
  assert.throws(() => pass.encode({} as GPUCommandEncoder, {} as GPUTextureView), /disposed/);
});

test('retains scoped validation failure and destroys the candidate uniform buffer', async () => {
  const mock = mockGpu();
  const validation = new Error('validation') as GPUError;
  mock.setError(validation);
  await assert.rejects(
    createEdgeAaTexturePass(mock.device, {} as GPUTextureView, { width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba8unorm' }),
    (error: unknown) => error instanceof EdgeAaTextureError && error.cause === validation,
  );
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]!.destroyCalls, 1);
});

test('device loss during async creation rejects and destroys partial resources', async () => {
  let signalLoss!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { signalLoss = resolve; });
  const mock = mockGpu();
  Object.defineProperty(mock.device, 'lost', { value: lost });
  signalLoss({ reason: 'destroyed', message: 'device lost before pass setup completed' } as GPUDeviceLostInfo);
  await assert.rejects(
    createEdgeAaTexturePass(mock.device, {} as GPUTextureView, { width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba8unorm' }),
    /device was lost during setup/,
  );
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]!.destroyCalls, 1);
});

test('device loss disables encoding and leaves textures caller-owned', async () => {
  let signalLoss!: (info: GPUDeviceLostInfo) => void;
  const mock = mockGpu();
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { signalLoss = resolve; });
  Object.defineProperty(mock.device, 'lost', { value: lost });
  const pass = await createEdgeAaTexturePass(mock.device, {} as GPUTextureView, {
    width: 2, height: 2, colorSpace: 'linear', outputFormat: 'rgba8unorm',
  });
  signalLoss({ reason: 'destroyed', message: 'test device loss' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.throws(() => pass.encode({} as GPUCommandEncoder, {} as GPUTextureView), /device is lost/);
  pass.dispose();
  assert.equal(mock.buffers[0]!.destroyCalls, 1);
});
