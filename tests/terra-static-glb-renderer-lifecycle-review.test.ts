import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';

type TrackedBuffer = GPUBuffer & { readonly label: string; destroyCount: number };
type TrackedTexture = GPUTexture & { destroyCount: number };
type Deferred<T> = { promise: Promise<T>; resolve(value: T): void };

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function makeMock(canvasWidth = 64, canvasHeight = 64) {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, INDEX: 16, VERTEX: 32, UNIFORM: 64 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2 } },
  });

  const buffers: TrackedBuffer[] = [];
  const textures: TrackedTexture[] = [];
  const drawnVertices: GPUBuffer[] = [];
  let configureFailure = false;
  let configureCount = 0;
  let unconfigureCount = 0;
  let compilationDeferred = false;
  let compilationRequested = false;
  const compilationInfo = deferred<GPUCompilationInfo>();
  let lost = deferred<GPUDeviceLostInfo>();
  let failNextOom = false;
  let failValidationPush = false;
  let failPopAfterConsume = false;
  const fences: Deferred<void>[] = [];
  let deferFences = false;
  let submitted = 0;
  const scopeStack: string[] = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 24,
      maxStorageBufferBindingSize: 1 << 23,
      maxUniformBufferBindingSize: 1 << 16,
      maxTextureDimension2D: 8192,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxColorAttachments: 8,
    },
    get lost() { return lost.promise; },
    lose() { lost.resolve({ message: 'injected loss' } as GPUDeviceLostInfo); },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() { submitted += 1; },
      onSubmittedWorkDone() {
        if (!deferFences) return Promise.resolve();
        const fence = deferred<void>();
        fences.push(fence);
        return fence.promise;
      },
    },
    pushErrorScope(filter: string) {
      if (filter === 'validation' && failValidationPush) {
        failValidationPush = false;
        throw new Error('injected validation push failure');
      }
      scopeStack.push(filter);
    },
    popErrorScope() {
      const filter = scopeStack.pop();
      if (failPopAfterConsume) {
        failPopAfterConsume = false;
        throw new Error('injected pop-after-consume failure');
      }
      if (filter === 'out-of-memory' && failNextOom) {
        failNextOom = false;
        return Promise.resolve({ message: 'injected OOM' } as GPUOutOfMemoryError);
      }
      return Promise.resolve(null);
    },
    injectOom() { failNextOom = true; },
    injectValidationPushFailure() { failValidationPush = true; },
    injectPopAfterConsumeFailure() { failPopAfterConsume = true; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = {
        label: descriptor.label ?? 'buffer',
        size: descriptor.size,
        usage: descriptor.usage ?? 0,
        destroyCount: 0,
        destroy() { this.destroyCount += 1; },
      } as TrackedBuffer;
      buffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const extent = descriptor.size;
      const width = Array.isArray(extent) ? extent[0]! : extent.width;
      const height = Array.isArray(extent) ? extent[1]! : extent.height;
      const texture = {
        width,
        height,
        destroyCount: 0,
        createView() { return {}; },
        destroy() { this.destroyCount += 1; },
      } as TrackedTexture;
      textures.push(texture);
      return texture;
    },
    createSampler() { return {}; },
    createShaderModule() {
      return {
        getCompilationInfo() {
          compilationRequested = true;
          return compilationDeferred ? compilationInfo.promise : Promise.resolve({ messages: [] } as GPUCompilationInfo);
        },
      };
    },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup() { return {}; },
    createRenderPipeline() { return {}; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer(_slot: number, buffer: GPUBuffer) { drawnVertices.push(buffer); },
            setIndexBuffer() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  } as unknown as GPUDevice & { lose(): void; injectOom(): void; injectValidationPushFailure(): void; injectPopAfterConsumeFailure(): void };

  const context = {
    configure() {
      configureCount += 1;
      if (configureFailure) throw new Error('injected configure failure');
    },
    unconfigure() { unconfigureCount += 1; },
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  const canvas = {
    clientWidth: canvasWidth,
    clientHeight: canvasHeight,
    width: canvasWidth,
    height: canvasHeight,
    getContext() { return context; },
  } as unknown as HTMLCanvasElement;
  return {
    device,
    context,
    canvas,
    buffers,
    textures,
    fences,
    drawnVertices,
    failConfigure() { configureFailure = true; },
    deferCompilation() { compilationDeferred = true; compilationRequested = false; },
    resolveCompilation() { compilationInfo.resolve({ messages: [] } as GPUCompilationInfo); },
    get compilationRequested() { return compilationRequested; },
    get configureCount() { return configureCount; },
    get unconfigureCount() { return unconfigureCount; },
    setDeferFences(value: boolean) { deferFences = value; },
    submitted: () => submitted,
    resolveFence(index: number) { fences[index]!.resolve(); },
    async drainFences() {
      for (let i = 0; i < 8; i += 1) {
        for (const fence of fences) fence.resolve();
        await Promise.resolve();
      }
    },
    get fenceCount() { return fences.length; },
    get scopeDepth() { return scopeStack.length; },
  };
}

const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

async function loadFixture(): Promise<Uint8Array> {
  return new Uint8Array(await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url)));
}

async function waitFor(predicate: () => boolean, message: string): Promise<void> {
  for (let i = 0; i < 40; i += 1) {
    if (predicate()) return;
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
  assert.fail(message);
}

async function createRenderer(mock: ReturnType<typeof makeMock>): Promise<TerraStaticGlbRenderer> {
  return createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
  });
}

test('malformed scene inputs release the pending budget and leave the active scene intact', async t => {
  const mock = makeMock();
  const glb = await loadFixture();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', maxPendingInputBytes: glb.byteLength,
  });
  t.after(() => renderer.dispose());
  await renderer.setScene(glb);
  const initial = renderer.getInstances();
  assert.ok(initial.length > 0);
  const damaged = new Uint8Array(glb);
  damaged[0] = 0;
  await assert.rejects(renderer.setScene(damaged), /magic/);
  await assert.rejects(renderer.setSceneFromGltf(new Blob(['{}']), new Array(1)), {
    name: 'TerraStaticGlbRendererError', message: /path and Blob/,
  });
  assert.deepEqual(renderer.getInstances(), initial);
  await renderer.setScene(glb);
  assert.equal(renderer.getInstances().length, initial.length);
  await renderer.dispose();
  for (const buffer of mock.buffers) assert.equal(buffer.destroyCount, 1, buffer.label);
});

test('deferred retirement fences serialize replacement and clear without early buffer destruction', async (t) => {
  const glb = await loadFixture();
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { await mock.drainFences(); mock.device.lose(); await mock.drainFences(); await renderer.dispose(); });

  const rendererOwnedBufferCount = mock.buffers.length;
  await renderer.setScene(glb, 0);
  assert.equal(mock.scopeDepth, 0);
  const firstSceneBuffers = mock.buffers.slice(rendererOwnedBufferCount);
  const firstDrawCount = renderer.activeDrawCount;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.submitted(), 1);

  mock.setDeferFences(true);
  const bufferCountBeforeReplacement = mock.buffers.length;
  const replace = renderer.setScene(glb, 0);
  await waitFor(() => mock.fenceCount === 1, 'replacement should wait for the old scene queue fence');
  const replacementBuffers = mock.buffers.slice(bufferCountBeforeReplacement);
  assert.ok(replacementBuffers.length > 0, 'candidate scene resources should be fully built before publication');
  assert.equal(renderer.activeDrawCount, firstDrawCount, 'replacement scene is published while old GPU work is fenced');
  mock.drawnVertices.length = 0;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.ok(mock.drawnVertices.length > 0 && mock.drawnVertices.every((buffer) => replacementBuffers.includes(buffer as TrackedBuffer)),
    'frames submitted while retiring the previous scene bind only the replacement buffers');
  assert.ok(firstSceneBuffers.every((buffer) => buffer.destroyCount === 0),
    'old scene buffers remain live while submitted work is pending');

  const clear = renderer.setScene(undefined);
  await Promise.resolve();
  assert.ok(replacementBuffers.every((buffer) => buffer.destroyCount === 0),
    'clear queues behind the replacement transaction');

  mock.resolveFence(0);
  await waitFor(() => mock.fenceCount === 2, 'clear should fence the replacement scene before destruction');
  assert.ok(firstSceneBuffers.every((buffer) => buffer.destroyCount === 1),
    'old scene is destroyed only after its fence resolves');
  assert.ok(replacementBuffers.every((buffer) => buffer.destroyCount === 0),
    'replacement stays live until the clear fence resolves');

  mock.resolveFence(1);
  await Promise.all([replace, clear]);
  assert.equal(renderer.activeDrawCount, 0);
  assert.ok(replacementBuffers.every((buffer) => buffer.destroyCount === 1));
});

test('canvas depth reuses its view and keeps it when a resized attachment fails', async (t) => {
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { mock.device.lose(); await renderer.dispose(); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const createTexture = mock.device.createTexture.bind(mock.device);
  let viewsCreated = 0;
  let failView = false;
  mock.device.createTexture = descriptor => {
    const texture = createTexture(descriptor);
    if (descriptor.label === 'Terra static renderer depth') {
      const createView = texture.createView.bind(texture);
      texture.createView = () => {
        viewsCreated++;
        if (failView) throw new Error('injected depth view failure');
        return createView();
      };
    }
    return texture;
  };

  renderer.render(frame);
  const first = mock.textures.at(-1)!;
  renderer.render(frame);
  assert.equal(viewsCreated, 1);

  failView = true;
  mock.canvas.width = 96;
  assert.throws(() => renderer.render(frame), /injected depth view failure/);
  const failed = mock.textures.at(-1)!;
  assert.equal(failed.destroyCount, 1);
  assert.equal(first.destroyCount, 0);

  mock.canvas.width = 64;
  renderer.render(frame);
  assert.equal(viewsCreated, 2);

  failView = false;
  mock.canvas.width = 96;
  renderer.render(frame);
  const replacement = mock.textures.at(-1)!;
  assert.equal(viewsCreated, 3);
  await renderer.dispose();
  assert.deepEqual([first, failed, replacement].map(texture => texture.destroyCount), [1, 1, 1]);
});

test('depth retirement survives a rejected fence and respects later submissions', async (t) => {
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { mock.device.lose(); await renderer.dispose(); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const queue = mock.device.queue;
  const rejectedFence = () => Promise.reject(new Error('injected fence failure'));
  const laterFence = deferred<void>();
  const lastFence = deferred<void>();

  renderer.render(frame);
  const firstDepth = mock.textures.at(-1)!;
  queue.onSubmittedWorkDone = rejectedFence;
  mock.canvas.width = 96;
  renderer.render(frame);
  const secondDepth = mock.textures.at(-1)!;
  await Promise.resolve();
  assert.equal(firstDepth.destroyCount, 0, 'a failed fence leaves the previous depth live');

  queue.onSubmittedWorkDone = () => laterFence.promise;
  mock.canvas.width = 128;
  renderer.render(frame);
  const thirdDepth = mock.textures.at(-1)!;
  queue.onSubmittedWorkDone = () => lastFence.promise;
  mock.canvas.width = 160;
  renderer.render(frame);
  const fourthDepth = mock.textures.at(-1)!;

  laterFence.resolve();
  await waitFor(() => firstDepth.destroyCount === 1 && secondDepth.destroyCount === 1, 'later fence covers both earlier retirements');
  assert.equal(thirdDepth.destroyCount, 0, 'a fence must leave later work pending');
  assert.equal(fourthDepth.destroyCount, 0);

  let disposalFenced = false;
  queue.onSubmittedWorkDone = () => { disposalFenced = true; return rejectedFence(); };
  const disposal = renderer.dispose();
  await waitFor(() => disposalFenced, 'renderer disposal should request a fence');
  await Promise.resolve();
  assert.equal(thirdDepth.destroyCount, 0);
  assert.equal(fourthDepth.destroyCount, 0);
  assert.equal(mock.unconfigureCount, 0);

  mock.device.lose();
  await disposal;
  assert.equal(renderer.status, 'disposed');
  assert.deepEqual([firstDepth, secondDepth, thirdDepth, fourthDepth].map(texture => texture.destroyCount), [1, 1, 1, 1]);
  assert.equal(mock.unconfigureCount, 1);
  lastFence.resolve();
  await Promise.resolve();
  assert.equal(thirdDepth.destroyCount, 1, 'a fence completing after loss must not destroy twice');
});

test('deferred candidate OOM rolls back only the candidate and preserves the active scene', async (t) => {
  const glb = await loadFixture();
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { mock.device.lose(); await renderer.dispose(); });

  await renderer.setScene(glb, 0);
  const activeBuffers = [...mock.buffers];
  mock.device.injectOom();
  await assert.rejects(renderer.setScene(glb, 0), /setup failed|out.of.memory|OOM/i);
  assert.equal(mock.scopeDepth, 0, 'candidate setup error scopes must be balanced');
  const candidateBuffers = mock.buffers.slice(activeBuffers.length);
  assert.ok(candidateBuffers.length > 0);
  assert.ok(candidateBuffers.every((buffer) => buffer.destroyCount === 1),
    'every partial candidate buffer must be destroyed on deferred OOM');
  assert.ok(activeBuffers.every((buffer) => buffer.destroyCount === 0),
    'the committed scene remains owned after replacement failure');

  const beforeSubmit = mock.submitted();
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.submitted(), beforeSubmit + 1, 'the prior scene remains renderable after candidate rollback');
});

test('device loss during deferred candidate setup discards it and never publishes a ready scene', async (t) => {
  const glb = await loadFixture();
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { mock.device.lose(); await renderer.dispose(); });
  await renderer.setScene(glb, 0);
  const activeBuffers = [...mock.buffers];

  // Hold the next pair of scope results so loss occurs after allocation but before commit.
  const scopeResults: Array<Deferred<GPUError | null>> = [];
  const originalPop = mock.device.popErrorScope.bind(mock.device);
  mock.device.popErrorScope = () => {
    const result = deferred<GPUError | null>();
    scopeResults.push(result);
    return result.promise;
  };
  const pending = renderer.setScene(glb, 0);
  await waitFor(() => scopeResults.length === 2, 'candidate should reach deferred error-scope validation');
  const candidateBuffers = mock.buffers.slice(activeBuffers.length);
  assert.ok(candidateBuffers.length > 0);
  mock.device.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  scopeResults[0]!.resolve(null);
  scopeResults[1]!.resolve(null);
  await assert.rejects(pending, /lost/i);
  assert.ok(candidateBuffers.every((buffer) => buffer.destroyCount === 1),
    'late candidate is destroyed after loss instead of being published');
  assert.equal(renderer.activeDrawCount, 0);
  mock.device.popErrorScope = originalPop;
});

test('synchronous second error-scope push failure preserves the caller scope and active scene', async (t) => {
  const glb = await loadFixture();
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { mock.device.lose(); await renderer.dispose(); });
  await renderer.setScene(glb, 0);
  const activeDrawCount = renderer.activeDrawCount;
  mock.device.pushErrorScope('internal');
  mock.device.injectValidationPushFailure();
  await assert.rejects(renderer.setScene(glb, 0), /injected validation push failure/);
  assert.equal(mock.scopeDepth, 1, 'failed validation push must drain only its paired outer OOM scope');
  assert.equal(renderer.activeDrawCount, activeDrawCount, 'failed scope setup must preserve the active scene');
  await mock.device.popErrorScope();
  assert.equal(mock.scopeDepth, 0);
});

test('pop that consumes its scope before throwing preserves caller scope and rolls back layout resources', async () => {
  const mock = makeMock();
  mock.device.pushErrorScope('internal');
  mock.device.injectPopAfterConsumeFailure();
  await assert.rejects(createRenderer(mock), /initialization failed/i);
  assert.equal(mock.scopeDepth, 1, 'rollback must pop only the still-open renderer scope');
  assert.ok(mock.buffers.length > 0 && mock.buffers.every((buffer) => buffer.destroyCount === 1));
  assert.ok(mock.textures.every((texture) => texture.destroyCount === 1));
  await mock.device.popErrorScope();
});

test('pop that consumes its scope before throwing rolls back a scene candidate and preserves caller scope', async (t) => {
  const glb = await loadFixture();
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  t.after(async () => { mock.device.lose(); await renderer.dispose(); });
  await renderer.setScene(glb, 0);
  const activeBuffers = [...mock.buffers];
  const activeDrawCount = renderer.activeDrawCount;
  const candidateStart = mock.buffers.length;
  mock.device.pushErrorScope('internal');
  mock.device.injectPopAfterConsumeFailure();
  await assert.rejects(renderer.setScene(glb, 0), /injected pop-after-consume failure/);
  assert.equal(mock.scopeDepth, 1, 'candidate rollback must not consume caller-owned scope');
  const candidateBuffers = mock.buffers.slice(candidateStart);
  assert.ok(candidateBuffers.length > 0 && candidateBuffers.every((buffer) => buffer.destroyCount === 1));
  assert.ok(activeBuffers.every((buffer) => buffer.destroyCount === 0));
  assert.equal(renderer.activeDrawCount, activeDrawCount);
  await mock.device.popErrorScope();
});

test('device loss during shader compilation rejects bootstrap and releases initialized layout resources', async () => {
  const mock = makeMock();
  mock.deferCompilation();
  const pending = createRenderer(mock);
  await waitFor(() => mock.compilationRequested, 'renderer should request shader compilation info');
  mock.device.lose();
  mock.resolveCompilation();
  await assert.rejects(pending, /lost during renderer initialization/i);
  assert.equal(mock.configureCount, 0, 'a lost device must not configure the canvas');
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1), 'any initialized uniform buffers are rolled back');
  assert.ok(mock.textures.every((texture) => texture.destroyCount === 1), 'any initialized fallback textures are rolled back');
});

test('renderer reserves a canvas during startup and releases it after disposal', async () => {
  const mock = makeMock();
  mock.deferCompilation();
  const first = createRenderer(mock);
  await assert.rejects(createRenderer(mock), /already has/);
  mock.resolveCompilation();
  const a = await first;
  await assert.rejects(createRenderer(mock), /already has/);
  await a.dispose();
  const b = await createRenderer(mock);
  try {
    await a.dispose();
    assert.equal(mock.unconfigureCount, 1);
    b.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 3] });
  } finally { await b.dispose(); }
});

test('factory releases only its own device after bootstrap failure', async t => {
  const mock = makeMock(), prior = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  t.after(() => prior ? Object.defineProperty(globalThis, 'navigator', prior) : Reflect.deleteProperty(globalThis, 'navigator'));
  let acquired = 0, destroyed = 0;
  mock.device.destroy = () => { destroyed++; };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: {
    requestAdapter: async () => ({ requestDevice: async () => { acquired++; return mock.device; } }),
  } } });
  mock.failConfigure();
  const options = { context: mock.context, format: 'rgba8unorm' as const };
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { ...options, maxInputBytes: 0 }), /maxInputBytes/);
  assert.equal(acquired, 0);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, options), /configure/i);
  assert.equal(destroyed, 1);
  await assert.rejects(createRenderer(mock), /configure/i);
  assert.equal(destroyed, 1);
});

test('canvas configure failure rolls back all initialized renderer-owned buffers and fallback textures', async () => {
  const mock = makeMock();
  mock.failConfigure();
  await assert.rejects(createRenderer(mock), /configure/i);
  assert.ok(mock.buffers.length > 0 && mock.buffers.every((buffer) => buffer.destroyCount === 1));
  assert.equal(mock.textures.length, 4);
  assert.ok(mock.textures.every((texture) => texture.destroyCount === 1));
  assert.equal(mock.unconfigureCount, 1);
  assert.equal(mock.scopeDepth, 0);
});

for (const stage of ['canvas', 'HDR'] as const) {
  test(`late ${stage} failure retires a prepared Patch GI coordinator on a borrowed device`, async () => {
    const mock = makeMock();
    Object.assign(mock.device.limits, {
      maxStorageBuffersPerShaderStage: 8, maxBindGroups: 4, maxComputeWorkgroupsPerDimension: 65_535,
    });
    mock.device.createComputePipeline = () => ({ getBindGroupLayout() { return {}; } }) as GPUComputePipeline;
    const configure = mock.context.configure.bind(mock.context);
    let liveAtConfigure = 0;
    mock.context.configure = configuration => {
      liveAtConfigure = mock.buffers.filter(buffer => buffer.label.startsWith('Terra GI ') && !buffer.destroyCount).length;
      configure(configuration);
    };
    if (stage === 'canvas') mock.failConfigure();

    await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device, context: mock.context, format: 'rgba8unorm', patchGi: { radius: 1 },
      ...(stage === 'HDR' ? { outputColor: 'hdr-reinhard' as const, maxHdrTargetBytes: 8 } : {}),
    }), stage === 'canvas' ? /configure/i : /HDR output initialization failed/);
    assert.ok(liveAtConfigure > 0, 'Patch GI must have succeeded before injecting the failure');
    for (const buffer of mock.buffers) assert.equal(buffer.destroyCount, 1, buffer.label);
    assert.ok(mock.textures.every(texture => texture.destroyCount === 1));
    assert.equal(mock.unconfigureCount, 1);
    assert.equal(mock.scopeDepth, 0);
  });
}
