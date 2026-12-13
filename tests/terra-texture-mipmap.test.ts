import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfSamplerDescriptor,
  uploadImageBitmapWithMipmaps,
} from '../src/terra/materials/texture.ts';

function mipDevice(options: {
  validationMessage?: string;
  outOfMemoryMessage?: string;
  pipelineError?: string;
  pushErrorScopeErrorAt?: number;
  popErrorScopeErrorAt?: number;
  deferQueueCompletion?: boolean;
} = {}) {
  const events: Array<{ kind: string; value?: unknown }> = [];
  const scopeFilters: string[] = [];
  let pushCount = 0;
  let textureDestroyCount = 0;
  let bufferDestroyCount = 0;
  let passCount = 0;
  let popCount = 0;
  let scopeDepth = 0;
  let maxScopeDepth = 0;
  let resolveQueueCompletion: (() => void) | undefined;
  const texture = {
    createView(descriptor: unknown) {
      events.push({ kind: 'view', value: descriptor });
      return { descriptor };
    },
    destroy() { textureDestroyCount += 1; events.push({ kind: 'texture-destroy' }); },
  } as unknown as GPUTexture;
  const queue = {
    copyExternalImageToTexture(source: unknown, destination: unknown, size: unknown) {
      events.push({ kind: 'external-copy', value: { source, destination, size } });
    },
    writeBuffer(_buffer: unknown, _offset: number, data: unknown) {
      events.push({ kind: 'write-buffer', value: Array.from(data as Uint32Array) });
    },
    submit(commands: unknown[]) { events.push({ kind: 'submit', value: commands.length }); },
    onSubmittedWorkDone() {
      events.push({ kind: 'queue-done' });
      if (!options.deferQueueCompletion) return Promise.resolve();
      return new Promise<void>((resolve) => { resolveQueueCompletion = resolve; });
    },
  };
  const device = {
    limits: { maxTextureDimension2D: 8192 },
    queue,
    pushErrorScope(filter: string) {
      pushCount += 1;
      if (options.pushErrorScopeErrorAt === pushCount) throw new Error('push scope failed ' + filter);
      scopeDepth += 1;
      maxScopeDepth = Math.max(maxScopeDepth, scopeDepth);
      scopeFilters.push(filter);
      events.push({ kind: 'push-scope', value: filter });
    },
    popErrorScope() {
      popCount += 1;
      scopeDepth -= 1;
      const filter = scopeFilters.pop();
      events.push({ kind: 'pop-scope', value: filter });
      if (options.popErrorScopeErrorAt === popCount) throw new Error('pop scope failed ' + filter);
      const message = filter === 'out-of-memory' ? options.outOfMemoryMessage : options.validationMessage;
      return Promise.resolve(message ? { message } : null);
    },
    createSampler(descriptor: unknown) {
      events.push({ kind: 'sampler', value: descriptor });
      return { descriptor } as GPUSampler;
    },
    createTexture(descriptor: unknown) {
      events.push({ kind: 'texture', value: descriptor });
      return texture;
    },
    createShaderModule(descriptor: unknown) {
      events.push({ kind: 'shader', value: descriptor });
      return {
        async getCompilationInfo() { return { messages: [] }; },
      } as unknown as GPUShaderModule;
    },
    createBindGroupLayout(descriptor: unknown) {
      events.push({ kind: 'bind-layout', value: descriptor });
      return {} as GPUBindGroupLayout;
    },
    createPipelineLayout(descriptor: unknown) {
      events.push({ kind: 'pipeline-layout', value: descriptor });
      return {} as GPUPipelineLayout;
    },
    createRenderPipeline(descriptor: unknown) {
      events.push({ kind: 'pipeline', value: descriptor });
      if (options.pipelineError) throw new Error(options.pipelineError);
      return {} as GPURenderPipeline;
    },
    createBuffer(descriptor: unknown) {
      events.push({ kind: 'buffer', value: descriptor });
      return {
        destroy() { bufferDestroyCount += 1; events.push({ kind: 'buffer-destroy' }); },
      } as GPUBuffer;
    },
    createBindGroup(descriptor: unknown) {
      events.push({ kind: 'bind-group', value: descriptor });
      return {} as GPUBindGroup;
    },
    createCommandEncoder(descriptor: unknown) {
      events.push({ kind: 'encoder', value: descriptor });
      return {
        beginRenderPass(passDescriptor: unknown) {
          passCount += 1;
          events.push({ kind: 'pass', value: passDescriptor });
          return {
            setPipeline(_pipeline: unknown) {},
            setBindGroup(_index: number, _group: unknown) {},
            draw(_vertexCount: number) {},
            end() {},
          } as unknown as GPURenderPassEncoder;
        },
        finish() { return {}; },
      } as unknown as GPUCommandEncoder;
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    stats: () => ({ textureDestroyCount, bufferDestroyCount, passCount, popCount, scopeDepth, maxScopeDepth }),
    resolveQueueCompletion: () => {
      if (!resolveQueueCompletion) throw new Error('queue completion is not pending');
      const resolve = resolveQueueCompletion;
      resolveQueueCompletion = undefined;
      resolve();
    },
  };
}

const bitmap = (width: number, height: number) => ({ width, height } as ImageBitmap);

test('maps each glTF mip minFilter mode to the WebGPU min and mipmap filters', () => {
  const cases = [
    [9984, 'nearest', 'nearest'],
    [9985, 'linear', 'nearest'],
    [9986, 'nearest', 'linear'],
    [9987, 'linear', 'linear'],
  ] as const;
  for (const [minFilter, min, mipmap] of cases) {
    const descriptor = createGltfSamplerDescriptor({ minFilter }, true);
    assert.equal(descriptor.minFilter, min);
    assert.equal(descriptor.mipmapFilter, mipmap);
    assert.equal(descriptor.lodMaxClamp, undefined, 'mipmap min filters may select generated levels');
    assert.throws(() => createGltfSamplerDescriptor({ minFilter }, false), /requires mipmaps/i);
  }
});

test('rejects fractional filter enums and leaves LOD unclamped so one-level views preserve minFilter', () => {
  assert.throws(() => createGltfSamplerDescriptor({ minFilter: 9984.5 }, true), /Unsupported glTF minFilter/);
  assert.throws(() => createGltfSamplerDescriptor({ minFilter: 9728.5 }, true), /Unsupported glTF minFilter/);
  for (const minFilter of [undefined, 9728, 9729]) {
    const descriptor = createGltfSamplerDescriptor({ ...(minFilter === undefined ? {} : { minFilter }) }, true);
    assert.equal(descriptor.lodMaxClamp, undefined);
  }
});

test('rejects images above the device texture dimension before any GPU allocation', async () => {
  const f = mipDevice();
  await assert.rejects(
    uploadImageBitmapWithMipmaps(f.device, bitmap(8193, 1)),
    /exceed maxTextureDimension2D 8192/,
  );
  assert.equal(f.events.some((event) => event.kind === 'texture'), false);
  assert.equal(f.stats().popCount, 0);
});

test('generates all NPOT levels to 1x1 with area-weighted source footprints', async () => {
  const f = mipDevice();
  const image = bitmap(5, 3);
  const result = await uploadImageBitmapWithMipmaps(f.device, image, {
    colorSpace: 'srgb',
    sampler: { minFilter: 9987, magFilter: 9728 },
  });

  assert.equal(result.format, 'rgba8unorm-srgb');
  assert.equal(result.mipLevelCount, 3, '5×3 → 2×1 → 1×1');
  assert.deepEqual((result.view as unknown as { descriptor: { baseMipLevel: number; mipLevelCount: number } }).descriptor,
    { baseMipLevel: 0, mipLevelCount: 3 }, 'mipmap sampler exposes the complete chain');
  const textureDescriptor = f.events.find((event) => event.kind === 'texture')?.value as GPUTextureDescriptor;
  assert.equal(textureDescriptor.mipLevelCount, 3);
  assert.equal(textureDescriptor.usage, 22, 'mip render targets include TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT');
  const externalCopy = f.events.find((event) => event.kind === 'external-copy')?.value as {
    destination: { colorSpace: string; premultipliedAlpha: boolean };
  };
  assert.equal(externalCopy.destination.colorSpace, 'srgb');
  assert.equal(externalCopy.destination.premultipliedAlpha, false, 'uploaded pixels and generated mips use straight alpha');
  const parameterBuffers = f.events.filter((event) => event.kind === 'buffer').map((event) => event.value as GPUBufferDescriptor);
  assert.equal(parameterBuffers.length, 2);
  for (const descriptor of parameterBuffers) {
    assert.equal(descriptor.usage, 0x40 | 0x08, 'uniform parameters must use UNIFORM | buffer COPY_DST');
    assert.equal((descriptor.usage! & 0x02) !== 0, false, 'MAP_WRITE is not allowed alongside UNIFORM');
  }
  assert.deepEqual(f.events.find((event) => event.kind === 'sampler')?.value, {
    magFilter: 'nearest',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
  });
  assert.equal(f.stats().passCount, 2);
  assert.deepEqual(
    f.events.filter((event) => event.kind === 'write-buffer').map((event) => event.value),
    [[5, 3, 2, 1], [2, 1, 1, 1]],
  );
  assert.ok(f.events.some((event) => event.kind === 'queue-done'),
    'the async API waits until mip generation commands complete');
  assert.equal(f.stats().popCount, 2);
  assert.equal(f.stats().maxScopeDepth, 2);
  result.destroy();
  result.destroy();
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.equal(f.stats().bufferDestroyCount, 2);
});

test('a non-mipmap sampler gets a base-only default view even when mip levels were generated', async () => {
  const f = mipDevice();
  const result = await uploadImageBitmapWithMipmaps(f.device, bitmap(4, 2));
  assert.equal(result.mipLevelCount, 3);
  assert.deepEqual((result.view as unknown as { descriptor: { baseMipLevel: number; mipLevelCount: number } }).descriptor,
    { baseMipLevel: 0, mipLevelCount: 1 });
  result.destroy();
});

test('waits for captured validation errors and destroys the mipmapped texture', async () => {
  const f = mipDevice({ validationMessage: 'bad mip render pass' });
  await assert.rejects(
    uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)),
    /WebGPU mipmapped texture upload failed \(validation: bad mip render pass\)/,
  );
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.equal(f.stats().bufferDestroyCount, 2);
  assert.equal(f.stats().popCount, 2);
});

test('captures out-of-memory allocation errors and destroys every partial resource', async () => {
  const f = mipDevice({ outOfMemoryMessage: 'texture allocation failed' });
  await assert.rejects(
    uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)),
    /out-of-memory: texture allocation failed/,
  );
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.equal(f.stats().bufferDestroyCount, 2);
  assert.equal(f.stats().popCount, 2);
  assert.equal(f.stats().scopeDepth, 0);
});

test('cleans partial setup when the second error scope cannot be pushed', async () => {
  const f = mipDevice({ pushErrorScopeErrorAt: 2 });
  await assert.rejects(uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)), /push scope failed out-of-memory/);
  assert.equal(f.stats().scopeDepth, 0);
  assert.equal(f.stats().popCount, 1, 'only the successfully pushed validation scope is popped');
  assert.equal(f.stats().textureDestroyCount, 0);
});

test('preserves the setup error and cleans up when an error-scope pop fails', async () => {
  const f = mipDevice({ pipelineError: 'invalid mip pipeline', popErrorScopeErrorAt: 1 });
  await assert.rejects(
    uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)),
    /invalid mip pipeline .*error-scope pop: out-of-memory: pop scope failed out-of-memory/,
  );
  assert.equal(f.stats().scopeDepth, 0);
  assert.equal(f.stats().popCount, 2);
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.equal(f.stats().bufferDestroyCount, 0);
});

test('cleans resources when validation scope pop fails on the success path', async () => {
  const f = mipDevice({ popErrorScopeErrorAt: 2 });
  await assert.rejects(uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)), /pop scope failed validation/);
  assert.equal(f.stats().scopeDepth, 0);
  assert.equal(f.stats().popCount, 2);
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.equal(f.stats().bufferDestroyCount, 2);
});

test('preserves the primary error and cleans resources after a synchronous popErrorScope throw', async () => {
  const f = mipDevice({ pipelineError: 'primary pipeline failure', popErrorScopeErrorAt: 1 });
  await assert.rejects(
    uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)),
    /primary pipeline failure .*error-scope pop: out-of-memory: pop scope failed out-of-memory/,
  );
  assert.equal(f.stats().scopeDepth, 0);
  assert.equal(f.stats().popCount, 2, 'validation pop still runs after synchronous OOM pop failure');
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.ok(f.events.some((event) => event.kind === 'queue-done'));
});

test('retains transient buffers until submitted mip work completes', async () => {
  const f = mipDevice({ deferQueueCompletion: true });
  let settled = false;
  const upload = uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)).then((value) => {
    settled = true;
    return value;
  });
  await Promise.resolve();
  assert.equal(settled, false, 'the upload remains pending while submitted work is incomplete');
  assert.equal(f.stats().bufferDestroyCount, 0, 'uniform buffers remain alive for submitted mip commands');
  assert.equal(f.stats().textureDestroyCount, 0, 'the output texture remains owned by the pending upload');
  f.resolveQueueCompletion();
  const result = await upload;
  assert.equal(f.stats().bufferDestroyCount, 2, 'transient buffers are released after queue completion');
  assert.equal(f.stats().textureDestroyCount, 0, 'successful result retains its output texture');
  result.destroy();
  assert.equal(f.stats().textureDestroyCount, 1);
});

test('cleans the texture when mip pipeline creation fails under validation scope', async () => {
  const f = mipDevice({ pipelineError: 'invalid mip pipeline' });
  await assert.rejects(uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)), /invalid mip pipeline/);
  assert.equal(f.stats().textureDestroyCount, 1);
  assert.equal(f.stats().bufferDestroyCount, 0);
  assert.equal(f.stats().popCount, 2);
  const queueDoneIndex = f.events.findIndex((event) => event.kind === 'queue-done');
  const textureDestroyIndex = f.events.findIndex((event) => event.kind === 'texture-destroy');
  assert.ok(queueDoneIndex >= 0 && queueDoneIndex < textureDestroyIndex,
    'queued external-image copy completes before texture destruction after a mip-pipeline failure');
});

test('concurrent uploads on one device pop independent validation scopes before awaiting', async () => {
  const f = mipDevice();
  const [first, second] = await Promise.all([
    uploadImageBitmapWithMipmaps(f.device, bitmap(4, 4)),
    uploadImageBitmapWithMipmaps(f.device, bitmap(8, 8)),
  ]);
  assert.equal(f.stats().popCount, 4);
  assert.equal(f.stats().scopeDepth, 0);
  assert.equal(f.stats().maxScopeDepth, 2);
  first.destroy();
  second.destroy();
  assert.equal(f.stats().textureDestroyCount, 2);
});

test('1×1 input returns one level without allocating a mip render pipeline', async () => {
  const f = mipDevice();
  const result = await uploadImageBitmapWithMipmaps(f.device, bitmap(1, 1));
  assert.equal(result.mipLevelCount, 1);
  assert.equal(f.stats().passCount, 0);
  assert.equal(f.events.some((event) => event.kind === 'pipeline'), false);
  result.destroy();
});
