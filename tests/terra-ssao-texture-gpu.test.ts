import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeTerraTextureSsaoReference,
  createTerraTextureSsaoGpuPass,
  TerraTextureSsaoGpuError,
  TERRA_TEXTURE_SSAO_MAX_PIXELS,
  validateTerraTextureSsaoGpuCapacity,
  validateTerraTextureSsaoOptions,
  type TerraTextureSsaoCpuInput,
  type TerraTextureSsaoGpuLimits,
  type TerraTextureSsaoProjection,
  type TerraTextureSsaoOptions,
} from '../src/terra/postprocess/ssao-texture-gpu.ts';

const limits: TerraTextureSsaoGpuLimits = {
  maxTextureDimension2D: 8192,
  maxBufferSize: 256 * 1024 * 1024,
  maxUniformBufferBindingSize: 64 * 1024,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxSampledTexturesPerShaderStage: 16,
  maxStorageTexturesPerShaderStage: 4,
};
const options: TerraTextureSsaoOptions = {
  radius: 1,
  bias: 0.01,
  sampleRadiusPixels: 1,
  intensity: 1,
};

function perspective(width: number, height: number): TerraTextureSsaoProjection {
  const near = 0.1, far = 10, f = 1 / Math.tan(Math.PI / 6), aspect = width / height;
  const a = -far / (far - near), b = -near * far / (far - near);
  const projection = new Float32Array(16);
  projection[0] = f / aspect;
  projection[5] = f;
  projection[10] = a;
  projection[11] = -1;
  projection[14] = b;
  const inverseProjection = new Float32Array(16);
  inverseProjection[0] = aspect / f;
  inverseProjection[5] = 1 / f;
  inverseProjection[11] = 1 / b;
  inverseProjection[14] = -1;
  inverseProjection[15] = a / b;
  return { projection, inverseProjection };
}

function perspectiveDepthRange(
  width: number,
  height: number,
  depthNear: number,
  depthFar: number,
): TerraTextureSsaoProjection {
  const standard = perspective(width, height);
  const scale = depthFar - depthNear;
  const projection = Float32Array.from(standard.projection);
  projection[10] = scale * standard.projection[10]! - depthNear;
  projection[14] = scale * standard.projection[14]!;
  const inverseProjection = new Float32Array(16);
  inverseProjection[0] = 1 / projection[0]!;
  inverseProjection[5] = 1 / projection[5]!;
  inverseProjection[11] = 1 / projection[14]!;
  inverseProjection[14] = -1;
  inverseProjection[15] = projection[10]! / projection[14]!;
  return { projection, inverseProjection };
}

function orthographic(width: number, height: number): TerraTextureSsaoProjection {
  const near = 0.1, far = 10, sx = 0.5, sy = 0.5;
  const a = -1 / (far - near), b = -near / (far - near);
  const projection = new Float32Array(16);
  projection[0] = sx;
  projection[5] = sy;
  projection[10] = a;
  projection[14] = b;
  projection[15] = 1;
  const inverseProjection = new Float32Array(16);
  inverseProjection[0] = 1 / sx;
  inverseProjection[5] = 1 / sy;
  inverseProjection[10] = 1 / a;
  inverseProjection[14] = -b / a;
  inverseProjection[15] = 1;
  void width; void height;
  return { projection, inverseProjection };
}

function depthAt(projection: TerraTextureSsaoProjection['projection'], viewZ: number): number {
  return (projection[10]! * viewZ + projection[14]!) / (projection[11]! * viewZ + projection[15]!);
}

function scene(kind: 'perspective' | 'orthographic', foreground: boolean): TerraTextureSsaoCpuInput {
  const width = 17, height = 13;
  const matrices = kind === 'perspective' ? perspective(width, height) : orthographic(width, height);
  const flat = Math.fround(depthAt(matrices.projection, -4));
  const front = Math.fround(depthAt(matrices.projection, -3.5));
  const depth = new Float32Array(width * height).fill(flat);
  const normals = new Float32Array(width * height * 3);
  for (let pixel = 0; pixel < width * height; pixel += 1) normals[pixel * 3 + 2] = 1;
  depth[0] = 1;
  normals[0] = normals[1] = normals[2] = 0;
  if (foreground) depth[Math.floor(height / 2) * width + Math.floor(width / 2)] = front;
  return { width, height, depth, normals, ...matrices };
}

test('plans matching texture dimensions and ceil-divided 8x8 dispatch', () => {
  assert.deepEqual(validateTerraTextureSsaoGpuCapacity(17, 9, limits), {
    width: 17, height: 9, pixelCount: 153, workgroupsX: 3, workgroupsY: 2, uniformBytes: 160,
  });
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(0, 1, limits), /positive safe integers/);
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(2049, 2049, limits), /hard limit/);
  assert.equal(TERRA_TEXTURE_SSAO_MAX_PIXELS, 4_194_304);
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(16, 16, { ...limits, maxTextureDimension2D: 8 }), /maxTextureDimension2D/);
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(16, 16, { ...limits, maxUniformBufferBindingSize: 128 }), /maxUniformBufferBindingSize/);
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(16, 16, { ...limits, maxComputeWorkgroupsPerDimension: 1 }), /maxComputeWorkgroupsPerDimension/);
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(1, 1, { ...limits, maxSampledTexturesPerShaderStage: 1 }), /two sampled textures/);
  assert.throws(() => validateTerraTextureSsaoGpuCapacity(1, 1, { ...limits, maxStorageTexturesPerShaderStage: 0 }), /positive safe integer/);
});

test('CPU oracle returns flat visibility and ignores background for both projection types', () => {
  for (const kind of ['perspective', 'orthographic'] as const) {
    const input = scene(kind, false);
    const output = computeTerraTextureSsaoReference(input, options);
    assert.equal(output[0], 1, 'background pixel should remain unoccluded');
    for (const value of output) assert.ok(Math.abs(value - 1) < 1e-6, kind + ' flat scene should be unoccluded');
  }
});

test('keeps valid depth32float geometry just below far depth distinct from clear background', () => {
  const input = scene('orthographic', false);
  const farGeometry = Math.fround(depthAt(input.projection, -9.999995));
  const front = Math.fround(depthAt(input.projection, -9.9));
  assert.ok(farGeometry >= 0.999999 && farGeometry < 1, 'fixture depth sits in the previously discarded far-plane band');
  input.depth.fill(farGeometry);
  input.depth[0] = 1;
  input.normals[0] = 0;
  input.normals[1] = 0;
  input.normals[2] = 1;
  const y = Math.floor(input.height / 2), x = Math.floor(input.width / 2);
  const receiver = y * input.width + x;
  input.depth[receiver + 1] = front;
  const output = computeTerraTextureSsaoReference(input, options);
  assert.ok(output[receiver]! < 1, 'far-plane receiver adjacent to closer geometry still participates in AO');
  assert.equal(output[0], 1, 'depth 1 remains background even when its normal is non-zero');
  input.depth[receiver] = 1;
  const withClearBackground = computeTerraTextureSsaoReference(input, options);
  assert.equal(withClearBackground[receiver], 1, 'exact far-plane depth collides with clear and is treated as background');
});

test('CPU oracle darkens nearby receivers next to a front-depth occluder', () => {
  for (const kind of ['perspective', 'orthographic'] as const) {
    const input = scene(kind, true);
    const output = computeTerraTextureSsaoReference(input, options);
    const target = Math.floor(input.height / 2) * input.width + Math.floor(input.width / 2) - 1;
    assert.ok(output[target]! < 1, kind + ' nearby receiver should be occluded');
    assert.equal(output[0], 1, 'background must remain white');
    assert.ok(output.every((value) => value >= 0 && value <= 1));
  }
});

test('rejects reverse-Z and custom depth subranges, while retaining other input validation', () => {
  const input = scene('perspective', false);
  const reversed = { ...input, ...perspectiveDepthRange(input.width, input.height, 1, 0) };
  assert.throws(() => computeTerraTextureSsaoReference(reversed, options), /reverse-Z/);
  const customDepthRange = { ...input, ...perspectiveDepthRange(input.width, input.height, 0.2, 0.8) };
  assert.throws(() => computeTerraTextureSsaoReference(customDepthRange, options), /standard forward-Z WebGPU depth|map a positive finite near\/far range/);
  assert.throws(() => validateTerraTextureSsaoOptions({ ...options, radius: 0 }), /radius/);
  assert.throws(() => validateTerraTextureSsaoOptions({ ...options, bias: 1 }), /bias/);
  assert.throws(() => validateTerraTextureSsaoOptions({ ...options, sampleRadiusPixels: 1.5 }), /integer/);
  const badDepth = scene('orthographic', false);
  badDepth.depth[1] = Number.NaN;
  assert.throws(() => computeTerraTextureSsaoReference(badDepth, options), /depth must be finite/);
  const badNormal = scene('orthographic', false);
  badNormal.normals[3] = Number.POSITIVE_INFINITY;
  assert.throws(() => computeTerraTextureSsaoReference(badNormal, options), /normals must be finite/);
});

test('allows exact zero matrix entries but rejects nonzero Float64 entries erased by Float32 packing', () => {
  const base = scene('orthographic', false);
  assert.doesNotThrow(() => computeTerraTextureSsaoReference(base, options));

  const projection = Float64Array.from(base.projection);
  const inverseProjection = Float64Array.from(base.inverseProjection);
  projection[1] = 1e-50;
  inverseProjection[1] = -4e-50;
  assert.throws(
    () => computeTerraTextureSsaoReference({ ...base, projection, inverseProjection }, options),
    /representable as Float32 without underflow to zero/,
  );
});

interface MockTexture {
  readonly width: number;
  readonly height: number;
  readonly depthOrArrayLayers: number;
  readonly dimension: GPUTextureDimension;
  readonly format: GPUTextureFormat;
  readonly usage: number;
  readonly mipLevelCount: number;
  readonly sampleCount: number;
  readonly destroyCalls: number;
  createView(descriptor?: GPUTextureViewDescriptor): GPUTextureView;
  destroy(): void;
}
function mockGpu() {
  Object.defineProperty(globalThis, 'GPUTextureUsage', {
    configurable: true,
    value: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
  });
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { UNIFORM: 64, COPY_DST: 8 },
  });
  const buffers: { destroyCalls: number; destroy(): void }[] = [];
  const textures: { destroyCalls: number; destroy(): void; createView(): object }[] = [];
  const events: string[] = [];
  const scopes: GPUErrorFilter[] = [];
  let loseDevice!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { loseDevice = resolve; });
  const createInputTexture = (format: GPUTextureFormat): GPUTexture => ({
    width: 4, height: 4, depthOrArrayLayers: 1, dimension: '2d', format,
    usage: 4 | 16, mipLevelCount: 1, sampleCount: 1, destroyCalls: 0,
    createView() { return {} as GPUTextureView; },
    destroy() { this.destroyCalls += 1; },
  } as unknown as GPUTexture);
  const device = {
    limits,
    lost,
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); },
    async popErrorScope() { scopes.pop(); return null; },
    createBuffer() {
      const buffer = { destroyCalls: 0, destroy() { this.destroyCalls += 1; } };
      buffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const texture = {
        descriptor, destroyCalls: 0,
        createView() { return {}; },
        destroy() { this.destroyCalls += 1; },
      };
      textures.push(texture);
      return texture;
    },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
    queue: {
      writeBuffer() { events.push('writeBuffer'); },
      writeTexture() { events.push('writeTexture'); },
      submit() { events.push('submit'); },
    },
    createCommandEncoder() {
      events.push('encoder');
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x: number, y: number) { events.push('dispatch:' + x + ':' + y); },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
    destroy() {},
  } as unknown as GPUDevice;
  return {
    device, buffers, textures, events, scopes,
    depth: createInputTexture('depth32float'),
    normal: createInputTexture('rgba16float'),
    lose: () => loseDevice({ message: 'mock device loss' } as GPUDeviceLostInfo),
  };
}

test('validates caller texture contracts, uploads only small uniforms, reuses output and disposes owned resources', async () => {
  const mock = mockGpu();
  const pass = await createTerraTextureSsaoGpuPass(mock.device, {
    width: 4, height: 4, depthTexture: mock.depth, normalTexture: mock.normal,
  });
  assert.equal(mock.scopes.length, 0);
  assert.equal(mock.textures.length, 1, 'only the output texture is owned');
  mock.events.length = 0;
  const out1 = pass.encode(perspective(4, 4), options);
  // A consumer using out1 must be queued before the next encode overwrites it.
  mock.device.queue.submit([]);
  const out2 = pass.encode(orthographic(4, 4), options);
  assert.equal(out1, pass.outputTexture);
  assert.equal(out2, pass.outputTexture);
  assert.deepEqual(mock.events, [
    'writeBuffer', 'encoder', 'dispatch:1:1', 'submit', 'submit',
    'writeBuffer', 'encoder', 'dispatch:1:1', 'submit',
  ]);
  pass.dispose();
  pass.dispose();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls === 1), true);
  assert.equal(mock.textures.every((texture) => texture.destroyCalls === 1), true);
  assert.throws(() => pass.encode(perspective(4, 4), options), /disposed/);
});

test('rejects mismatched or non-sampleable input textures before allocation', async () => {
  const mock = mockGpu();
  const wrongSize = { ...mock.normal, width: 3 } as GPUTexture;
  await assert.rejects(createTerraTextureSsaoGpuPass(mock.device, {
    width: 4, height: 4, depthTexture: mock.depth, normalTexture: wrongSize,
  }), /matching single-sample/);
  assert.equal(mock.textures.length, 0);
  const noBinding = {
    ...mock.normal,
    usage: 0,
  } as GPUTexture;
  await assert.rejects(createTerraTextureSsaoGpuPass(mock.device, {
    width: 4, height: 4, depthTexture: mock.depth, normalTexture: noBinding,
  }), /TEXTURE_BINDING/);
  assert.equal(mock.textures.length, 0);
});

test('blocks further dispatch and releases owned output after device loss', async () => {
  const mock = mockGpu();
  const pass = await createTerraTextureSsaoGpuPass(mock.device, {
    width: 4, height: 4, depthTexture: mock.depth, normalTexture: mock.normal,
  });
  mock.lose();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(pass.deviceLost, true);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls >= 1), true);
  assert.equal(mock.textures.every((texture) => texture.destroyCalls >= 1), true);
  assert.throws(() => pass.encode(perspective(4, 4), options), /device is lost/);
  pass.dispose();
});
