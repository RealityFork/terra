import assert from 'node:assert/strict';
import test from 'node:test';
import {
  POSTPROCESS_CHAIN_HDR_FORMAT,
  POSTPROCESS_CHAIN_TONEMAP,
  TerraPostprocessChainError,
  createTerraPostprocessChain,
  terraPostprocessChainCpu,
  validateTerraPostprocessChainConfig,
  validateTerraPostprocessHdr,
} from '../src/terra/postprocess/postprocess-chain.ts';

const limits = {
  maxBufferSize: 1 << 26,
  maxUniformBufferBindingSize: 65536,
  maxStorageBufferBindingSize: 1 << 25,
  maxComputeWorkgroupsPerDimension: 65535,
  maxStorageBuffersPerShaderStage: 8,
};
function hdr(width: number, height: number): Float32Array {
  const pixels = new Float32Array(width * height * 4);
  for (let i = 0; i < pixels.length; i += 4) {
    const value = (i / 4) % 5;
    pixels[i] = value * 0.45;
    pixels[i + 1] = value * 0.2;
    pixels[i + 2] = value * 0.8;
    pixels[i + 3] = (i / 4) % 7 === 0 ? 0.5 : 1;
  }
  return pixels;
}
const chainConfig = {
  width: 8,
  height: 8,
  inputFormat: POSTPROCESS_CHAIN_HDR_FORMAT,
  toneMap: POSTPROCESS_CHAIN_TONEMAP,
} as const;

test('validates RGBA32F limits, dimensions and bloom even-size restriction before allocation', () => {
  const checked = validateTerraPostprocessChainConfig(chainConfig, limits);
  assert.equal(checked.pixelCount, 64);
  assert.equal(checked.bufferBytes, 64 * 16);
  assert.equal(checked.workgroupsX, 1);
  assert.equal(checked.workgroupsY, 1);
  assert.throws(() => validateTerraPostprocessChainConfig({ ...chainConfig, inputFormat: 'rgba16float' as never }, limits), /inputFormat/);
  assert.throws(() => validateTerraPostprocessChainConfig({ ...chainConfig, toneMap: 'aces' as never }, limits), /reinhard/);
  assert.throws(() => validateTerraPostprocessChainConfig({ ...chainConfig, width: 3, bloom: { threshold: 1, knee: 0.5, radius: 1, intensity: 1 } }, limits), /even dimensions/);
  assert.throws(() => validateTerraPostprocessChainConfig({ ...chainConfig, width: 2049, height: 2049 }, limits), /4194304/);
  assert.throws(() => validateTerraPostprocessChainConfig(chainConfig, { ...limits, maxStorageBufferBindingSize: 256 }), /device limits/);
  assert.throws(() => validateTerraPostprocessChainConfig(chainConfig, { ...limits, maxStorageBuffersPerShaderStage: 1 }), /two storage buffers/);
});

test('validates finite linear HDR RGB and straight alpha separately from LDR', () => {
  validateTerraPostprocessHdr(new Float32Array([0, 1.25, 30, 0.4]), 1);
  assert.throws(() => validateTerraPostprocessHdr(new Float32Array([0, 0, 0]), 1), /configured dimensions/);
  assert.throws(() => validateTerraPostprocessHdr(new Float32Array([-0.1, 0, 0, 1]), 1), /non-negative/);
  assert.throws(() => validateTerraPostprocessHdr(new Float32Array([0, 0, 0, 1.1]), 1), /alpha/);
  assert.throws(() => validateTerraPostprocessHdr(new Float32Array([0, 0, Number.NaN, 1]), 1), /finite/);
});

test('Reinhard maps scene-linear HDR RGB to linear LDR and preserves alpha when effects are disabled', () => {
  const input = new Float32Array([0, 0.5, 1, 0.5, 2, 4, 8, 1]);
  const output = terraPostprocessChainCpu(input, 2, 1, { bloom: false, edgeAa: false });
  const expected = [0, 1 / 3, 1 / 2, 0.5, 2 / 3, 0.8, 8 / 9, 1];
  for (let i = 0; i < expected.length; i += 1) assert.ok(Math.abs(output[i]! - expected[i]!) <= 1e-7, 'component ' + i);
});

test('zero-intensity bloom equals omitted bloom and edge AA can be independently disabled', () => {
  const input = hdr(8, 8);
  const noBloom = terraPostprocessChainCpu(input, 8, 8, { bloom: false, edgeAa: false });
  const zeroBloom = terraPostprocessChainCpu(input, 8, 8, {
    bloom: { threshold: 0.5, knee: 0.25, radius: 1, intensity: 0 },
    edgeAa: false,
  });
  assert.deepEqual(zeroBloom, noBloom);
  const withAa = terraPostprocessChainCpu(input, 8, 8, { bloom: false, edgeAa: { strength: 0.25, edgeThreshold: 0.01 } });
  assert.equal(withAa.length, noBloom.length);
  assert.ok(Array.from(withAa).every(Number.isFinite));
});

test('setup failure preserves the primary error and attempts every owned-buffer cleanup', async () => {
  const destroyed: number[] = [];
  let created = 0;
  let popCount = 0;
  const mockDevice = {
    limits,
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    async popErrorScope() {
      popCount += 1;
      return popCount === 5 ? { message: 'injected setup validation failure' } : null;
    },
    createBuffer(descriptor: { size: number; usage: number }) {
      const index = created;
      created += 1;
      return {
        size: descriptor.size,
        usage: descriptor.usage,
        destroy() {
          destroyed.push(index);
          if (index === 0) throw new Error('injected first destroy failure');
        },
      };
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;

  await assert.rejects(
    createTerraPostprocessChain(mockDevice, { ...chainConfig, bloom: false, edgeAa: false }),
    (error: unknown) => {
      assert.ok(error instanceof TerraPostprocessChainError);
      assert.match(error.message, /injected setup validation failure/);
      assert.match(error.message, /owned buffer 0 destroy: injected first destroy failure/);
      assert.equal((error as Error & { cause?: unknown }).cause instanceof Error, true);
      return true;
    },
  );
  assert.deepEqual(destroyed, [0, 1, 2]);
  assert.equal(popCount, 5);
});

test('dispose attempts every owned buffer and remains idempotent after a cleanup error', async () => {
  const destroyed: number[] = [];
  let created = 0;
  const mockDevice = {
    limits,
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: { size: number; usage: number }) {
      const index = created;
      created += 1;
      return {
        size: descriptor.size,
        usage: descriptor.usage,
        destroy() {
          destroyed.push(index);
          if (index === 0) throw new Error('injected first destroy failure');
        },
      };
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;

  const chain = await createTerraPostprocessChain(mockDevice, { ...chainConfig, bloom: false, edgeAa: false });
  assert.throws(() => chain.dispose(), /owned buffer 0 destroy: injected first destroy failure/);
  assert.deepEqual(destroyed, [0, 1, 2]);
  chain.dispose();
  assert.deepEqual(destroyed, [0, 1, 2]);
});

test('parallel chain creation leaves no validation scope open across asynchronous shader compilation', async () => {
  let activeScopes = 0;
  let maximumScopes = 0;
  let oomScopes = 0;
  let compilationCount = 0;
  let releaseCompilers!: () => void;
  const bothCompilersReady = new Promise<void>((resolve) => { releaseCompilers = resolve; });
  const mockDevice = {
    limits,
    queue: { writeBuffer() {} },
    pushErrorScope(type: string) {
      if (type === 'out-of-memory') oomScopes += 1;
      else assert.equal(type, 'validation');
      activeScopes += 1;
      maximumScopes = Math.max(maximumScopes, activeScopes);
    },
    popErrorScope() {
      activeScopes -= 1;
      return Promise.resolve(null);
    },
    createBuffer(descriptor: { size: number; usage: number }) {
      return { size: descriptor.size, usage: descriptor.usage, destroy() {} };
    },
    createShaderModule() {
      return {
        getCompilationInfo() {
          assert.equal(activeScopes, 0, 'async shader compilation must begin after all scopes are popped');
          compilationCount += 1;
          if (compilationCount === 2) releaseCompilers();
          return bothCompilersReady.then(() => ({ messages: [] }));
        },
      };
    },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;

  const [first, second] = await Promise.all([
    createTerraPostprocessChain(mockDevice, { ...chainConfig, bloom: false, edgeAa: false }),
    createTerraPostprocessChain(mockDevice, { ...chainConfig, bloom: false, edgeAa: false }),
  ]);
  assert.equal(compilationCount, 2);
  assert.equal(activeScopes, 0);
  assert.equal(oomScopes, 4, 'each chain scopes its two owned-buffer allocation groups for OOM');
  assert.ok(maximumScopes <= 2, 'each owned-buffer allocation uses only its nested validation/OOM scopes');
  first.dispose();
  second.dispose();
});
