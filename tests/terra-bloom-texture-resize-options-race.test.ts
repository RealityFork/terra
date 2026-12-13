import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraTextureBloom, type TerraTextureBloomOptions } from '../src/terra/postprocess/bloom-texture.ts';

test('updateOptions during pending resize is reflected by the committed parameter buffer', async () => {
  Object.assign(globalThis, {
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2, COPY_SRC: 4 },
    GPUShaderStage: { FRAGMENT: 2 },
  });

  let releaseResizeScope!: () => void;
  const resizeScopeGate = new Promise<void>((resolve) => { releaseResizeScope = resolve; });
  let signalCandidateWrite!: () => void;
  const candidateWrite = new Promise<void>((resolve) => { signalCandidateWrite = resolve; });
  let holdNextScope = false;
  let bufferWriteCount = 0;
  const createdGroups: Array<{ entries: Array<{ binding: number; resource: any }> }> = [];

  const makeTexture = (width: number, height: number, format = 'rgba16float', usage = 7) => ({
    width, height, format, usage,
    createView: () => ({}),
    destroy() {},
  });
  const device: any = {
    limits: { maxTextureDimension2D: 4096 },
    pushErrorScope() {},
    async popErrorScope() {
      if (holdNextScope) {
        holdNextScope = false;
        await resizeScopeGate;
      }
      return null;
    },
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (descriptor: { size: number }) => ({
      bytes: new ArrayBuffer(descriptor.size),
      destroy() {},
    }),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createTexture: (descriptor: { size: [number, number] }) => makeTexture(...descriptor.size),
    createBindGroup: (descriptor: { entries: Array<{ binding: number; resource: any }> }) => {
      const group = { entries: descriptor.entries };
      createdGroups.push(group);
      return group;
    },
    queue: {
      writeBuffer(buffer: { bytes: ArrayBuffer }, _offset: number, data: ArrayBuffer) {
        new Uint8Array(buffer.bytes).set(new Uint8Array(data));
        bufferWriteCount++;
        // The resize candidate buffer has just received its old options. Hold
        // its error-scope completion so updateOptions runs before resize commits.
        if (bufferWriteCount === 2) {
          holdNextScope = true;
          signalCandidateWrite();
        }
      },
    },
  };

  const source = makeTexture(2, 2);
  const oldOptions: TerraTextureBloomOptions = { threshold: 1, knee: 0.25, radius: 1, intensity: 0.5 };
  const newOptions: TerraTextureBloomOptions = { threshold: 3, knee: 0.75, radius: 4, intensity: 2 };
  const bloom = await createTerraTextureBloom(device, 2, 2, source as any, oldOptions);
  const resizedSource = makeTexture(4, 4);
  const resizing = bloom.resize(4, 4, resizedSource as any);

  // Wait until the candidate parameter write happened and release the held scope only
  // after updateOptions has had a chance to write the currently active buffer.
  await candidateWrite;
  bloom.updateOptions(newOptions);
  releaseResizeScope();
  await resizing;

  const committedCompositeGroup = createdGroups.at(-1)!;
  const committedParams = committedCompositeGroup.entries.find((entry) => entry.binding === 2)!.resource.buffer;
  const committedThreshold = new DataView(committedParams.bytes).getFloat32(16, true);
  const committedIntensity = new DataView(committedParams.bytes).getFloat32(28, true);

  assert.deepEqual(bloom.options, newOptions);
  assert.equal(committedThreshold, newOptions.threshold);
  assert.equal(committedIntensity, newOptions.intensity);
  bloom.dispose();
});
