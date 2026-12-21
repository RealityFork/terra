import type { TerraTerrainDraw } from '@realityfork/terra/render';
import source from './horizon.wgsl?raw';

// Tileable noise with filtered octaves. Each channel has an independent seed.
// Building this once keeps the high-frequency streams stable on smaller screens.
function createNoise(device: GPUDevice) {
  const size = 512;
  const noise = device.createTexture({
    label: 'Horizon • turbulent gas', size: [size, size], format: 'rgba8unorm',
    mipLevelCount: 1 + Math.log2(size), usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const values = new Uint8Array(size * size * 4);
  let seed = 0x94fab6dc;
  for (let i = 0; i < values.length; i++) {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    values[i] = seed >>> 24;
  }
  for (let w = size, level = 0; w > 0; w >>= 1, level++) {
    device.queue.writeTexture({ texture: noise, mipLevel: level }, values, { bytesPerRow: 4 * w }, [w, w]);
    for (let j = 0; j < w / 2 && w > 1; j++) {
      for (let i = 0; i < w / 2; i++) {
        const base = 8 * (w * j + i);
        for (let k = 0; k < 4; k++) {
          const a = base + k, b = a + 4 * w;
          values[4 * (j * w / 2 + i) + k] =
            (values[a] + values[a + 4] + values[b] + values[b + 4] + 2) >> 2;
        }
      }
    }
  }
  return noise;
}

export async function createLens(device: GPUDevice) {
  const shader = device.createShaderModule({ label: 'Event Horizon • optical paths', code: source });
  const errors = (await shader.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) throw Error(errors.map(e => 'WGSL ' + e.lineNum + ' ' + e.message).join('\n'));
  const pipeline = await device.createRenderPipelineAsync({
    label: 'Horizon • lensed accretion disk', layout: 'auto',
    vertex: { module: shader, entryPoint: 'screen' },
    fragment: { module: shader, entryPoint: 'trace', targets: [{ format: 'rgba16float' }] },
    depthStencil: { format: 'depth24plus', depthCompare: 'always', depthWriteEnabled: false },
  });
  const values = new Float32Array(8);
  const buffer = device.createBuffer({ label: 'Horizon • camera and time', size: values.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const noise = createNoise(device);
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer } },
    { binding: 1, resource: noise.createView() },
    { binding: 2, resource: device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat',
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' }) },
  ] });
  // Submit inside Terra's HDR pass, before edge AA and the display transform.
  const draw: TerraTerrainDraw = {
    gpuBytes: buffer.size + 4 * (4 * noise.width * noise.height - 1) / 3,
    setMesh() {},
    encode(pass) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      return 1;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      noise.destroy();
      buffer.destroy();
    },
  };
  return {
    draw,
    update(width: number, height: number, elapsed: number, approach: number, roll: number, tilt: number, zoom: number) {
      values.set([width, height, elapsed, approach, Math.cos(roll), Math.sin(roll), tilt, zoom]);
      device.queue.writeBuffer(buffer, 0, values);
    },
  };
}
