import type { TerraTerrainDraw } from '@realityfork/terra/render';
import { bands, framesPerSecond } from './fft.js';
import type { Weights } from './score.ts';
import field from './field.wgsl?raw';
import life from './life.wgsl?raw';
import trails from './trails.wgsl?raw';

const strands = 192, samples = 1024;
const filaments = strands / 8;
export const count = strands * samples;

export async function createField(device: GPUDevice, spectrum: Uint8Array<ArrayBuffer>) {
  const shader = device.createShaderModule({ label: 'Fourier Resonance', code: [field, life, trails].join('\n') });
  const errors = (await shader.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) throw Error(errors.map(m => 'WGSL ' + m.lineNum + ' ' + m.message).join('\n'));
  const depthStencil: GPUDepthStencilState = {
    format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always',
  };
  const format: GPUTextureFormat = 'rgba16float';
  const additive: GPUColorTargetState = { format, blend: {
    color: { srcFactor: 'one', dstFactor: 'one' },
    alpha: { srcFactor: 'zero', dstFactor: 'one' },
  } };
  const [update, stars, fibers, petals, streaks, sources, scatter, sky] = await Promise.all([
    device.createComputePipelineAsync({
      label: 'Fourier synthesis', layout: 'auto', compute: { module: shader, entryPoint: 'synth' },
    }),
    device.createRenderPipelineAsync({
      label: 'Luminous grains', layout: 'auto', depthStencil,
      vertex: { module: shader, entryPoint: 'grain', buffers: [{
        arrayStride: 32, stepMode: 'instance', attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x4' },
          { shaderLocation: 1, offset: 16, format: 'float32x4' },
        ],
      }] },
      fragment: { module: shader, entryPoint: 'light', targets: [additive] },
    }),
    device.createRenderPipelineAsync({
      label: 'Resonance filaments', layout: 'auto', depthStencil,
      vertex: { module: shader, entryPoint: 'fiberVertex' },
      fragment: { module: shader, entryPoint: 'fiberLight', targets: [additive] },
    }),
    device.createRenderPipelineAsync({
      label: 'Iridescent petals', layout: 'auto', depthStencil,
      vertex: { module: shader, entryPoint: 'membrane' },
      fragment: { module: shader, entryPoint: 'silk', targets: [additive] },
    }),
    device.createRenderPipelineAsync({
      label: 'Comet trails', layout: 'auto', depthStencil,
      primitive: { topology: 'triangle-strip' },
      vertex: { module: shader, entryPoint: 'trailVertex' },
      fragment: { module: shader, entryPoint: 'trailLight', targets: [additive] },
    }),
    device.createRenderPipelineAsync({
      label: 'Particle light map', layout: 'auto',
      vertex: { module: shader, entryPoint: 'splatVertex' },
      fragment: { module: shader, entryPoint: 'splat', targets: [additive] },
    }),
    device.createRenderPipelineAsync({
      label: 'Light shafts', layout: 'auto',
      vertex: { module: shader, entryPoint: 'skyVertex' },
      fragment: { module: shader, entryPoint: 'scatter', targets: [{ format }] },
    }),
    device.createRenderPipelineAsync({
      label: 'Resonance atmosphere', layout: 'auto', depthStencil,
      vertex: { module: shader, entryPoint: 'skyVertex' },
      fragment: { module: shader, entryPoint: 'skyColor', targets: [{ format }] },
    }),
  ]);

  const data = new Float32Array(52);
  const control = device.createBuffer({ label: 'Resonance parameters', size: data.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const vertices = device.createBuffer({ label: 'Projected grains', size: count * 32,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX });
  const rows = spectrum.length / bands;
  const fft = device.createTexture({ label: 'Neuroglitch spectrogram', size: [bands, rows],
    format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: fft }, spectrum, { bytesPerRow: bands }, [bands, rows]);
  const uniform = { binding: 0, resource: { buffer: control } };
  const linear = { binding: 2, resource: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }) };
  const group = device.createBindGroup({ layout: update.getBindGroupLayout(0), entries: [
    uniform, { binding: 1, resource: fft.createView() },
    linear,
    { binding: 3, resource: { buffer: vertices } },
  ] });
  const paths = device.createBindGroup({ layout: fibers.getBindGroupLayout(0), entries: [
    uniform, { binding: 4, resource: { buffer: vertices } },
  ] });
  const garden = device.createBindGroup({ layout: petals.getBindGroupLayout(0), entries: [uniform] });
  const tracers = device.createBindGroup({ layout: streaks.getBindGroupLayout(0), entries: [uniform] });
  const lightTarget = (label: string, width: number, height: number) => device.createTexture({
    label, size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const emission = lightTarget('Emitter density', 256, 160);
  const shafts = lightTarget('Scattered light', 384, 240);
  const emissionView = emission.createView(), shaftView = shafts.createView();
  const emitters = device.createBindGroup({ layout: sources.getBindGroupLayout(0), entries: [
    { binding: 4, resource: { buffer: vertices } },
  ] });
  const density = device.createBindGroup({ layout: scatter.getBindGroupLayout(0), entries: [
    linear, { binding: 5, resource: emissionView },
  ] });
  const backdrop = device.createBindGroup({ layout: sky.getBindGroupLayout(0), entries: [
    uniform, linear, { binding: 5, resource: shaftView },
  ] });
  const lighting = (encoder: GPUCommandEncoder, view: GPUTextureView,
    pipeline: GPURenderPipeline, group: GPUBindGroup, points: number, instances = 1) => {
    const pass = encoder.beginRenderPass({ colorAttachments: [
      { view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
    ] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(points, instances);
    pass.end();
  };

  const draw: TerraTerrainDraw = {
    gpuBytes: vertices.size + control.size + spectrum.byteLength
      + 8 * (emission.width * emission.height + shafts.width * shafts.height),
    setMesh() {},
    encode(pass) {
      pass.setPipeline(sky);
      pass.setBindGroup(0, backdrop);
      pass.draw(3);
      const petalCount = data[50]! > 0 ? 24 : 0;
      const distant = petalCount && data[31]! >= 133 ? 128 : 0;
      const wings = (petalCount || data[48]! > 0) && data[31]! >= 87 ? 64 : 0;
      if (petalCount || wings) {
        pass.setPipeline(petals);
        pass.setBindGroup(0, garden);
        if (petalCount) pass.draw(32 * 16 * 6, petalCount);
        if (distant) pass.draw(16 * 8 * 6, distant, 0, 24);
        if (wings) pass.draw(16 * 8 * 6, wings, 0, 152);
      }
      pass.setPipeline(stars);
      pass.setVertexBuffer(0, vertices);
      pass.draw(6, count);
      pass.setPipeline(fibers);
      pass.setBindGroup(0, paths);
      pass.draw(samples * 6, filaments);
      pass.setPipeline(streaks);
      pass.setBindGroup(0, tracers);
      let trailsDrawn = 0;
      function emit(family: number, instances: number) {
        pass.draw(84, instances, 0, family * 512);
        trailsDrawn += instances;
      }
      if (data[27]! > 0) emit(0, 144);
      if (data[49]! > 0) emit(1, 52);
      if (data[48]! > 0) { emit(2, 22); emit(3, 144); }
      if (petalCount) { emit(4, 76); emit(5, 228); }
      if (data[51]! >= 0) emit(6, 248);
      return (count + samples * filaments + 32 * 16 * petalCount + 16 * 8 * (wings + distant) + 41 * trailsDrawn) * 2;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      vertices.destroy();
      control.destroy();
      fft.destroy();
      emission.destroy();
      shafts.destroy();
    },
  };
  return {
    draw,
    synthesize(clip: Float32Array, width: number, height: number, seconds: number,
      levels: readonly number[], shapes: Weights, motion: number, fronts: Float32Array, burst: number,
      gardenTime: number) {
      data.set(clip);
      data.set([width, height, seconds, motion], 16);
      data.set(levels, 20);
      for (let i = 0; i < 4; i++) data[24 + i] = shapes[i]!;
      data[48] = shapes[4];
      data[49] = shapes[5];
      data[50] = shapes[6];
      data[51] = burst;
      data.set([bands, rows, framesPerSecond, gardenTime], 28);
      data.set(fronts, 32);
      device.queue.writeBuffer(control, 0, data);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(update);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(count / 128));
      pass.end();
      lighting(encoder, emissionView, sources, emitters, 6, count / 4);
      lighting(encoder, shaftView, scatter, density, 3);
      device.queue.submit([encoder.finish()]);
    },
  };
}
