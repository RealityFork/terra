import type { V3 } from '../common.ts';
import hash from './foundry-hash.wgsl?raw';
import shaderSource from './foundry-particles.wgsl?raw';

export const maxFoundrySpheres = 60_000;
const workgroupSize = 128;

export async function createFoundryParticles(device: GPUDevice, readableBodies = false) {
  const shader = device.createShaderModule({ label: 'Foundry attraction and all-pairs sphere contacts', code: hash + shaderSource });
  const bindings = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
  ] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindings] });
  const makePipeline = (entryPoint: string) => device.createComputePipelineAsync({
    label: 'Foundry ' + entryPoint, layout, compute: { module: shader, entryPoint },
  });
  const [initialize, attract, collide] = await Promise.all([
    makePipeline('initialize'), makePipeline('attract'), makePipeline('collide'),
  ]);
  const allocate = (label: string, extraUsage = 0) => device.createBuffer({
    label, size: maxFoundrySpheres * 32, usage: GPUBufferUsage.STORAGE | extraUsage,
  });
  const bodies = allocate('Foundry sphere positions and velocities', readableBodies ? GPUBufferUsage.COPY_SRC : 0);
  const predicted = allocate('Foundry attraction snapshot');
  const uniform = device.createBuffer({
    label: 'Foundry simulation parameters', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const group = device.createBindGroup({ layout: bindings, entries: [
    { binding: 0, resource: { buffer: uniform } },
    { binding: 1, resource: { buffer: bodies } },
    { binding: 2, resource: { buffer: predicted } },
  ] });
  const data = new Float32Array(8);
  const integers = new Uint32Array(data.buffer);

  return {
    bodies,
    update(count: number, center: V3, radius: number, radiusScale: number, maxSpeed: number, reset: boolean, paused: boolean) {
      if (paused && !reset) return;
      data.set(center); integers[3] = count;
      data.set([radius, radiusScale, maxSpeed], 4);
      device.queue.writeBuffer(uniform, 0, data);
      const encoder = device.createCommandEncoder({ label: 'Foundry simulation' });
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, group);
      const workgroups = Math.ceil(count / workgroupSize);
      if (reset) {
        pass.setPipeline(initialize);
        pass.dispatchWorkgroups(workgroups);
      }
      if (!paused) {
        pass.setPipeline(attract);
        pass.dispatchWorkgroups(workgroups);
        pass.setPipeline(collide);
        pass.dispatchWorkgroups(workgroups);
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      for (const buffer of [bodies, predicted, uniform]) buffer.destroy();
    },
  };
}
