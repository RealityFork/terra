import source from './step.wgsl?raw';

// One cell stores depth, horizontal momentum (x,z) and foam. All spatial
// derivatives in the solver and renderer use the same physical cell spacing.
export const columns = 224, rows = 112;
export const capacity = 6144;
const stepSeconds = 1 / 480;

function damBreak() {
  const state = new Float32Array(columns * rows * 4);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < columns; i++) {
      const z = j / (rows - 1) * 4.72 - 2.36;
      const x = i / (columns - 1) * 9.4 - 4.7;
      const dx = x + 1.15 - .52 * Math.cos(1.7 * z) + .09 * Math.sin(6 * z);
      const wave = Math.exp(-dx * dx * (dx > 0 ? 6 : .4));
      const swell = Math.exp(-((x - 3 + .28 * z) ** 2) * 1.9);
      const height = .68 + 1.06 * wave + .35 * swell + .038 * Math.sin(x * 5 + z * 4);
      state.set([height, (1.32 * wave - .61 * swell) * height, .26 * Math.sin(2 * z) * wave,
        wave ** 5 * .72], 4 * (i + j * columns));
    }
  }
  return state;
}

function markers() {
  // Three planes of vec4 per tracer pool for flow, spray position and velocity.
  const data = new Float32Array(3 * 4 * capacity);
  // Low discrepancy positions across the tank, at different relative depths.
  for (let i = 0; i < capacity; i++) {
    data.set([.5 + i * .754877666, .5 + i * .569840291, .5 + i * .438447187, 0].map(n => n % 1), i * 4);
  }
  return data;
}

export async function createSimulation(device: GPUDevice) {
  const module = device.createShaderModule({ label: 'Shallow water and flow tracers', code: source });
  const [water, advect] = await Promise.all(['integrate', 'trace'].map(entryPoint =>
    device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } })));
  const storage = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const initial = damBreak(), seeds = markers();
  const sources = [storage(initial.byteLength), storage(initial.byteLength)] as const;
  const tracers = storage(seeds.byteLength);
  const settings = new Float32Array(16);
  const config = device.createBuffer({ size: settings.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bindings = (pipe: GPUComputePipeline, third: (index: number) => GPUBuffer) =>
    sources.map((input, i) => device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [config, input, third(i)].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
  const steps = bindings(water!, i => sources[1 - i]!);
  const tracking = bindings(advect!, () => tracers);
  let index = 0, carry = 0, tick = 0;
  return {
    sources, tracers,
    get index() { return index; },
    reset() {
      index = 0;
      carry = tick = 0;
      device.queue.writeBuffer(sources[0], 0, initial);
      device.queue.writeBuffer(tracers, 0, seeds);
    },
    advance(dt: number, halfWidth: number, gravity: number, pulse: number, drive: number, stir: readonly number[]) {
      carry = Math.min(carry + dt, stepSeconds * 16);
      const n = Math.floor(carry / stepSeconds);
      if (!n) return 0;
      carry -= n * stepSeconds;
      settings.set([columns, rows, halfWidth, 2.36, stepSeconds, gravity, pulse, drive]);
      settings.set(stir, 8);
      settings[12] = n * stepSeconds;
      tick += n;
      settings[13] = tick;
      device.queue.writeBuffer(config, 0, settings);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass({ label: 'Tank fluxes and advection' });
      pass.setPipeline(water!);
      for (let i = 0; i < n; i++) {
        pass.setBindGroup(0, steps[index]!);
        pass.dispatchWorkgroups(Math.ceil(columns / 8), Math.ceil(rows / 8));
        index = 1 - index;
      }
      pass.setPipeline(advect!);
      pass.setBindGroup(0, tracking[index]!);
      pass.dispatchWorkgroups(Math.ceil(capacity / 64));
      pass.end();
      device.queue.submit([encoder.finish()]);
      return n * stepSeconds;
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => {});
      for (const buffer of [...sources, config, tracers]) buffer.destroy();
    },
  };
}
