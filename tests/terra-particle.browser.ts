import { createTerraParticleSimulation, type TerraParticle } from '../src/terra/particles/particle-gpu.ts';

function hash32(input: number): number {
  let x = input >>> 0; x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0; x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0; return (x ^ (x >>> 16)) >>> 0;
}
function random01(seed: number, id: number, lane: number): number {
  return (hash32((seed ^ hash32((id + Math.imul(lane, 0x9e3779b9)) >>> 0)) >>> 0) >>> 8) / 16777216;
}
function spawn(seed: number, id: number): TerraParticle {
  const r = (lane: number) => random01(seed, id, lane);
  return {
    position: [Math.fround(r(0) * 2 - 1), Math.fround(r(1) * 2 - 1), Math.fround(r(2) * 2 - 1)],
    velocity: [Math.fround(r(3) * 2 - 1), Math.fround(r(4) * 2 + 0.25), Math.fround(r(5) * 2 - 1)],
    age: 0, lifetime: Math.fround(0.25 + r(6) * 1.5), active: true, emissionId: id >>> 0,
  };
}
function oracleStep(state: TerraParticle[], dt0: number, count: number, seed: number, cursor: number, sequence: number): void {
  const dt = Math.fround(dt0);
  for (let i = 0; i < state.length; i++) {
    let p = state[i]!;
    if (p.active) {
      const age = Math.fround(p.age + dt);
      if (age >= p.lifetime) p = { ...p, age, active: false };
      else p = {
        ...p, age,
        position: [
          Math.fround(p.position[0] + Math.fround(p.velocity[0] * dt)),
          Math.fround(p.position[1] + Math.fround(p.velocity[1] * dt)),
          Math.fround(p.position[2] + Math.fround(p.velocity[2] * dt)),
        ],
      };
    }
    for (let j = 0; j < count; j++) if ((cursor + j) % state.length === i) p = spawn(seed, (sequence + j) >>> 0);
    state[i] = p;
  }
}
function compare(actual: TerraParticle[], expected: TerraParticle[], step: number): void {
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i]!, e = expected[i]!;
    const av = [...a.position, ...a.velocity, a.age, a.lifetime];
    const ev = [...e.position, ...e.velocity, e.age, e.lifetime];
    for (let k = 0; k < av.length; k++) {
      if (!Number.isFinite(av[k]!) || Math.abs(av[k]! - ev[k]!) > 3e-5) {
        throw new Error(`step ${step}, particle ${i}, float ${k}: GPU ${av[k]}, CPU ${ev[k]}`);
      }
    }
    if (a.active !== e.active || a.emissionId !== e.emissionId) throw new Error(`step ${step}, particle ${i}: flags/id differ`);
  }
}
function decode(buffer: ArrayBuffer, capacity: number): TerraParticle[] {
  const view = new DataView(buffer), particles: TerraParticle[] = [];
  for (let i = 0; i < capacity; i++) {
    const o = i * 48;
    particles.push({
      position: [view.getFloat32(o, true), view.getFloat32(o + 4, true), view.getFloat32(o + 8, true)],
      velocity: [view.getFloat32(o + 16, true), view.getFloat32(o + 20, true), view.getFloat32(o + 24, true)],
      age: view.getFloat32(o + 32, true), lifetime: view.getFloat32(o + 36, true),
      active: view.getUint32(o + 40, true) !== 0, emissionId: view.getUint32(o + 44, true),
    });
  }
  return particles;
}

export async function runTerraParticleGpuReadback(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice();
  const capacity = 7, seed = 0x1234abcd;
  const sim = await createTerraParticleSimulation(device, capacity, seed);
  const stage = device.createBuffer({ size: capacity * 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const oracle: TerraParticle[] = Array.from({ length: capacity }, () => ({
    position: [0, 0, 0], velocity: [0, 0, 0], age: 0, lifetime: 0, active: false, emissionId: 0,
  }));
  const steps: Array<[number, number]> = [[0.1, 7], [0.2, 3], [0.25, 0], [0.25, 7], [0.25, 0], [0.25, 0], [0.25, 0], [0.25, 0], [0.25, 0]];
  let cursor = 0, sequence = 0, sawDead = false, sawReuse = false;
  try {
    for (let s = 0; s < steps.length; s++) {
      const [dt, count] = steps[s]!;
      const oldIds = oracle.map((p) => p.emissionId);
      oracleStep(oracle, dt, count, seed, cursor, sequence);
      device.pushErrorScope('validation');
      sim.step(dt, count);
      cursor = (cursor + count) % capacity; sequence = (sequence + count) >>> 0;
      const encoder = device.createCommandEncoder();
      sim.copyState(encoder, stage); device.queue.submit([encoder.finish()]);
      const validationError = await device.popErrorScope();
      if (validationError) {
        throw new Error(`step ${s} WebGPU validation error: ${validationError.message}`);
      }
      await stage.mapAsync(GPUMapMode.READ);
      const actual = decode(stage.getMappedRange().slice(0), capacity);
      stage.unmap();
      compare(actual, oracle, s);
      sawDead ||= actual.some((p) => !p.active);
      sawReuse ||= actual.some((p, i) => p.active && p.emissionId !== oldIds[i]);
    }
    if (!sawDead || !sawReuse) throw new Error('scenario did not cover both particle death and slot reuse');
    sim.dispose();
    let disposedGuard = false;
    try { sim.step(0, 0); } catch { disposedGuard = true; }
    if (!disposedGuard) throw new Error('disposed simulation accepted a step');
    return `PASS: seeded GPU compute/readback matches independent CPU oracle over ${steps.length} steps; exercised deterministic emission, bounded capacity ${capacity}, movement, lifetime death, ring-slot reuse and disposed-resource guard.`;
  } finally { if (stage.mapState === 'mapped') stage.unmap(); stage.destroy(); sim.dispose(); device.destroy(); }
}
