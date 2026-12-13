import { createTerraParticleEmitter } from '../src/terra/particles/particle-emitter-config.ts';
import { createTerraParticleEmitterSimulation } from '../src/terra/particles/particle-gpu.ts';

const CAPACITY = 5;
const MAX_BATCH = 4;
const PARTICLE_BYTES = 48;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const FLOAT_TOLERANCE = 5e-5;

const CONFIG = {
  seed: 0xffff_ffff,
  shape: 'point',
  origin: [7, 8, 9],
  radius: 0,
  direction: [0, 0, 3],
  speed: { min: 2, max: 2 },
  lifetime: { min: 10, max: 10 },
};

export interface TerraParticleEmitterIntegrationBrowserReport {
  readonly status: 'passed';
  readonly capacity: number;
  readonly batches: readonly number[];
  readonly expectedEmissionIds: readonly number[];
  readonly setupReadbacks: 1;
  readonly runtimeReadbacks: 0;
  readonly queueSubmitsBeforeFinalReadback: number;
}

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function compareNear(actual: number, expected: number, label: string): void {
  check(Number.isFinite(actual), label + ' GPU result is not finite: ' + actual);
  check(Math.abs(actual - expected) <= FLOAT_TOLERANCE * Math.max(1, Math.abs(expected)),
    label + ' expected ' + expected + ', got ' + actual);
}

export async function runTerraParticleEmitterIntegrationBrowserTest(
  device: GPUDevice,
): Promise<TerraParticleEmitterIntegrationBrowserReport> {
  const simulation = await createTerraParticleEmitterSimulation(
    device,
    CAPACITY,
    0x1234_5678,
    CONFIG,
    MAX_BATCH,
  );
  const readback = device.createBuffer({
    label: 'integrated emitter particle final setup readback',
    size: CAPACITY * PARTICLE_BYTES,
    usage: COPY_DST | MAP_READ,
  });
  try {
    device.pushErrorScope('validation');
    simulation.stepWithEmitter(0, 3);
    simulation.stepWithEmitter(0.1, 1);
    simulation.stepWithEmitter(0, 2);

    const copyEncoder = device.createCommandEncoder({ label: 'copy integrated emitter result for final fixture validation' });
    simulation.copyState(copyEncoder, readback);
    device.queue.submit([copyEncoder.finish()]);
    const validationError = await device.popErrorScope();
    check(!validationError, validationError ? 'WebGPU validation error: ' + validationError.message : '');

    await readback.mapAsync(MAP_READ);
    const bytes = readback.getMappedRange();
    const view = new DataView(bytes);
    const emitter = createTerraParticleEmitter(CONFIG);
    const expectedIds = [5, 1, 2, 3, 4];
    for (let slot = 0; slot < CAPACITY; slot += 1) {
      const base = slot * PARTICLE_BYTES;
      const id = expectedIds[slot]!;
      const cpu = emitter.sample(id);
      const retainedInSecondBatch = id === 1 || id === 2;
      const expectedPosition = retainedInSecondBatch
        ? [cpu.position[0], cpu.position[1], cpu.position[2] + cpu.velocity[2] * 0.1]
        : cpu.position;
      compareNear(view.getFloat32(base, true), expectedPosition[0]!, 'slot ' + slot + ' position.x');
      compareNear(view.getFloat32(base + 4, true), expectedPosition[1]!, 'slot ' + slot + ' position.y');
      compareNear(view.getFloat32(base + 8, true), expectedPosition[2]!, 'slot ' + slot + ' position.z');
      compareNear(view.getFloat32(base + 16, true), cpu.velocity[0], 'slot ' + slot + ' velocity.x');
      compareNear(view.getFloat32(base + 20, true), cpu.velocity[1], 'slot ' + slot + ' velocity.y');
      compareNear(view.getFloat32(base + 24, true), cpu.velocity[2], 'slot ' + slot + ' velocity.z');
      compareNear(view.getFloat32(base + 32, true), retainedInSecondBatch ? 0.1 : 0, 'slot ' + slot + ' age');
      compareNear(view.getFloat32(base + 36, true), 10, 'slot ' + slot + ' lifetime');
      check(view.getUint32(base + 40, true) === 1, 'slot ' + slot + ' should be active');
      check(
        view.getUint32(base + 44, true) === id,
        'slot ' + slot + ' expected emissionId ' + id + ', got ' + view.getUint32(base + 44, true),
      );
    }
    readback.unmap();
    return {
      status: 'passed',
      capacity: CAPACITY,
      batches: [3, 1, 2],
      expectedEmissionIds: expectedIds,
      setupReadbacks: 1,
      runtimeReadbacks: 0,
      queueSubmitsBeforeFinalReadback: 3,
    };
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
    simulation.dispose();
  }
}
