import { createTerraParticleEmitter } from '../src/terra/particles/particle-emitter-config.ts';
import { createTerraParticleEmitterGpuSampler } from '../src/terra/particles/particle-emitter-gpu.ts';

const COPY_DST = 0x08;
const MAP_READ = 0x01;
const FLOAT_TOLERANCE = 5e-4;

interface Fixture {
  readonly name: string;
  readonly config: unknown;
  readonly firstEmissionId: number;
  readonly count: number;
}

export interface TerraParticleEmitterGpuBrowserReport {
  readonly status: 'passed';
  readonly fixtures: readonly { readonly name: string; readonly count: number; readonly maxAbsoluteError: number }[];
  readonly setupReadbacks: number;
  readonly runtimeReadbacks: 0;
  readonly tolerance: number;
}

const FIXTURES: readonly Fixture[] = [
  {
    name: 'point, normalized direction, ordinary IDs',
    config: {
      seed: 17, shape: 'point', origin: [1.25, -2.5, 0.75], radius: 0,
      direction: [0, 0, 7], speed: { min: 2, max: 8 }, lifetime: { min: 0.25, max: 4 },
    },
    firstEmissionId: 23,
    count: 37,
  },
  {
    name: 'sphere, nonzero volume, maximum seed',
    config: {
      seed: 0xffff_ffff, shape: 'sphere', origin: [-1, 2, 0.5], radius: 3.25,
      speed: { min: 0.5, max: 12 }, lifetime: { min: 0.1, max: 30 },
    },
    firstEmissionId: 100,
    count: 65,
  },
  {
    name: 'sphere, zero radius and zero speed span',
    config: {
      seed: 0, shape: 'sphere', origin: [3, -4, 5], radius: 0,
      speed: { min: 2, max: 2 }, lifetime: { min: 1, max: 1 },
    },
    firstEmissionId: 0xffff_fffc,
    count: 8,
  },
  {
    name: 'cone, zero angle at negative pole, wrapped IDs',
    config: {
      seed: 0, shape: 'cone', origin: [0.5, 1.5, -2], radius: 0,
      direction: [0, 0, -9], coneAngleRadians: 0,
      speed: { min: 1, max: 1 }, lifetime: { min: 0.5, max: 0.5 },
    },
    firstEmissionId: 0xffff_fffc,
    count: 8,
  },
  {
    name: 'cone, full angle at pole axis and disk spawn',
    config: {
      seed: 0xffff_ffff, shape: 'cone', origin: [-2, 0.25, 1], radius: 2,
      direction: [0, 0, 1], coneAngleRadians: Math.PI,
      speed: { min: 1, max: 6 }, lifetime: { min: 0.01, max: 9 },
    },
    firstEmissionId: 0xffff_fff8,
    count: 16,
  },
];

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function near(actual: number, expected: number, label: string, maxError: { value: number }): void {
  check(Number.isFinite(actual), label + ' GPU value is not finite: ' + actual);
  check(Number.isFinite(expected), label + ' CPU value is not finite: ' + expected);
  const error = Math.abs(actual - expected);
  maxError.value = Math.max(maxError.value, error);
  const allowed = FLOAT_TOLERANCE * Math.max(1, Math.abs(expected));
  check(error <= allowed, label + ' differs: CPU=' + expected + ', GPU=' + actual + ', error=' + error + ', tolerance=' + allowed);
}

async function runFixture(device: GPUDevice, fixture: Fixture): Promise<number> {
  const emitter = createTerraParticleEmitter(fixture.config);
  const sampler = await createTerraParticleEmitterGpuSampler(
    device,
    fixture.config,
    fixture.firstEmissionId,
    fixture.count,
  );
  const byteLength = fixture.count * 48;
  let readback: GPUBuffer | undefined;
  try {
    readback = device.createBuffer({
      label: 'emitter CPU/GPU setup-only sample readback',
      size: byteLength,
      usage: COPY_DST | MAP_READ,
    });
    sampler.dispatch();
    const encoder = device.createCommandEncoder({ label: 'emitter sample fixture setup readback' });
    encoder.copyBufferToBuffer(sampler.sampleBuffer, 0, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(MAP_READ);
    const bytes = readback.getMappedRange();
    const view = new DataView(bytes);
    const maxError = { value: 0 };
    for (let index = 0; index < fixture.count; index += 1) {
      const expectedId = (fixture.firstEmissionId + index) >>> 0;
      const cpu = emitter.sample(expectedId);
      const base = index * 48;
      near(view.getFloat32(base, true), cpu.position[0], fixture.name + ' position.x[' + index + ']', maxError);
      near(view.getFloat32(base + 4, true), cpu.position[1], fixture.name + ' position.y[' + index + ']', maxError);
      near(view.getFloat32(base + 8, true), cpu.position[2], fixture.name + ' position.z[' + index + ']', maxError);
      near(view.getFloat32(base + 16, true), cpu.velocity[0], fixture.name + ' velocity.x[' + index + ']', maxError);
      near(view.getFloat32(base + 20, true), cpu.velocity[1], fixture.name + ' velocity.y[' + index + ']', maxError);
      near(view.getFloat32(base + 24, true), cpu.velocity[2], fixture.name + ' velocity.z[' + index + ']', maxError);
      near(view.getFloat32(base + 32, true), cpu.speed, fixture.name + ' speed[' + index + ']', maxError);
      near(view.getFloat32(base + 36, true), cpu.lifetime, fixture.name + ' lifetime[' + index + ']', maxError);
      check(
        view.getUint32(base + 40, true) === expectedId,
        fixture.name + ' emissionId[' + index + '] expected ' + expectedId + ', got ' + view.getUint32(base + 40, true),
      );
    }
    readback.unmap();
    return maxError.value;
  } finally {
    if (readback?.mapState === 'mapped') readback.unmap();
    readback?.destroy();
    sampler.dispose();
  }
}

export async function runTerraParticleEmitterGpuBrowserTest(
  device: GPUDevice,
): Promise<TerraParticleEmitterGpuBrowserReport> {
  const results: { name: string; count: number; maxAbsoluteError: number }[] = [];
  for (const fixture of FIXTURES) {
    results.push({
      name: fixture.name,
      count: fixture.count,
      maxAbsoluteError: await runFixture(device, fixture),
    });
  }
  return {
    status: 'passed',
    fixtures: results,
    setupReadbacks: results.length,
    runtimeReadbacks: 0,
    tolerance: FLOAT_TOLERANCE,
  };
}
