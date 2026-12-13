import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleEmitter,
  TerraParticleEmitterConfigError,
  validateTerraParticleEmitterConfig,
} from '../src/terra/particles/particle-emitter-config.ts';

const pointConfig = {
  seed: 17,
  shape: 'point',
  origin: [1, 2, -3],
  radius: 0,
  direction: [0, 0, 5],
  speed: { min: 2, max: 4 },
  lifetime: { min: 1, max: 2 },
};

function magnitude(vector: readonly number[]): number {
  return Math.hypot(vector[0]!, vector[1]!, vector[2]!);
}

test('point emitter samples are reproducible by seed and emission id with bounded speed/lifetime', () => {
  const emitter = createTerraParticleEmitter(pointConfig);
  const a = emitter.sample(12);
  const b = emitter.sample(12);
  const differentEmission = emitter.sample(13);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, differentEmission);
  assert.equal(a.emissionId, 12);
  assert.deepEqual(a.position, [1, 2, -3]);
  assert.ok(Math.abs(a.velocity[0]) < 1e-12 && Math.abs(a.velocity[1]) < 1e-12);
  assert.ok(a.velocity[2] >= 2 && a.velocity[2] <= 4);
  assert.ok(a.speed >= 2 && a.speed <= 4);
  assert.ok(a.lifetime >= 1 && a.lifetime <= 2);
  assert.ok(Math.abs(magnitude(a.velocity) - a.speed) < 1e-10);
  assert.equal(Object.isFrozen(a), true);
  assert.equal(Object.isFrozen(a.position), true);
});

test('sphere samples stay inside the bounded sphere and move radially outward', () => {
  const emitter = createTerraParticleEmitter({
    seed: 0x12345678,
    shape: 'sphere',
    origin: [10, -4, 2],
    radius: 3.5,
    speed: { min: 5, max: 5 },
    lifetime: { min: 0.5, max: 0.5 },
  });
  for (let id = 0; id < 128; id += 1) {
    const sample = emitter.sample(id);
    const offset = [
      sample.position[0] - 10,
      sample.position[1] + 4,
      sample.position[2] - 2,
    ];
    const distance = magnitude(offset);
    assert.ok(distance <= 3.5 + 1e-10);
    assert.ok(Math.abs(sample.speed - 5) < 1e-10);
    assert.equal(sample.lifetime, 0.5);
    if (distance > 1e-9) {
      const alignment = (offset[0]! * sample.velocity[0]
        + offset[1]! * sample.velocity[1]
        + offset[2]! * sample.velocity[2]) / (distance * sample.speed);
      assert.ok(alignment > 1 - 1e-10, 'sphere velocity points away from emitter origin');
    }
  }
});

test('cone samples stay within the spawn disk and velocity cone around configured axis', () => {
  const halfAngle = 0.35;
  const emitter = createTerraParticleEmitter({
    seed: 99,
    shape: 'cone',
    origin: [-2, 1, 4],
    radius: 2,
    direction: [0, 3, 0],
    coneAngleRadians: halfAngle,
    speed: { min: 0, max: 12 },
    lifetime: { min: 0.1, max: 8 },
  });
  for (let id = 0; id < 128; id += 1) {
    const sample = emitter.sample(id);
    const offset = [
      sample.position[0] + 2,
      sample.position[1] - 1,
      sample.position[2] - 4,
    ];
    const diskRadius = Math.hypot(offset[0]!, offset[2]!);
    assert.ok(diskRadius <= 2 + 1e-10);
    assert.ok(Math.abs(offset[1]!) < 1e-10, 'spawn position lies in disk perpendicular to axis');
    assert.ok(sample.speed >= 0 && sample.speed <= 12);
    assert.ok(sample.lifetime >= 0.1 && sample.lifetime <= 8);
    const cosine = sample.velocity[1] / Math.max(sample.speed, 1e-12);
    assert.ok(cosine >= Math.cos(halfAngle) - 1e-10, 'velocity lies inside configured cone');
  }
});

test('config validation rejects unsafe seeds, ranges, radii, directions and cone angles', () => {
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, seed: -1 }), TerraParticleEmitterConfigError);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, seed: 1.5 }), /unsigned 32-bit integer/);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, origin: [0, NaN, 0] }), /finite/);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, radius: 0.1 }), /radius must be exactly zero/);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, direction: [0, 0, 0] }), /non-zero/);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, direction: [0, 0, 1_000_001] }), /finite and in/);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, speed: { min: 5, max: 4 } }), /min must be <=/);
  assert.throws(() => validateTerraParticleEmitterConfig({ ...pointConfig, lifetime: { min: 0, max: 1 } }), /lifetime.min/);
  assert.throws(() => validateTerraParticleEmitterConfig({
    ...pointConfig,
    shape: 'sphere',
    radius: 1_001,
    direction: undefined,
  }), /radius/);
  assert.throws(() => validateTerraParticleEmitterConfig({
    seed: 1,
    shape: 'cone',
    origin: [0, 0, 0],
    radius: 1,
    direction: [0, 0, 0],
    coneAngleRadians: Math.PI / 4,
    speed: { min: 1, max: 2 },
    lifetime: { min: 1, max: 2 },
  }), /non-zero/);
  assert.throws(() => validateTerraParticleEmitterConfig({
    seed: 1,
    shape: 'cone',
    origin: [0, 0, 0],
    radius: 1,
    direction: [0, 1, 0],
    coneAngleRadians: Math.PI + 0.01,
    speed: { min: 1, max: 2 },
    lifetime: { min: 1, max: 2 },
  }), /coneAngleRadians/);
  assert.throws(() => createTerraParticleEmitter(pointConfig).sample(0x1_0000_0000), /emissionId/);
});

test('validation snapshots caller data and normalizes configured direction', () => {
  const mutableOrigin = [3, 2, 1];
  const config = validateTerraParticleEmitterConfig({ ...pointConfig, origin: mutableOrigin });
  mutableOrigin[0] = 90;
  assert.deepEqual(config.origin, [3, 2, 1]);
  if (config.shape !== 'point') throw new Error('expected point config');
  assert.deepEqual(config.direction, [0, 0, 1]);
  assert.equal(Object.isFrozen(config), true);
});

test('zero-radius sphere and cone endpoints stay finite at pole axes and extreme seeds', () => {
  for (const seed of [0, 0xffff_ffff]) {
    const sphere = createTerraParticleEmitter({
      seed,
      shape: 'sphere',
      origin: [2, -3, 4],
      radius: 0,
      speed: { min: 1, max: 1 },
      lifetime: { min: 1, max: 1 },
    });
    const zeroCone = createTerraParticleEmitter({
      seed,
      shape: 'cone',
      origin: [2, -3, 4],
      radius: 0,
      direction: [0, 0, -1],
      coneAngleRadians: 0,
      speed: { min: 2, max: 2 },
      lifetime: { min: 1, max: 1 },
    });
    for (const id of [0, 1, 0xffff_fffe, 0xffff_ffff]) {
      const sphereSample = sphere.sample(id);
      const coneSample = zeroCone.sample(id);
      assert.deepEqual(sphereSample.position, [2, -3, 4]);
      assert.ok([...sphereSample.position, ...sphereSample.velocity].every(Number.isFinite));
      assert.deepEqual(coneSample.position, [2, -3, 4]);
      assert.deepEqual(coneSample.velocity, [0, 0, -2]);
      assert.ok([...coneSample.position, ...coneSample.velocity].every(Number.isFinite));
    }
  }
});

test('10k full-angle cone samples are uniform on sphere and disk despite pole axis', () => {
  const count = 10_000;
  const emitter = createTerraParticleEmitter({
    seed: 0xffff_ffff,
    shape: 'cone',
    origin: [0, 0, 0],
    radius: 1,
    direction: [0, 0, -1],
    coneAngleRadians: Math.PI,
    speed: { min: 1, max: 1 },
    lifetime: { min: 1, max: 1 },
  });
  const directionBins = Array.from({ length: 10 }, () => 0);
  let meanAxisDot = 0;
  let meanAxisDotSquared = 0;
  let meanDiskRadiusSquared = 0;
  let meanPositionX = 0;
  let meanPositionY = 0;
  for (let id = 0; id < count; id += 1) {
    const sample = emitter.sample(id);
    const axisDot = -sample.velocity[2];
    assert.ok([...sample.position, ...sample.velocity].every(Number.isFinite));
    assert.ok(axisDot >= -1 - 1e-12 && axisDot <= 1 + 1e-12);
    directionBins[Math.min(9, Math.floor((axisDot + 1) * 5))]! += 1;
    meanAxisDot += axisDot;
    meanAxisDotSquared += axisDot * axisDot;
    meanDiskRadiusSquared += sample.position[0] ** 2 + sample.position[1] ** 2;
    meanPositionX += sample.position[0];
    meanPositionY += sample.position[1];
  }
  meanAxisDot /= count;
  meanAxisDotSquared /= count;
  meanDiskRadiusSquared /= count;
  meanPositionX /= count;
  meanPositionY /= count;
  assert.ok(Math.abs(meanAxisDot) < 0.03, `sphere direction mean should be near 0, got ${meanAxisDot}`);
  assert.ok(Math.abs(meanAxisDotSquared - 1 / 3) < 0.02, `sphere E[z²] should be near 1/3, got ${meanAxisDotSquared}`);
  assert.ok(Math.abs(meanDiskRadiusSquared - 0.5) < 0.02, `uniform disk E[r²] should be near 1/2, got ${meanDiskRadiusSquared}`);
  assert.ok(Math.abs(meanPositionX) < 0.03 && Math.abs(meanPositionY) < 0.03);
  assert.ok(directionBins.every((bin) => bin >= 850 && bin <= 1_150), `unexpected full-angle direction bins ${directionBins}`);
});

test('10k narrow cone samples are uniform in solid angle around a pole direction', () => {
  const count = 10_000;
  const angle = 0.55;
  const emitter = createTerraParticleEmitter({
    seed: 0,
    shape: 'cone',
    origin: [0, 0, 0],
    radius: 0,
    direction: [0, 0, 1],
    coneAngleRadians: angle,
    speed: { min: 1, max: 1 },
    lifetime: { min: 1, max: 1 },
  });
  const bins = Array.from({ length: 10 }, () => 0);
  let meanTransformedCosine = 0;
  for (let id = 0; id < count; id += 1) {
    const sample = emitter.sample(id);
    const axisCosine = sample.velocity[2];
    const unitInterval = (1 - axisCosine) / (1 - Math.cos(angle));
    assert.ok(Number.isFinite(unitInterval));
    assert.ok(unitInterval >= -1e-10 && unitInterval <= 1 + 1e-10);
    bins[Math.min(9, Math.floor(unitInterval * 10))]! += 1;
    meanTransformedCosine += unitInterval;
  }
  meanTransformedCosine /= count;
  assert.ok(Math.abs(meanTransformedCosine - 0.5) < 0.02, `uniform cone cosine mean expected 0.5, got ${meanTransformedCosine}`);
  assert.ok(bins.every((bin) => bin >= 850 && bin <= 1_150), `unexpected narrow cone bins ${bins}`);
});
