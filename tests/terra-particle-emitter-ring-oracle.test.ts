import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleEmitter,
  type TerraParticleEmitterConfig,
  type TerraParticleSpawnSample,
} from '../src/terra/particles/particle-emitter-config.ts';
import { terraParticleSpawnOrdinal } from '../src/terra/particles/particle-gpu.ts';

interface OracleParticle {
  readonly sample: TerraParticleSpawnSample;
  position: [number, number, number];
  age: number;
  readonly createdBatch: number;
}

interface Scenario {
  readonly ids: readonly number[];
  readonly slots: readonly (OracleParticle | undefined)[];
}

const CAPACITY = 5;
const CONFIG: TerraParticleEmitterConfig = {
  seed: 0xffff_ffff,
  shape: 'point',
  origin: [7, 8, 9],
  radius: 0,
  direction: [0, 0, 1],
  speed: { min: 2, max: 2 },
  lifetime: { min: 10, max: 10 },
};

function simulateRingBatches(counts: readonly number[], dts: readonly number[]): Scenario {
  assert.equal(counts.length, dts.length);
  const emitter = createTerraParticleEmitter(CONFIG);
  const slots: Array<OracleParticle | undefined> = Array.from({ length: CAPACITY }, () => undefined);
  let cursor = 0;
  let sequence = 0;

  for (let batch = 0; batch < counts.length; batch += 1) {
    const spawnCount = counts[batch]!;
    const dt = Math.fround(dts[batch]!);
    assert.ok(Number.isInteger(spawnCount) && spawnCount >= 0 && spawnCount <= CAPACITY);

    // Match simulation order: update existing active slots before overwriting this batch.
    for (const particle of slots) {
      if (!particle) continue;
      particle.age = Math.fround(particle.age + dt);
      if (particle.age < particle.sample.lifetime) {
        particle.position = [
          Math.fround(particle.position[0] + Math.fround(particle.sample.velocity[0] * dt)),
          Math.fround(particle.position[1] + Math.fround(particle.sample.velocity[1] * dt)),
          Math.fround(particle.position[2] + Math.fround(particle.sample.velocity[2] * dt)),
        ];
      }
    }

    for (let ordinal = 0; ordinal < spawnCount; ordinal += 1) {
      const slot = (cursor + ordinal) % CAPACITY;
      const emissionId = (sequence + ordinal) >>> 0;
      const sample = emitter.sample(emissionId);
      slots[slot] = {
        sample,
        position: [...sample.position],
        age: 0,
        createdBatch: batch,
      };

      // Cross-check the forward slot loop against the O(1) compute-shader formula.
      assert.equal(terraParticleSpawnOrdinal(slot, CAPACITY, cursor, spawnCount), ordinal);
    }
    cursor = (cursor + spawnCount) % CAPACITY;
    sequence = (sequence + spawnCount) >>> 0;
  }

  return {
    ids: slots.map((particle) => particle?.sample.emissionId ?? -1),
    slots,
  };
}

function assertPositionClose(actual: number, expected: number, message: string): void {
  assert.ok(Number.isFinite(actual), message + ': result must be finite');
  assert.ok(Math.abs(actual - expected) < 1e-5, message + ': expected ' + expected + ', got ' + actual);
}

test('CPU ring oracle distinguishes retained slots from replacement for batches 3/1/2', () => {
  const result = simulateRingBatches([3, 1, 2], [0, 0.1, 0]);
  assert.deepEqual(result.ids, [5, 1, 2, 3, 4]);

  const retainedOne = result.slots[1]!;
  const retainedTwo = result.slots[2]!;
  assert.equal(retainedOne.createdBatch, 0);
  assert.equal(retainedTwo.createdBatch, 0);
  assert.equal(retainedOne.age, Math.fround(0.1));
  assert.equal(retainedTwo.age, Math.fround(0.1));
  assertPositionClose(retainedOne.position[2], 9.2, 'retained slot 1 must move during the second batch');
  assertPositionClose(retainedTwo.position[2], 9.2, 'retained slot 2 must move during the second batch');

  for (const slot of [0, 3, 4]) {
    const particle = result.slots[slot]!;
    assert.equal(particle.createdBatch, slot === 3 ? 1 : 2);
    assert.equal(particle.age, 0);
    assert.deepEqual(particle.position, CONFIG.origin);
  }
});

test('CPU ring oracle marks slot 1 replaced for batches 3/4/2 instead of treating it as retained', () => {
  const result = simulateRingBatches([3, 4, 2], [0, 0.1, 0]);
  assert.deepEqual(result.ids, [5, 6, 7, 8, 4]);

  const slotOne = result.slots[1]!;
  assert.equal(slotOne.createdBatch, 1);
  assert.equal(slotOne.age, 0);
  assert.deepEqual(slotOne.position, CONFIG.origin);

  const slotFour = result.slots[4]!;
  assert.equal(slotFour.createdBatch, 1);
  assert.equal(slotFour.sample.emissionId, 4);
  assert.equal(slotFour.age, 0);
});
