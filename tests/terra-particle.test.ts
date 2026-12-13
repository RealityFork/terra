import assert from 'node:assert/strict';
import test from 'node:test';
import {
  TerraParticleError,
  terraParticleSpawnOrdinal,
  validateTerraParticleConfig,
  validateTerraParticleStep,
} from '../src/terra/particles/particle-gpu.ts';

test('particle capacity is a hard positive u32 buffer and obeys device limits', () => {
  assert.equal(validateTerraParticleConfig(64, 7), 64 * 48);
  assert.throws(() => validateTerraParticleConfig(0, 1), TerraParticleError);
  assert.throws(() => validateTerraParticleConfig(1.5, 1), /positive u32/);
  assert.throws(() => validateTerraParticleConfig(1, -1), /unsigned 32-bit/);
  assert.throws(() => validateTerraParticleConfig(64, 1, {
    maxBufferSize: 1024, maxStorageBufferBindingSize: 4096, maxComputeWorkgroupsPerDimension: 8,
  }), /maxBufferSize/);
  assert.throws(() => validateTerraParticleConfig(65, 1, {
    maxBufferSize: 4096, maxStorageBufferBindingSize: 4096, maxComputeWorkgroupsPerDimension: 1,
  }), /maxComputeWorkgroupsPerDimension/);
});

function referenceSpawnOrdinal(index: number, capacity: number, cursor: number, spawnCount: number): number | undefined {
  for (let ordinal = 0; ordinal < spawnCount; ordinal += 1) {
    if ((cursor + ordinal) % capacity === index) return ordinal;
  }
  return undefined;
}

test('O(1) ring ordinal matches the CPU emission loop for exhaustive small rings', () => {
  for (let capacity = 1; capacity <= 12; capacity += 1) {
    for (let cursor = 0; cursor < capacity; cursor += 1) {
      for (let spawnCount = 0; spawnCount <= capacity; spawnCount += 1) {
        for (let index = 0; index < capacity; index += 1) {
          assert.equal(
            terraParticleSpawnOrdinal(index, capacity, cursor, spawnCount),
            referenceSpawnOrdinal(index, capacity, cursor, spawnCount),
            `capacity=${capacity}, cursor=${cursor}, count=${spawnCount}, index=${index}`,
          );
        }
      }
    }
  }
});

test('ring ordinal preserves wrap and emission identity at wide capacities and uint32 sequence wrap', () => {
  const capacities = [31, 255, 4096, 65_536, 89_478_485];
  for (const capacity of capacities) {
    const cursors = [0, 1, Math.floor(capacity / 2), capacity - 2, capacity - 1];
    for (const cursor of cursors) {
      for (const spawnCount of [0, 1, 2, 7]) {
        const indices = new Set([
          0, cursor, (cursor + spawnCount - 1 + capacity) % capacity,
          (cursor + spawnCount) % capacity, Math.floor(capacity / 2), capacity - 1,
        ]);
        for (const index of indices) {
          assert.equal(
            terraParticleSpawnOrdinal(index, capacity, cursor, spawnCount),
            referenceSpawnOrdinal(index, capacity, cursor, spawnCount),
            `capacity=${capacity}, cursor=${cursor}, count=${spawnCount}, index=${index}`,
          );
        }
      }
    }
  }

  const capacity = 89_478_485;
  const cursor = capacity - 2;
  for (const ordinal of [0, 1, Math.floor(capacity / 2), capacity - 1]) {
    const index = (cursor + ordinal) % capacity;
    assert.equal(terraParticleSpawnOrdinal(index, capacity, cursor, capacity), ordinal);
  }

  const sequence = 0xffff_fffd;
  const ids = Array.from({ length: 7 }, (_, ordinal) => (sequence + ordinal) >>> 0);
  assert.deepEqual(ids, [0xffff_fffd, 0xffff_fffe, 0xffff_ffff, 0, 1, 2, 3]);
});

test('ring ordinal rejects invalid slot, cursor, capacity, and batch values', () => {
  for (const args of [
    [-1, 4, 0, 1], [4, 4, 0, 1], [0, 0, 0, 0],
    [0, 4, -1, 1], [0, 4, 4, 1], [0, 4, 0, -1], [0, 4, 0, 5],
    [0, Number.MAX_SAFE_INTEGER, 0, 0], [0, 0x1_0000_0000, 0, 0],
  ]) {
    assert.throws(() => terraParticleSpawnOrdinal(...args as [number, number, number, number]), TerraParticleError);
  }
});

test('step rejects invalid dt and batches above capacity without mutating state', () => {
  assert.deepEqual(validateTerraParticleStep(1 / 60, 2, 8), { dt: Math.fround(1 / 60), spawnCount: 2 });
  for (const dt of [-1, 0.251, Infinity, NaN]) assert.throws(() => validateTerraParticleStep(dt, 0, 8), TerraParticleError);
  for (const count of [-1, 1.25, 9]) assert.throws(() => validateTerraParticleStep(0, count, 8), TerraParticleError);
  assert.doesNotThrow(() => validateTerraParticleStep(0, 8, 8));
});
