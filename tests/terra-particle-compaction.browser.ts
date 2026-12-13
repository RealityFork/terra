import { createTerraParticleCompactor } from '../src/terra/particles/particle-compaction.ts';

const CAPACITY = 16;
const PARTICLE_BYTES = 48;
const STORAGE = 0x80;
const COPY_DST = 0x08;
const MAP_READ = 0x01;

export interface TerraParticleCompactionBrowserReport {
  readonly status: 'passed';
  readonly capacity: number;
  readonly fixtureCounts: readonly number[];
  readonly setupReadbacks: number;
  readonly runtimeReadbacks: 0;
}

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function readFixture(
  device: GPUDevice,
  state: GPUBuffer,
  compactor: Awaited<ReturnType<typeof createTerraParticleCompactor>>,
  activeSlots: readonly number[],
): Promise<void> {
  const fixture = new Uint8Array(CAPACITY * PARTICLE_BYTES);
  const view = new DataView(fixture.buffer);
  for (const slot of activeSlots) view.setUint32(slot * PARTICLE_BYTES + 40, 1, true);
  device.queue.writeBuffer(state, 0, fixture);
  compactor.compact();

  const indicesReadback = device.createBuffer({
    label: 'compacted particle slots setup readback',
    size: CAPACITY * 4,
    usage: COPY_DST | MAP_READ,
  });
  const argsReadback = device.createBuffer({
    label: 'particle indirect args setup readback',
    size: 16,
    usage: COPY_DST | MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'particle compaction fixture readback' });
    encoder.copyBufferToBuffer(compactor.compactedSlots, 0, indicesReadback, 0, CAPACITY * 4);
    encoder.copyBufferToBuffer(compactor.indirectArgsBuffer, 0, argsReadback, 0, 16);
    device.queue.submit([encoder.finish()]);
    await Promise.all([indicesReadback.mapAsync(MAP_READ), argsReadback.mapAsync(MAP_READ)]);
    const args = new Uint32Array(argsReadback.getMappedRange());
    check(args[0] === 6, `indirect vertexCount should be six, got ${args[0]}`);
    check(args[1] === activeSlots.length, `indirect instanceCount expected ${activeSlots.length}, got ${args[1]}`);
    check(args[2] === 0 && args[3] === 0, 'indirect firstVertex/firstInstance must be reset to zero');
    const indices = new Uint32Array(indicesReadback.getMappedRange(), 0, activeSlots.length);
    const actual = Array.from(indices).sort((a, b) => a - b);
    const expected = [...activeSlots].sort((a, b) => a - b);
    check(actual.length === expected.length && actual.every((value, i) => value === expected[i]),
      `compacted slot set mismatch: expected [${expected}], got [${actual}]`);
    indicesReadback.unmap();
    argsReadback.unmap();
  } finally {
    if (indicesReadback.mapState === 'mapped') indicesReadback.unmap();
    if (argsReadback.mapState === 'mapped') argsReadback.unmap();
    indicesReadback.destroy();
    argsReadback.destroy();
  }
}

export async function runTerraParticleCompactionBrowserTest(
  device: GPUDevice,
): Promise<TerraParticleCompactionBrowserReport> {
  const state = device.createBuffer({
    label: 'particle compaction 48-byte state fixture',
    size: CAPACITY * PARTICLE_BYTES,
    usage: STORAGE | COPY_DST,
  });
  const compactor = await createTerraParticleCompactor(device, state, CAPACITY);
  try {
    const fixtures: readonly (readonly number[])[] = [
      [],
      [1, 4, 9],
      Array.from({ length: CAPACITY }, (_, index) => index),
      [],
    ];
    for (const slots of fixtures) await readFixture(device, state, compactor, slots);
    return {
      status: 'passed',
      capacity: CAPACITY,
      fixtureCounts: fixtures.map((slots) => slots.length),
      setupReadbacks: fixtures.length,
      runtimeReadbacks: 0,
    };
  } finally {
    compactor.dispose();
    state.destroy();
  }
}
