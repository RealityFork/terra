import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { createApp } from '../src/terra/runtime/index.ts';
import { createTerraStaticCollision } from '../src/terra/modules/capsule-collision.ts';
import { createTerraCharacterController, createTerraCharacterModule } from '../src/terra/modules/character.ts';
import { createTerraWorldCollision, encodeTerraWorldCollisionMesh } from '../src/terra/modules/world-collision.ts';
import { createWorldStreamingModule, type WorldTileProvider } from '../src/terra/modules/world.ts';
import { parseTerraWorldPackCatalog } from '../src/terra/world/world-pack.ts';
import type { TerraWorldPoint } from '../src/terra/world/world-streaming-hierarchy.ts';

const dt = 1 / 60;
const idle = { movement: [0, 0] } as const;
const east = { movement: [1, 0] } as const;

function plane(x0: number, x1: number, z0: number, z1: number, y0 = 0, y1 = y0): readonly TerraWorldPoint[] {
  return [[x0,y0,z0], [x1,y1,z0], [x1,y1,z1], [x0,y0,z1]];
}

function wall(x: number, y0: number, y1: number): readonly TerraWorldPoint[] {
  return [[x,y0,-10], [x,y0,10], [x,y1,10], [x,y1,-10]];
}

function mesh(...faces: readonly (readonly TerraWorldPoint[])[]) {
  return {
    vertices: new Float32Array(faces.flatMap(face => face.flat())),
    indices: new Uint32Array(faces.flatMap((_, i) => [0, 1, 2, 0, 2, 3].map(index => i * 4 + index))),
  };
}

function scene(...faces: readonly (readonly TerraWorldPoint[])[]) {
  const { vertices, indices } = mesh(...faces);
  return createTerraStaticCollision(vertices, indices);
}

function near(actual: number, expected: number, tolerance = .01) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected} by more than ${tolerance}`);
}

test('capsule sweeps hit thin faces and rounded edge/vertex contacts without tunnelling', () => {
  const collision = scene(wall(0, 0, 4));
  const hit = collision.sweepCapsule({ feet: [-10, 0, 0], delta: [30, 0, 0], radius: .25, height: 1.8 }).hit!;
  near(hit.fraction, 9.75 / 30, 1e-6);
  near(hit.normal[0], -1, 1e-6);
  assert.equal(collision.sweepCapsule({ feet: [-.25, 1, 0], delta: [0, 0, 12], radius: .25, height: .5 }).hit, undefined);

  const triangle = createTerraStaticCollision([0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 2]);
  const vertex = triangle.sweepCapsule({ feet: [-.15, 1, -.15], delta: [0, -3, 0], radius: .25, height: .5 }).hit!;
  near(vertex.point[0], 0, 1e-6);
  near(vertex.point[2], 0, 1e-6);
  near(vertex.normal[0], -.6, 1e-5);
  near(vertex.normal[2], -.6, 1e-5);
  assert.ok(vertex.normal[1] > 0);
});

test('character slides along a wall, stops at a corner and stays grounded across mesh diagonals', () => {
  const collision = scene(plane(-10, 10, -10, 10), wall(2, 0, 3),
    [[-10, 0, 3], [10, 0, 3], [10, 3, 3], [-10, 3, 3]]);
  const controller = createTerraCharacterController({ collision, feet: [0, 0, 0] });
  controller.step(dt, idle);
  for (let i = 0; i < 44; i++) controller.step(dt, { movement: [1, .7] });
  near(controller.state.feet[0], 2 - .32);
  assert.ok(controller.state.feet[2] > 1.95);
  for (let i = 0; i < 60; i++) controller.step(dt, { movement: [1, 1] });
  near(controller.state.feet[0], 2 - .32);
  near(controller.state.feet[2], 3 - .32);
  near(controller.state.feet[1], 0);
  assert.equal(controller.state.grounded, true);
});

test('character jumps, hits a low ceiling and lands without a second jump', () => {
  for (const ceiling of [2.05, 10]) {
    const controller = createTerraCharacterController({
      collision: scene(plane(-5, 5, -5, 5), plane(-5, 5, -5, 5, ceiling)), feet: [0, 0, 0],
    });
    if (ceiling > 3) assert.equal(controller.step(dt, idle).grounded, true);
    let apex = controller.step(dt, { ...idle, jump: true }).feet[1];
    assert.ok(apex > 0);
    assert.equal(controller.state.grounded, false);
    for (let i = 0; i < 70; i++) {
      const state = controller.step(dt, i === 2 ? { ...idle, jump: true } : idle);
      apex = Math.max(apex, state.feet[1]);
    }
    near(apex, ceiling === 2.05 ? .25 : .736, .02);
    near(controller.state.feet[1], 0);
    assert.equal(controller.state.grounded, true);
    assert.equal(controller.state.verticalVelocity, 0);
  }
});

test('walkable stairs and slopes raise the capsule, while high steps and steep ramps block it', () => {
  for (const [rise, walkSpeed] of [[.22, 5], [.22, .65], [.55, 5]] as const) {
    const controller = createTerraCharacterController({
      collision: scene(plane(-6, 6, -4, 4), wall(0, 0, rise), plane(0, 4, -4, 4, rise)),
      feet: [-.7, 0, 0], walkSpeed,
    });
    for (let i = 0; i < 180; i++) controller.step(dt, east);
    if (rise < .3) assert.ok(controller.state.feet[0] > .8, JSON.stringify(controller.state));
    else assert.ok(controller.state.feet[0] <= -.29, JSON.stringify(controller.state));
    if (walkSpeed < 1 || rise > .3) near(controller.state.feet[1], rise < .3 ? rise : 0);
  }
  for (const incline of [.45, 2]) {
    const controller = createTerraCharacterController({
      collision: scene(plane(-5, 0, -4, 4), plane(0, 6, -4, 4, 0, 6 * incline)), feet: [-1, 0, 0],
    });
    for (let i = 0; i < 60; i++) controller.step(dt, east);
    if (incline < 1) {
      assert.ok(controller.state.feet[0] > 2 && controller.state.feet[1] > 1, JSON.stringify(controller.state));
      assert.equal(controller.state.grounded, true);
    } else {
      assert.ok(controller.state.feet[0] < .05 && controller.state.feet[1] < .05, JSON.stringify(controller.state));
    }
  }
});

test('character follows a low descent then falls off an unsupported ledge', () => {
  const controller = createTerraCharacterController({
    collision: scene(plane(-5, 0, -2, 2, .1), plane(0, 2, -2, 2), wall(0, 0, .1)),
    feet: [-.5, .1, 0],
  });
  for (let i = 0; i < 21; i++) controller.step(dt, east);
  near(controller.state.feet[1], 0);
  assert.equal(controller.state.grounded, true);
  for (let i = 0; i < 25; i++) controller.step(dt, east);
  assert.ok(controller.state.feet[1] < -.2);
  assert.equal(controller.state.grounded, false);
});

test('character does not climb a low step when the raised capsule would hit a ceiling', () => {
  const controller = createTerraCharacterController({
    collision: scene(plane(-5, 5, -4, 4), wall(0, 0, .22), plane(0, 4, -4, 4, .22), plane(-2, 4, -4, 4, 1.9)),
    feet: [-1, 0, 0],
  });
  for (let i = 0; i < 40; i++) controller.step(dt, east);
  assert.ok(controller.state.feet[0] < -.29);
  near(controller.state.feet[1], 0);
});

test('runtime waits at missing streamed collision, then walks over the seam at large coordinates', async () => {
  const anchor = 1e9;
  const floor = mesh(plane(0, 4, 0, 4));
  const encoded = encodeTerraWorldCollisionMesh(floor.vertices, floor.indices);
  const empty = new ArrayBuffer(1);
  const data = new Map([['root', empty], ['west', empty], ['east', empty], ['west-col', encoded.bytes], ['east-col', encoded.bytes]]);
  let offset = 0;
  const resources = [...data].map(([id, bytes], i) => {
    const resource = { id, kind: i === 0 ? 'hlod' : i < 3 ? 'detail' : 'collision',
      file: 0, offset, byteLength: bytes.byteLength, origin: [anchor + (id === 'east-col' ? 4 : 0), 0, anchor],
      sha256: createHash('sha256').update(new Uint8Array(bytes)).digest('hex'),
      cpuBytes: i < 3 ? 1 : encoded.cpuBytes, gpuBytes: i < 3 ? 1 : 0, uploadBytes: i < 3 ? 1 : 0 };
    offset += bytes.byteLength;
    return resource;
  });
  const bounds = (lo: number, hi: number) => ({ min: [anchor + lo, 0, anchor], max: [anchor + hi, 3, anchor + 4] });
  const catalog = parseTerraWorldPackCatalog({
    format: 'terra-world-pack', version: 1, root: '1/0/0',
    files: [{ path: 'world.pack', byteLength: offset }], resources,
    nodes: [
      { address: { level: 1, x: 0, z: 0 }, bounds: bounds(0, 8), geometricError: 0, visual: 'root', children: ['0/0/0', '0/1/0'] },
      { address: { level: 0, x: 0, z: 0 }, bounds: bounds(0, 4), geometricError: 0, visual: 'west', collision: 'west-col' },
      { address: { level: 0, x: 1, z: 0 }, bounds: bounds(4, 8), geometricError: 0, visual: 'east', collision: 'east-col' },
    ],
  });
  let finishLoad!: () => void;
  const gate = new Promise<void>(resolve => { finishLoad = resolve; });
  const requested: string[] = [];
  const provider: WorldTileProvider = {
    catalog,
    async load(id) {
      requested.push(id);
      if (id === 'east-col') await gate;
      return data.get(id)!;
    },
  };
  const collision = createTerraWorldCollision(provider);
  const character = createTerraCharacterController({ feet: [anchor + 2, 0, anchor + 2], collision: {
    sweepCapsule: (sweep): ReturnType<typeof collision.sweepCapsule> => collision.sweepCapsule(world, sweep),
  } });
  const world = createWorldStreamingModule({
    provider, regions: collision.adapter,
    residency: { maxCpuBytes: 8192, maxGpuBytes: 0, maxConcurrentLoads: 2 },
    budget: { uploadBytes: 0, integrations: 2, loadStarts: 2 },
    sources: () => [character.streamingSource('player', { padding: 0 })],
  });
  const app = createApp();
  const session = app.root.child('character session');
  const worldHandle = app.use(world.module, { scope: session });
  app.use(createTerraCharacterModule({ controller: character, input: () => east, requires: [worldHandle] }), { scope: session });
  try {
    for (let i = 0; i < 100 && !requested.includes('east-col'); i++) {
      app.step(dt);
      await setImmediate();
    }
    assert.deepEqual(requested, ['west-col', 'east-col']);
    const held = character.state;
    assert.equal(held.waitingForCollision, true);
    assert.deepEqual(held.missingRegions, ['0/1/0']);
    assert.ok(held.feet[0] - anchor > 3.4 && held.feet[0] - anchor <= 4 - .32);
    for (let i = 0; i < 4; i++) app.step(dt);
    assert.deepEqual(character.state.feet, held.feet);
    finishLoad();
    for (let i = 0; i < 90 && character.state.feet[0] < anchor + 5; i++) {
      app.step(dt);
      await setImmediate();
    }
    assert.ok(character.state.feet[0] >= anchor + 5);
    assert.equal(character.state.waitingForCollision, false);
    assert.equal(character.state.grounded, true);
    near(character.state.feet[1], 0);
    const stopped = character.state;
    session.dispose();
    await world.settle();
    app.step(dt);
    assert.equal(character.state, stopped);
    assert.equal(collision.sweepCapsule(world, { feet: stopped.feet, height: 1.8, radius: .32, delta: [0,-1,0] }).complete, false);
  } finally {
    finishLoad();
    app.dispose();
    await world.settle();
  }
});
