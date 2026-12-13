import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { createTerraTerrainClipmap, type TerraTerrainMesh } from '../src/terra/world/terrain/terrain-clipmap.ts';
import { encodeTerraHeightTile } from '../src/terra/world/terrain/terrain-height.ts';
import { createTerraTerrain, createTerraTerrainModule } from '../src/terra/modules/terrain.ts';
import { createWorldStreamingModule, type WorldTileProvider } from '../src/terra/modules/world.ts';
import { createTerraCharacterController } from '../src/terra/modules/character.ts';
import { createApp } from '../src/terra/runtime/index.ts';
import { parseTerraWorldPackCatalog } from '../src/terra/world/world-pack.ts';
import { terraWorldCellKey, type TerraWorldCellAddress } from '../src/terra/world/world-streaming-hierarchy.ts';

const anchor = 1e9;
const origin = [anchor, -15, -anchor] as const;
const dt = 1 / 60;

test('clipmap indices share complete edge segments at different resolutions and after camera snaps', () => {
  const domain = { minX: -64, minZ: -64, maxX: 64, maxZ: 64 };
  const settings = { gridOrigin: origin, spacing: 1, cells: 16, levels: 3, domain };
  const clip = createTerraTerrainClipmap(settings);
  let reads = 0;
  const source = (level: number, x: number, z: number) => { reads++; return Math.sin(x / 5) + Math.cos(z / 7) + level; };

  for (const [x, z] of [[0, 0], [2, 5], [-17, -9], [62, -60], [-66, 63]] as const) {
    const camera = [anchor + x, 2, -anchor + z] as const;
    const geometry = clip.update(camera, 1, source)!;
    const outer = clip.windows(camera).at(-1)!;
    const minX = Math.max(outer.minX, domain.minX), maxX = Math.min(outer.maxX, domain.maxX);
    const minZ = Math.max(outer.minZ, domain.minZ), maxZ = Math.min(outer.maxZ, domain.maxZ);
    const edges = new Map<string, { count: number; boundary: boolean }>();
    const point = (i: number) => [geometry.origin[0] - anchor + geometry.vertices[i * 6]!,
      geometry.vertices[i * 6 + 1]!, geometry.origin[2] + anchor + geometry.vertices[i * 6 + 2]!] as const;
    let twiceArea = 0;
    for (let i = 0; i < geometry.indices.length; i += 3) {
      const abc = [point(geometry.indices[i]!), point(geometry.indices[i + 1]!), point(geometry.indices[i + 2]!)];
      const [a, b, c] = abc as [ReturnType<typeof point>, ReturnType<typeof point>, ReturnType<typeof point>];
      const area = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
      assert.ok(area > 0, 'terrain triangles must face up and have area');
      twiceArea += area;
      for (let j = 0; j < 3; j++) {
        const u = abc[j]!, v = abc[(j + 1) % 3]!;
        const key = [u.join(','), v.join(',')].sort().join('|');
        const existing = edges.get(key);
        const boundary = (u[0] === v[0] && (u[0] === minX || u[0] === maxX)) ||
          (u[2] === v[2] && (u[2] === minZ || u[2] === maxZ));
        edges.set(key, { count: (existing?.count ?? 0) + 1, boundary });
      }
    }
    assert.equal(twiceArea / 2, (maxX - minX) * (maxZ - minZ));
    for (const [key, edge] of edges) assert.equal(edge.count, edge.boundary ? 1 : 2, key);
    const previous = reads;
    assert.equal(clip.update(camera, 1, source), geometry);
    assert.equal(reads, previous, 'static snapped camera does not resample heights');
    assert.ok(geometry.vertices.length / 6 <= clip.capacity.vertices);
    assert.ok(geometry.indices.length <= clip.capacity.indices);
  }

  const shifted = [anchor - 64, 2, -anchor + 63] as const;
  const before = reads;
  clip.update(shifted, 1, source);
  const reused = reads - before;
  const cold = reads;
  createTerraTerrainClipmap(settings).update(shifted, 1, source);
  assert.ok(reused < reads - cold, 'a recenter reuses overlap samples');
});

function terrainPack(badSeam = false) {
  const tileCells = 16;
  const packed = new Map<string, ArrayBuffer>();
  const blocks: unknown[] = [], nodes: unknown[] = [];
  let offset = 0;
  const id = (a: TerraWorldCellAddress) => terraWorldCellKey(a);
  function add(address: TerraWorldCellAddress): string {
    const step = 2 ** address.level;
    const size = tileCells * step;
    const gx = address.x * size, gz = address.z * size;
    const tile = id(address);
    const heights = Float32Array.from({ length: (tileCells + 1) ** 2 }, (_, i) => {
      const x = gx + i % (tileCells + 1) * step;
      const z = gz + Math.floor(i / (tileCells + 1)) * step;
      return (x % 2) * .125 + (z % 2) * .025 + (badSeam && tile === '0/1/0' && x === 16 ? .25 : 0);
    });
    const { bytes, cpuBytes } = encodeTerraHeightTile(tileCells, heights);
    const heightId = 'height-' + tile;
    packed.set(heightId, bytes);
    blocks.push({ id: heightId, kind: 'height', origin: [origin[0] + gx, origin[1], origin[2] + gz],
      file: 0, offset, byteLength: bytes.byteLength, cpuBytes, gpuBytes: 0, uploadBytes: 0,
      sha256: createHash('sha256').update(new Uint8Array(bytes)).digest('hex') });
    offset += bytes.byteLength;
    const children = address.level ? [0,1,2,3].map(i =>
      add({ level: address.level - 1, x: address.x * 2 + i % 2, z: address.z * 2 + (i >> 1) })) : [];
    nodes.push({ address, height: heightId, geometricError: 0, children,
      bounds: { min: [origin[0] + gx, origin[1], origin[2] + gz], max: [origin[0] + gx + size, origin[1] + .5, origin[2] + gz + size] } });
    return tile;
  }
  const root = add({ level: 2, x: 0, z: 0 });
  const catalog = parseTerraWorldPackCatalog({
    format: 'terra-world-pack', version: 1, root, nodes, files: [{ path: 'ground.pack', byteLength: offset }], resources: blocks,
  });
  return { catalog, packed, tileCells };
}

async function progress(app: ReturnType<typeof createApp>, condition: () => boolean) {
  for (let i = 0; i < 100 && !condition(); i++) {
    app.step(dt);
    await setImmediate();
  }
  assert.ok(condition(), 'streaming did not reach the expected state');
}

test('height tiles share world residency, preserve fine collision and allow a character to cross a streamed seam', async () => {
  const pack = terrainPack();
  let releaseEast!: () => void;
  const east = new Promise<void>(resolve => { releaseEast = resolve; });
  const requests = new Set<string>();
  const provider: WorldTileProvider = {
    catalog: pack.catalog,
    async load(id) {
      requests.add(id);
      if (id === 'height-0/1/0') await east;
      return pack.packed.get(id)!;
    },
  };
  const terrain = createTerraTerrain({ provider, gridOrigin: origin, spacing: 1, tileCells: pack.tileCells, clipmapCells: 16, clipmapLevels: 2 });
  let camera = [anchor + 8, 8, -anchor + 8] as const as readonly [number, number, number];
  const player = createTerraCharacterController({ collision: terrain.collision, feet: [anchor + 12, origin[1] + .22, -anchor + 8] });
  let demandPlayer = true;
  let mesh: TerraTerrainMesh | undefined;
  const errors: unknown[] = [];
  const world = createWorldStreamingModule({
    provider, terrain: terrain.adapter,
    residency: { maxCpuBytes: 16_384, maxGpuBytes: 0, maxConcurrentLoads: 5 },
    budget: { uploadBytes: 0, integrations: 5, loadStarts: 5 },
    sources: () => [...terrain.streamingSources(camera),
      ...(demandPlayer ? [{ ...player.streamingSource('player', { padding: 0 }), domains: ['terrain'] as const }] : [])],
    onTileError: (_, error) => errors.push(error),
  });
  const app = createApp();
  const session = app.root.child('terrain session');
  const worldHandle = app.use(world.module, { scope: session });
  app.use(createTerraTerrainModule({ terrain, camera: () => camera, target: { setMesh(value) { mesh = value; } }, requires: [worldHandle] }), { scope: session });
  try {
    await progress(app, () => !!mesh && terrain.heightAt(anchor + 13, -anchor + 8).complete && requests.has('height-0/1/0'));
    assert.equal(world.renderCut.length, 0, 'height-only nodes do not schedule GLB loads');
    assert.equal(terrain.heightAt(anchor + 13, -anchor + 8).height, origin[1] + .125);
    assert.deepEqual(terrain.heightAt(anchor + 17, -anchor + 8), { complete: false });
    for (let i = 0; i < 30; i++) player.step(dt, { movement: [0, 0] });
    for (let i = 0; i < 100 && !player.state.waitingForCollision; i++) player.step(dt, { movement: [1, 0] });
    assert.equal(player.state.waitingForCollision, true);
    assert.deepEqual(player.state.missingRegions, ['0/1/0']);
    const waiting = player.state.feet;
    assert.ok(waiting[0] > anchor + 15 && waiting[0] < anchor + 16);
    releaseEast();
    await progress(app, () => terrain.heightAt(anchor + 17, -anchor + 8).complete);
    for (let i = 0; i < 36; i++) player.step(dt, { movement: [1, 0] });
    assert.ok(player.state.feet[0] > anchor + 17, JSON.stringify(player.state));
    assert.equal(player.state.waitingForCollision, false);
    assert.equal(player.state.grounded, true);
    assert.ok(Math.abs(player.state.feet[1] - origin[1]) < .18);

    const height = terrain.heightAt(anchor + 17, -anchor + 8);
    camera = [anchor + 20, 8, -anchor + 8];
    const preceding = mesh;
    app.step(dt);
    assert.notEqual(mesh, preceding);
    assert.deepEqual(terrain.heightAt(anchor + 17, -anchor + 8), height);
    assert.ok(terrain.residentHeightBytes < 16_384);

    demandPlayer = false;
    camera = [anchor + 55, 8, -anchor + 55];
    await progress(app, () => !terrain.heightAt(anchor + 13, -anchor + 8).complete &&
      terrain.heightAt(anchor + 55, -anchor + 55).complete && !!mesh);
    assert.ok(terrain.residentTiles < pack.packed.size, 'geometry outside active radius retires');
    assert.deepEqual(errors, []);
  } finally {
    releaseEast();
    app.dispose();
    await world.settle();
  }
  assert.equal(terrain.residentHeightBytes, 0);
  assert.equal(mesh, undefined);
});

test('mismatched tile seams fail publication and retain the coarse visual fallback', async () => {
  const pack = terrainPack(true);
  const provider = { catalog: pack.catalog, async load(id: string) { return pack.packed.get(id)!; } };
  const terrain = createTerraTerrain({ provider, gridOrigin: origin, spacing: 1, tileCells: pack.tileCells });
  const app = createApp();
  const scope = app.root.child('terrain publication');
  try {
    const root = await terrain.adapter.load('height-2/0/0', scope.signal);
    terrain.adapter.attach('height-2/0/0', root, scope);
    const parent = await terrain.adapter.load('height-1/0/0', scope.signal);
    terrain.adapter.attach('height-1/0/0', parent, scope);
    const bad = await terrain.adapter.load('height-0/1/0', scope.signal);
    assert.throws(() => terrain.adapter.attach('height-0/1/0', bad, scope), /disagree at the seam/);
    assert.equal(terrain.heightAt(anchor + 17, -anchor + 8).complete, false);
    assert.ok(terrain.update([anchor + 17, 2, -anchor + 8]));
  } finally { app.dispose(); }
  assert.equal(terrain.residentTiles, 0);
});
