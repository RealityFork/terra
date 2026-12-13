import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createTerraVfxPlayer, type TerraVfxRecipe } from '../src/terra/vfx/index.ts';

const camera = { cameraRight: [1, 0, 0], cameraUp: [0, 1, 0] } as const;

function loadRecipe(id: string): TerraVfxRecipe {
  return JSON.parse(readFileSync(new URL(`../.agents/skills/terra-vfx/assets/recipes/${id}.json`, import.meta.url), 'utf8'));
}

function fixture(capacity = 3, maxDraws = 32) {
  const recipes = { upgrade: loadRecipe('tower-upgrade'), impact: loadRecipe('fireball-impact') };
  const names = new Set(Object.values(recipes).flatMap(recipe => recipe.layers.flatMap(layer => layer.frames)));
  const textures = new Map([...names].map(name => [name, { label: name } as GPUTexture]));
  return createTerraVfxPlayer({ recipes, textures, capacity, maxDraws });
}

test('upgrade delays its second ring, orbits its sparks and retires all draws', () => {
  const player = fixture();
  player.spawn('upgrade', { position: [0, 0, 0], tint: [0.5, 0.75, 1, 0.6] });
  assert.equal(player.extract(camera).length, 0);
  player.advance(0.07);
  let draws = player.extract(camera);
  assert.equal(draws.length, 14);
  assert.deepEqual(draws.filter(draw => draw.shape === 'open-cylinder').map(draw => draw.texture.label), ['upgrade.aura']);
  assert.deepEqual(draws[0].tint.slice(0, 3), [0.5, 0.75, 1]);
  const before = draws[2].worldMatrix[14];
  player.advance(0.08);
  draws = player.extract(camera);
  assert.equal(draws.length, 15);
  assert.ok(draws[3].worldMatrix[14] > before);
  player.advance(0.67);
  assert.equal(player.activeCount, 0);
  assert.deepEqual(player.extract(camera), []);
});

test('renders all nine flipbook frames, camera facing and relative to origin', () => {
  const player = fixture();
  const base = 40_000_000;
  player.spawn('impact', { position: [base + 0.25, 0, 0] });
  const frame = {
    cameraRight: [0, 0, -1], cameraUp: [0, 1, 0], worldOrigin: [base, 0, 0],
  } as const;
  const frames = [];
  for (let i = 0; i < 9; i++) {
    const [draw] = player.extract(frame);
    frames.push(draw.texture.label);
    assert.equal(draw.worldMatrix[12], 0.25);
    assert.equal(draw.worldMatrix[13], 0.5);
    assert.equal(draw.worldMatrix[2], Math.fround(-1.3));
    player.advance(0.48 / 9 + 0.00001);
  }
  assert.deepEqual(frames, Array.from({ length: 9 }, (_, i) => `fireball.impact#${i}`));
  assert.equal(player.activeCount, 0);
});

test('bounds instance and draw counts without invalidating older snapshots', () => {
  const player = fixture(1, 2);
  const handle = player.spawn('impact', { position: [0, 0, 0] })!;
  assert.equal(player.spawn('upgrade', { position: [0, 0, 0] }), undefined);
  player.advance(0.13);
  const output = player.extract(camera);
  assert.equal(output.length, 2);
  assert.deepEqual(output.map(draw => draw.texture.label), ['fireball.impact#2', 'combat.ring-fragmented']);
  assert.equal(player.move(handle, [3, 4, 5]), true);
  assert.equal(player.extract(camera)[0].worldMatrix[12], 3);
  assert.equal(output[0].worldMatrix[12], 0);
  assert.equal(player.cancel(handle), true);
  assert.equal(player.move(handle, [0, 0, 0]), false);
  player.spawn('impact', { position: [0, 0, 0] });
  player.clear();
  assert.equal(player.activeCount, 0);
});

test('advances a local mask without moving or resizing the effect', () => {
  const texture = {} as GPUTexture;
  const recipe: TerraVfxRecipe = { version: 1, layers: [{
    shape: 'ground', frames: ['fractal'], duration: 1, size: [2, 2, 1],
    mask: { space: 'radial', start: [[0, 0], [1, .25]], end: [[0, .25], [1, 1.25]], feather: .22, irregularity: .82 },
  }] };
  const player = createTerraVfxPlayer({ recipes: { recipe }, textures: new Map([['fractal', texture]]) });
  player.spawn('recipe', { position: [0, 0, 0] });
  const [first] = player.extract(camera);
  player.advance(.5);
  const [next] = player.extract(camera);
  assert.deepEqual(first.mask, { space: 'radial', start: 0, end: .25, feather: .22, irregularity: .82 });
  assert.deepEqual(next.mask, { space: 'radial', start: .125, end: .75, feather: .22, irregularity: .82 });
  assert.deepEqual(first.worldMatrix, next.worldMatrix);
});

test('rejects mask edges that cross at an intermediate key', () => {
  const recipe: TerraVfxRecipe = { version: 1, layers: [{
    shape: 'cylinder', frames: ['helix'], duration: 1, size: [1, 2, 1],
    mask: { space: 'vertical', start: [[0, 0], [.5, 1], [1, 1]], end: [[0, .25], [1, 1]], feather: .08 },
  }] };
  assert.throws(() => createTerraVfxPlayer({ recipes: { recipe }, textures: new Map([['helix', {} as GPUTexture]]) }),
    /VFX mask start must not exceed/);
});

test('rejects unknown textures, invalid curves and invalid frame deltas', () => {
  const recipe = loadRecipe('fireball-impact');
  assert.throws(() => createTerraVfxPlayer({ recipes: { recipe }, textures: new Map() }), /Missing VFX texture/);
  const broken: TerraVfxRecipe = { ...recipe, layers: [{ ...recipe.layers[0], frames: ['x'], scale: [[0, 1], [0, 4], [1, 2]] }] };
  assert.throws(() => createTerraVfxPlayer({ recipes: { broken }, textures: new Map([['x', {} as GPUTexture]]) }), /Unsorted VFX scale curve/);
  const player = fixture();
  assert.throws(() => player.advance(NaN), /Invalid VFX time delta/);
  assert.throws(() => player.spawn('unknown', { position: [0, 0, 0] }), /Unknown VFX recipe/);
});
