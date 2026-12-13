import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { createTerraVfxPlayer } from '../../../../src/terra/vfx/index.ts';
import { compileBrief, compileVfxInput } from '../scripts/author.mts';

const recipeDir = fileURLToPath(new URL('../assets/recipes/', import.meta.url));
const readBrief = () => JSON.parse(readFileSync(new URL('../assets/recipes/phase-break.brief.json', import.meta.url), 'utf8'));

test('all indexed Terra templates compile in both qualities and every family phase resolves', () => {
  const catalog = JSON.parse(readFileSync(new URL('../assets/templates.json', import.meta.url), 'utf8'));
  assert.ok(Object.keys(catalog.templates).length >= 11);
  for (const id of Object.keys(catalog.templates)) {
    const result = compileVfxInput('@' + id);
    assert.equal(result.id, id);
    assert.ok(result.full.recipe.layers.length >= result.low.recipe.layers.length);
    assert.ok(result.low.recipe.layers.length > 0);
  }
  for (const family of Object.values(catalog.families)) {
    for (const id of Object.values(family as Record<string, string>)) assert.ok(Object.hasOwn(catalog.templates, id));
  }
  assert.throws(() => compileVfxInput('@unknown-template'), /Unknown VFX template/);
});

test('compiles a brief into two player recipes with the same cues and measured schedules', () => {
  const result = compileBrief(readBrief(), recipeDir);
  assert.equal(result.full.report.concurrentLayers, 28);
  assert.equal(result.low.report.concurrentLayers, 16);
  assert.equal(result.full.report.batchUpperBound, 4);
  assert.equal(result.low.report.batchUpperBound, 3);
  assert.deepEqual(result.full.recipe.layers.slice(0, 2).map(layer => layer.frames), result.low.recipe.layers.slice(0, 2).map(layer => layer.frames));
  assert.deepEqual(result.low.recipe.layers.map(layer => layer.count), [1, 1, 2]);
  assert.ok(result.full.report.review.onset! < result.full.report.review.busiest);
  assert.ok(result.full.report.review.busiest < result.full.report.review.tail!);
});

test('phase break starts on the surface and keeps all layers fixed to it when the camera moves', () => {
  const { full, low } = compileBrief(readBrief(), recipeDir);
  const textures = new Map(Object.keys(full.report.textures).map(id => [id, { label: id } as GPUTexture]));
  const frame = { cameraRight: [0, 0, -1], cameraUp: [0, 1, 0] } as const;
  const turned = { cameraRight: [1, 0, 0], cameraUp: [0, .6, -.8] } as const;
  for (const { recipe } of [full, low]) {
    assert.ok(recipe.layers.every(layer => layer.shape === 'ground'));
    const player = createTerraVfxPlayer({ recipes: { effect: recipe }, textures });
    player.spawn('effect', { position: [2, 0, 3] });
    const [onset] = player.extract(frame);
    assert.equal(onset.texture, textures.get('combat.explosion-core'));
    assert.deepEqual(Array.from(onset.worldMatrix).slice(12, 15), [2, Math.fround(.02), 3]);
    player.advance(.19);
    const expanded = player.extract(frame);
    assert.ok(expanded.length > 2);
    assert.ok(expanded[0].worldMatrix[0] > 2 * onset.worldMatrix[0]);
    assert.deepEqual(expanded, player.extract(turned));
    assert.ok(expanded.every(effect => effect.worldMatrix[13] === Math.fround(.02)));
  }
});

test('resolves native flipbook frames to the original atlas rectangles', () => {
  const brief = readBrief();
  brief.layers.push({ block: 'flame-burst', at: .9 });
  brief.budget.textureBatches = 14;
  const result = compileBrief(brief, recipeDir);
  assert.deepEqual(result.full.report.textures['fireball.impact#0'].rect, [0, 0, 256, 256]);
  assert.deepEqual(result.full.report.textures['fireball.impact#8'].rect, [512, 512, 256, 256]);
  assert.equal(result.full.recipe.layers.find(layer => layer.frames.length === 9)?.frames.length, 9);
});

test('rejects unknown blocks, parameters and assets before they reach the app', () => {
  const brief = readBrief();
  brief.layers[0].block = 'unknown';
  assert.throws(() => compileBrief(brief, recipeDir), /Unknown VFX block/);
  const typo = readBrief();
  typo.layers[0].with.durration = .4;
  assert.throws(() => compileBrief(typo, recipeDir), /unknown layer parameter durration/);
  const unknown = readBrief();
  unknown.layers[0].with.frames = ['missing.png'];
  assert.throws(() => compileBrief(unknown, recipeDir), /Unknown VFX texture ID/);
});

test('checks both budgets and prevents removal of required cues', () => {
  const brief = readBrief();
  brief.budget.layersPerFrame = 27;
  assert.throws(() => compileBrief(brief, recipeDir), /28 layers exceed/);
  const textures = readBrief();
  textures.budget.textureBatches = 3;
  assert.throws(() => compileBrief(textures, recipeDir), /4 texture batches exceed/);
  const low = readBrief();
  low.layers[0].lowCount = 0;
  assert.throws(() => compileBrief(low, recipeDir), /remove a cue/);
});

test('resolves a project-owned extra sprite from the brief location', () => {
  const brief = readBrief();
  brief.customTextures = { 'custom.aura': '../upgrade-aura.png' };
  brief.layers[0].with.frames = ['custom.aura'];
  const result = compileBrief(brief, recipeDir);
  assert.match(result.full.report.textures['custom.aura'].source, /[\\/]upgrade-aura\.png$/);
  assert.equal(result.full.report.textures['custom.aura'].rect, undefined);
  brief.customTextures['custom.aura'] = '../nonexistent.png';
  assert.throws(() => compileBrief(brief, recipeDir), /Missing PNG source/);
});
