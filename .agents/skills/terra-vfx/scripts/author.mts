import { closeSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import { dirname, extname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  createTerraVfxPlayer, type TerraVfxLayer, type TerraVfxRecipe,
} from '../../../../src/terra/vfx/index.ts';

type Role = 'cue' | 'body' | 'accent' | 'tail';
type Priority = 'cue' | 'essential' | 'detail';
type Block = { role: Role; note: string; layer: TerraVfxLayer };
type SpriteSource = { source: string; rect?: readonly [number, number, number, number] };

const assets = fileURLToPath(new URL('../assets/', import.meta.url));
const blocks = JSON.parse(readFileSync(resolve(assets, 'blocks.json'), 'utf8')) as Record<string, Block>;
const templateCatalog = JSON.parse(readFileSync(resolve(assets, 'templates.json'), 'utf8')) as {
  readonly families: Readonly<Record<string, Readonly<Record<string, string>>>>;
  readonly templates: Readonly<Record<string, { readonly brief: string; readonly summary: string }>>;
};
const overrideKeys = new Set([
  'frames', 'duration', 'size', 'offset', 'velocity', 'scale', 'opacity', 'tint', 'count', 'orbit', 'mask',
]);
const defaultPriority: Record<Role, Priority> = { cue: 'cue', body: 'essential', accent: 'detail', tail: 'detail' };
const priorityOrder: Record<Priority, number> = { cue: 0, essential: 1, detail: 2 };
const camera = { cameraRight: [1, 0, 0], cameraUp: [0, 1, 0] } as const;

function object(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(label + ' must be an object');
  return value as Record<string, unknown>;
}

function nonempty(value: unknown, label: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new Error(label + ' must be a non-empty string');
  return value;
}

function integer(value: unknown, label: string, min: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min) {
    throw new Error(label + ' must be an integer ≥ ' + min);
  }
  return value;
}

function verifyPng(path: string): void {
  if (extname(path).toLowerCase() !== '.png' || !statSync(path, { throwIfNoEntry: false })?.isFile()) {
    throw new Error('Missing PNG source: ' + path);
  }
  const fd = openSync(path, 'r');
  try {
    const header = Buffer.alloc(24);
    if (readSync(fd, header, 0, header.length, 0) !== header.length ||
        header.subarray(0, 8).toString('hex') !== '89504e470d0a1a0a' ||
        header.toString('ascii', 12, 16) !== 'IHDR' ||
        !header.readUInt32BE(16) || !header.readUInt32BE(20)) {
      throw new Error('Invalid PNG source: ' + path);
    }
  } finally {
    closeSync(fd);
  }
}

function assetCatalog(): Map<string, SpriteSource> {
  const catalog = new Map<string, SpriteSource>();
  const sprites = JSON.parse(readFileSync(resolve(assets, 'sprites.json'), 'utf8'));
  const tile = sprites.tileSize as number;
  const columns = sprites.columns as number;
  for (const [id, atlas] of Object.entries(sprites.atlases) as [string, { image: string; sprites: string[] }][]) {
    const source = resolve(assets, atlas.image);
    atlas.sprites.forEach((name, index) => {
      catalog.set(id + '.' + name, { source, rect: [index % columns * tile, Math.floor(index / columns) * tile, tile, tile] });
    });
  }
  const effects = JSON.parse(readFileSync(resolve(assets, 'effect-textures.json'), 'utf8'));
  for (const [id, entry] of Object.entries(effects.textures) as [
    string, { image: string; width: number; height: number; frames?: number; columns?: number; rows?: number },
  ][]) {
    const source = resolve(assets, entry.image);
    if (!entry.frames) {
      catalog.set(id, { source });
      continue;
    }
    const c = entry.columns!, r = entry.rows!;
    const width = entry.width / c, height = entry.height / r;
    for (let i = 0; i < entry.frames; i++) {
      catalog.set(id + '#' + i, { source, rect: [i % c * width, Math.floor(i / c) * height, width, height] });
    }
  }
  return catalog;
}

function readStep(value: unknown, index: number) {
  const step = object(value, 'layer ' + (index + 1));
  const blockId = nonempty(step.block, 'layer block');
  if (!Object.hasOwn(blocks, blockId)) throw new Error('Unknown VFX block: ' + blockId);
  const block = blocks[blockId];
  const id = step.id === undefined ? (index + 1) + ':' + blockId : nonempty(step.id, 'layer id');
  const at = step.at;
  if (typeof at !== 'number' || !Number.isFinite(at) || at < 0) throw new Error(id + ': at must be non-negative seconds');
  const priority = step.priority ?? defaultPriority[block.role];
  if (typeof priority !== 'string' || !Object.hasOwn(priorityOrder, priority)) throw new Error(id + ': invalid priority');
  const patch = step.with === undefined ? {} : object(step.with, 'layer overrides');
  for (const key of Object.keys(patch)) {
    if (!overrideKeys.has(key)) throw new Error(id + ': unknown layer parameter ' + key);
  }
  const layer: TerraVfxLayer = { ...block.layer, ...patch, delay: at };
  if (!Array.isArray(layer.frames) || !layer.frames.length || layer.frames.some(frame => typeof frame !== 'string')) {
    throw new Error(id + ': frames must name one or more texture IDs');
  }
  const count = integer(layer.count ?? 1, id + ': count', 1);
  const lowCount = step.lowCount === undefined ? (priority === 'detail' ? 0 : count) : integer(step.lowCount, id + ': lowCount', 0);
  if (lowCount > count || priority === 'cue' && lowCount === 0) {
    throw new Error(id + ': lowCount cannot exceed count or remove a cue');
  }
  return { id, blockId, priority: priority as Priority, layer, lowCount };
}

function analyze(
  recipe: TerraVfxRecipe, catalog: Map<string, SpriteSource>, simultaneous: number, limit: number, label: string,
) {
  const ids = [...new Set(recipe.layers.flatMap(layer => layer.frames))].sort();
  const textures = new Map<string, GPUTexture>();
  const texturePaths = new Set<string>();
  for (const id of ids) {
    const asset = catalog.get(id);
    if (!asset) throw new Error('Unknown VFX texture ID: ' + id);
    texturePaths.add(asset.source);
    textures.set(id, { label: id } as GPUTexture);
  }
  texturePaths.forEach(verifyPng);
  // Validate with the same compiler the app will use. Do not allocate or draw GPU work.
  const player = createTerraVfxPlayer({ recipes: { effect: recipe }, textures, maxDraws: limit });
  const changes = [...new Set(recipe.layers.flatMap(layer => [layer.delay ?? 0, (layer.delay ?? 0) + layer.duration]))]
    .sort((a, b) => a - b);
  let peakLayers = 0;
  for (const time of changes) {
    // Upper bound includes layers with zero opacity at this instant.
    const count = recipe.layers
      .filter(layer => (layer.delay ?? 0) <= time && time < (layer.delay ?? 0) + layer.duration)
      .reduce((sum, layer) => sum + (layer.count ?? 1), 0);
    peakLayers = Math.max(peakLayers, count);
  }
  const concurrentLayers = peakLayers * simultaneous;
  if (concurrentLayers > limit) throw new Error(`${label}: ${concurrentLayers} layers exceed the frame budget of ${limit}`);

  const times = new Set<number>();
  for (const layer of recipe.layers) {
    const start = layer.delay ?? 0;
    const keys = [...(layer.opacity ?? []), ...(layer.scale ?? []),
      ...(layer.mask?.start ?? []), ...(layer.mask?.end ?? [])].map(([time]) => time);
    const transitions = [...new Set([0, 1, ...keys, ...layer.frames.map((_, i) => i / layer.frames.length)])].sort((a,b)=>a-b);
    for (let i = 1; i < transitions.length; i++) {
      times.add(start + layer.duration * transitions[i - 1]);
      times.add(start + layer.duration * ((transitions[i - 1] + transitions[i]) / 2));
    }
  }
  player.spawn('effect', { position: [0, 0, 0] });
  let lastTime = 0;
  const samples = [];
  let first: number | undefined;
  let last: number | undefined;
  let peak: { time: number; count: number } | undefined;
  for (const time of [...times].sort((a, b) => a - b)) {
    player.advance(time - lastTime);
    lastTime = time;
    const draws = player.extract(camera);
    if (!draws.length) continue;
    first ??= time;
    last = time;
    const batchCount = new Set(draws.map(draw => draw.texture.label)).size;
    samples.push({ time, layers: draws.length, textureBatches: batchCount });
    if (!peak || draws.length > peak.count) peak = { time, count: draws.length };
  }
  if (!peak) throw new Error(label + ' never produces a visible layer');
  const batchUpperBound = Math.min(ids.length, concurrentLayers);
  return {
    duration: changes.at(-1),
    peakLayers,
    concurrentLayers,
    batchUpperBound,
    review: { onset: first, busiest: peak.time, tail: last },
    samples,
    textures: Object.fromEntries(ids.map(id => [id, catalog.get(id)!])),
  };
}

export function compileBrief(input: unknown, briefDirectory: string) {
  const brief = object(input, 'brief');
  if (brief.version !== 1) throw new Error('Unsupported VFX brief version');
  const id = nonempty(brief.id, 'effect id');
  const intent = nonempty(brief.intent, 'visual intent');
  const budget = object(brief.budget, 'budget');
  const simultaneous = integer(budget.simultaneous, 'simultaneous instances', 1);
  const limit = integer(budget.layersPerFrame, 'layers per frame', 1);
  const budgetBatches = budget.textureBatches === undefined ? undefined : integer(budget.textureBatches, 'texture batches', 1);
  if (!Array.isArray(brief.layers) || !brief.layers.length) throw new Error('A brief needs at least one layer');
  const steps = brief.layers.map(readStep).sort((a, b) => priorityOrder[a.priority] - priorityOrder[b.priority]);
  if (new Set(steps.map(step => step.id)).size !== steps.length) throw new Error('Layer IDs must be unique');
  if (!steps.some(step => step.priority === 'cue')) throw new Error('A brief needs a cue that survives low quality');

  const catalog = assetCatalog();
  if (brief.customTextures !== undefined) {
    for (const [name, path] of Object.entries(object(brief.customTextures, 'custom textures'))) {
      if (!name || catalog.has(name)) throw new Error('Duplicate texture ID: ' + name);
      const source = resolve(briefDirectory, nonempty(path, name));
      verifyPng(source);
      catalog.set(name, { source });
    }
  }
  const full: TerraVfxRecipe = { version: 1, layers: steps.map(step => step.layer) };
  const low: TerraVfxRecipe = {
    version: 1,
    layers: steps.filter(step => step.lowCount > 0).map(step => ({ ...step.layer, count: step.lowCount })),
  };
  const fullReport = analyze(full, catalog, simultaneous, limit, 'full');
  const lowReport = analyze(low, catalog, simultaneous, limit, 'low');
  if (budgetBatches !== undefined && fullReport.batchUpperBound > budgetBatches) {
    throw new Error(`full: up to ${fullReport.batchUpperBound} texture batches exceed the budget of ${budgetBatches}`);
  }
  return {
    id, intent, budget: { simultaneous, layersPerFrame: limit, textureBatches: budgetBatches },
    quality: steps.map(step => ({ id: step.id, block: step.blockId, priority: step.priority, full: step.layer.count ?? 1, low: step.lowCount })),
    full: { recipe: full, report: fullReport },
    low: { recipe: low, report: lowReport },
  };
}

export function compileVfxInput(input: string) {
  let filename = resolve(input);
  if (input.startsWith('@')) {
    const id = input.slice(1);
    if (!Object.hasOwn(templateCatalog.templates, id)) throw new Error('Unknown VFX template: ' + id);
    filename = resolve(assets, templateCatalog.templates[id].brief);
  }
  const brief = JSON.parse(readFileSync(filename, 'utf8'));
  return compileBrief(brief, dirname(filename));
}

const invoked = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (invoked) {
  try {
    const [command, path] = process.argv.slice(2);
    if (command === 'catalog' && !path) {
      console.log(JSON.stringify({ ...templateCatalog, blocks, textureIds: [...assetCatalog().keys()] }, null, 2));
    } else if (command === 'compile' && path) {
      console.log(JSON.stringify(compileVfxInput(path), null, 2));
    } else {
      throw new Error('Usage: node --import tsx .agents/skills/terra-vfx/scripts/author.mts catalog | compile <brief.json|@template>');
    }
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  }
}
