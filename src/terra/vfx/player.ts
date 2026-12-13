import { mat4 } from '../../math.ts';
import type { TerraWorldEffect } from '../scene/world-effects.ts';
import {
  compileVfxRecipe, sampleVfxCurve, vfxCount, vfxNumber, vfxTint, vfxVector,
  WHITE_VFX_TINT, ZERO_VFX_VECTOR, type CompiledVfxRecipe,
} from './recipe.ts';
import type {
  TerraVfxFrame, TerraVfxHandle, TerraVfxLayer, TerraVfxPlayer,
  TerraVfxPlayerOptions, TerraVfxSpawn, TerraVfxTint, TerraVfxVector,
} from './types.ts';

interface ActiveEffect {
  readonly recipe: CompiledVfxRecipe;
  readonly tint: TerraVfxTint;
  readonly size: number;
  readonly angle: number;
  position: TerraVfxVector;
  age: number;
}

function effectMatrix(
  shape: TerraVfxLayer['shape'], size: TerraVfxVector, scale: number,
  position: TerraVfxVector, frame: TerraVfxFrame,
): mat4 {
  const matrix = mat4.create();
  const sx = size[0] * scale;
  const sy = size[1] * scale;
  const sz = size[2] * scale;
  if (shape === 'ground') {
    matrix[0] = sx;
    matrix[5] = 0;
    matrix[6] = -sy;
    matrix[9] = 1;
    matrix[10] = 0;
  } else if (shape === 'billboard') {
    for (let axis = 0; axis < 3; axis++) {
      matrix[axis] = frame.cameraRight[axis] * sx;
      matrix[axis + 4] = frame.cameraUp[axis] * sy;
    }
    const [rx, ry, rz] = frame.cameraRight;
    const [ux, uy, uz] = frame.cameraUp;
    matrix[8] = ry * uz - rz * uy;
    matrix[9] = rz * ux - rx * uz;
    matrix[10] = rx * uy - ry * ux;
  } else {
    matrix[0] = sx;
    matrix[5] = sy;
    matrix[10] = sz;
  }
  matrix.set(position, 12);
  if (!matrix.every(Number.isFinite)) throw new RangeError('VFX transform exceeds Float32 range');
  return matrix;
}

function appendEffect(
  output: TerraWorldEffect[], effect: ActiveEffect, frame: TerraVfxFrame, budget: number,
): void {
  const origin = frame.worldOrigin ?? ZERO_VFX_VECTOR;
  for (const layer of effect.recipe.layers) {
    if (output.length === budget) return;
    const age = effect.age - layer.delay;
    if (age < 0 || age >= layer.duration) continue;
    const progress = age / layer.duration;
    const opacity = sampleVfxCurve(layer.opacity, progress) * layer.tint[3] * effect.tint[3];
    const scale = sampleVfxCurve(layer.scale, progress) * effect.size;
    if (opacity === 0 || scale === 0) continue;
    const texture = layer.frames[Math.min(layer.frames.length - 1, Math.floor(progress * layer.frames.length))];
    const mask = layer.mask && {
      space: layer.mask.space,
      start: sampleVfxCurve(layer.mask.start, progress),
      end: sampleVfxCurve(layer.mask.end, progress),
      feather: layer.mask.feather,
      ...(layer.mask.irregularity !== undefined && { irregularity: layer.mask.irregularity }),
    };
    const tint: TerraVfxTint = [
      layer.tint[0] * effect.tint[0],
      layer.tint[1] * effect.tint[1],
      layer.tint[2] * effect.tint[2],
      opacity,
    ];
    const x = (effect.position[0] - origin[0]) + layer.offset[0] + layer.velocity[0] * age;
    const y = (effect.position[1] - origin[1]) + layer.offset[1] + layer.velocity[1] * age;
    const z = (effect.position[2] - origin[2]) + layer.offset[2] + layer.velocity[2] * age;
    const count = Math.min(layer.count, budget - output.length);
    for (let i = 0; i < count; i++) {
      const orbit = layer.orbit;
      const angle = effect.angle + i / layer.count * 2 * Math.PI + (orbit?.radiansPerSecond ?? 0) * age;
      const position: TerraVfxVector = orbit
        ? [x + Math.cos(angle) * orbit.radius, y, z + Math.sin(angle) * orbit.radius]
        : [x, y, z];
      output.push({
        shape: layer.shape === 'cylinder' ? 'open-cylinder' : 'quad',
        worldMatrix: effectMatrix(layer.shape, layer.size, scale, position, frame), texture, tint, ...(mask && { mask }),
      });
    }
  }
}

/** Bounded CPU playback for short, additive effects evaluated directly from their age. */
export function createTerraVfxPlayer(options: TerraVfxPlayerOptions): TerraVfxPlayer {
  const capacity = vfxCount(options.capacity ?? 64, 'capacity');
  const maxDraws = vfxCount(options.maxDraws ?? 256, 'draw budget');
  const recipes = new Map(Object.entries(options.recipes).map(([id, recipe]) =>
    [id, compileVfxRecipe(id, recipe, options.textures)] as const));
  const effects = new Map<TerraVfxHandle, ActiveEffect>();

  return {
    get activeCount() { return effects.size; },
    spawn(recipeId: string, spawn: TerraVfxSpawn) {
      const recipe = recipes.get(recipeId);
      if (!recipe) throw new RangeError(`Unknown VFX recipe '${recipeId}'`);
      if (effects.size >= capacity) return undefined;
      const effect = {
        recipe,
        position: vfxVector(spawn.position, 'position'),
        tint: vfxTint(spawn.tint ?? WHITE_VFX_TINT),
        size: vfxNumber(spawn.size ?? 1, 'instance size', Number.MIN_VALUE),
        angle: vfxNumber(spawn.angle ?? 0, 'orbit angle'),
        age: 0,
      };
      const handle = Symbol(recipeId);
      effects.set(handle, effect);
      return handle;
    },
    move(handle, position) {
      const effect = effects.get(handle);
      if (!effect) return false;
      effect.position = vfxVector(position, 'position');
      return true;
    },
    cancel: handle => effects.delete(handle),
    advance(seconds) {
      vfxNumber(seconds, 'time delta', 0);
      for (const [handle, effect] of effects) {
        effect.age += seconds;
        if (effect.age >= effect.recipe.duration) effects.delete(handle);
      }
    },
    extract(frame) {
      const output: TerraWorldEffect[] = [];
      for (const effect of effects.values()) {
        appendEffect(output, effect, frame, maxDraws);
        if (output.length === maxDraws) break;
      }
      return output;
    },
    clear: () => effects.clear(),
  };
}
