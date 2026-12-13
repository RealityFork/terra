import type { TerraVfxCurve, TerraVfxLayer, TerraVfxMask, TerraVfxRecipe, TerraVfxTint, TerraVfxVector } from './types.ts';

export const ZERO_VFX_VECTOR: TerraVfxVector = [0, 0, 0];
export const WHITE_VFX_TINT: TerraVfxTint = [1, 1, 1, 1];

type CompiledLayer = Required<Omit<TerraVfxLayer, 'frames' | 'orbit' | 'mask'>> & {
  readonly frames: readonly GPUTexture[];
  readonly orbit?: TerraVfxLayer['orbit'];
  readonly mask?: TerraVfxMask & { readonly start: TerraVfxCurve };
};

export interface CompiledVfxRecipe {
  readonly layers: readonly CompiledLayer[];
  readonly duration: number;
}

export function vfxNumber(value: number, label: string, min = -Infinity, max = Infinity): number {
  if (!Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(`Invalid VFX ${label}`);
  }
  return value;
}

export function vfxCount(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(`Invalid VFX ${label}`);
  return value;
}

export function vfxVector(value: TerraVfxVector, label: string, min = -Infinity): TerraVfxVector {
  const [x, y, z] = value;
  return [vfxNumber(x, label, min), vfxNumber(y, label, min), vfxNumber(z, label, min)];
}

export function vfxTint(value: TerraVfxTint): TerraVfxTint {
  const [r, g, b, a] = value;
  return [vfxNumber(r, 'tint', 0, 1), vfxNumber(g, 'tint', 0, 1), vfxNumber(b, 'tint', 0, 1),
    vfxNumber(a, 'tint', 0, 1)];
}

function compileCurve(keys: TerraVfxCurve, label: string, maximum: number, minimum = 0): TerraVfxCurve {
  if (keys.length < 2 || keys[0][0] !== 0 || keys.at(-1)?.[0] !== 1) {
    throw new RangeError(`VFX ${label} curve must cover normalized ages 0 through 1`);
  }
  let previous = -1;
  return keys.map(([age, value]) => {
    if (!Number.isFinite(age) || age <= previous || age > 1) throw new RangeError(`Unsorted VFX ${label} curve`);
    previous = age;
    return [age, vfxNumber(value, label, minimum, maximum)];
  });
}

export function sampleVfxCurve(keys: TerraVfxCurve, age: number): number {
  for (let i = 1; i < keys.length; i++) {
    const [end, next] = keys[i];
    if (age <= end) {
      const [start, previous] = keys[i - 1];
      return previous + (next - previous) * ((age - start) / (end - start));
    }
  }
  return keys[keys.length - 1][1];
}

function compileMask(mask: TerraVfxMask): TerraVfxMask & { readonly start: TerraVfxCurve } {
  if (!['radial', 'angular', 'vertical'].includes(mask.space)) throw new RangeError('Invalid VFX mask space');
  const start = compileCurve(mask.start ?? [[0, 0], [1, 0]], 'mask start', 2, -1);
  const end = compileCurve(mask.end, 'mask end', 2, -1);
  // The difference is linear between consecutive keys of either curve.
  for (const [age] of [...start, ...end]) {
    if (sampleVfxCurve(start, age) > sampleVfxCurve(end, age)) {
      throw new RangeError('VFX mask start must not exceed mask end');
    }
  }
  const irregularity = vfxNumber(mask.irregularity ?? 0, 'mask irregularity', 0, .95);
  return {
    space: mask.space, start, end, feather: vfxNumber(mask.feather, 'mask feather', 0.0001, 1),
    ...(irregularity > 0 && { irregularity }),
  };
}

export function compileVfxRecipe(
  id: string, recipe: TerraVfxRecipe, textures: ReadonlyMap<string, GPUTexture>,
): CompiledVfxRecipe {
  if (!id || recipe.version !== 1 || !Array.isArray(recipe.layers) || recipe.layers.length === 0) {
    throw new RangeError(`Invalid VFX recipe '${id}'`);
  }
  let duration = 0;
  const layers = (recipe.layers as readonly TerraVfxLayer[]).map(layer => {
    if (!['ground', 'billboard', 'cylinder'].includes(layer.shape) || !Array.isArray(layer.frames) || !layer.frames.length) {
      throw new RangeError(`Invalid VFX layer in '${id}'`);
    }
    const frames = layer.frames.map(name => {
      const texture = textures.get(name);
      if (!texture) throw new RangeError(`Missing VFX texture '${name}' in '${id}'`);
      return texture;
    });
    const layerDuration = vfxNumber(layer.duration, 'layer duration', Number.MIN_VALUE);
    const delay = vfxNumber(layer.delay ?? 0, 'layer delay', 0);
    duration = Math.max(duration, vfxNumber(delay + layerDuration, 'end time'));
    return {
      shape: layer.shape,
      frames,
      duration: layerDuration,
      delay,
      size: vfxVector(layer.size, 'size', Number.MIN_VALUE),
      offset: vfxVector(layer.offset ?? ZERO_VFX_VECTOR, 'offset'),
      velocity: vfxVector(layer.velocity ?? ZERO_VFX_VECTOR, 'velocity'),
      scale: compileCurve(layer.scale ?? [[0, 1], [1, 1]], 'scale', Infinity),
      opacity: compileCurve(layer.opacity ?? [[0, 1], [1, 0]], 'opacity', 1),
      mask: layer.mask && compileMask(layer.mask),
      tint: vfxTint(layer.tint ?? WHITE_VFX_TINT),
      count: vfxCount(layer.count ?? 1, 'particle count'),
      orbit: layer.orbit && {
        radius: vfxNumber(layer.orbit.radius, 'orbit radius', 0),
        radiansPerSecond: vfxNumber(layer.orbit.radiansPerSecond, 'orbit speed'),
      },
    };
  });
  return { duration, layers };
}
