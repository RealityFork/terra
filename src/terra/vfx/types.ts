import type { TerraSprite3D } from '../scene/sprites.ts';
import type { TerraWorldEffect, TerraWorldEffectMask } from '../scene/world-effects.ts';

export type TerraVfxVector = TerraSprite3D['position'];
export type TerraVfxTint = TerraWorldEffect['tint'];
/** Piecewise linear keys in normalized layer age, starting at 0 and ending at 1. */
export type TerraVfxCurve = readonly (readonly [age: number, value: number])[];

export interface TerraVfxMask {
  readonly space: TerraWorldEffectMask['space'];
  /** Leading edge in the local mask coordinate. */
  readonly end: TerraVfxCurve;
  /** Trailing edge. Defaults to zero. */
  readonly start?: TerraVfxCurve;
  readonly feather: number;
  /** Stable UV noise that breaks up the reveal edge. Defaults to zero. */
  readonly irregularity?: number;
}

export interface TerraVfxLayer {
  readonly shape: 'ground' | 'billboard' | 'cylinder';
  /** Texture IDs in chronological order. Each frame occupies the whole texture. */
  readonly frames: readonly string[];
  readonly duration: number;
  readonly delay?: number;
  /** Local size. A cylinder uses radius on X/Z and height on Y. */
  readonly size: TerraVfxVector;
  readonly offset?: TerraVfxVector;
  readonly velocity?: TerraVfxVector;
  readonly scale?: TerraVfxCurve;
  readonly opacity?: TerraVfxCurve;
  readonly mask?: TerraVfxMask;
  /** Linear RGB multiplier and opacity. */
  readonly tint?: TerraVfxTint;
  readonly count?: number;
  readonly orbit?: { readonly radius: number; readonly radiansPerSecond: number };
}

export interface TerraVfxRecipe {
  readonly version: 1;
  /** Earlier layers have priority when the draw budget is exhausted. */
  readonly layers: readonly TerraVfxLayer[];
}

export interface TerraVfxSpawn {
  /** Absolute scene coordinates. The frame origin is subtracted during extraction. */
  readonly position: TerraVfxVector;
  readonly tint?: TerraVfxTint;
  readonly size?: number;
  /** Initial phase of orbiting particles, in radians. */
  readonly angle?: number;
}

export interface TerraVfxFrame {
  readonly cameraRight: TerraVfxVector;
  readonly cameraUp: TerraVfxVector;
  readonly worldOrigin?: TerraVfxVector;
}

export type TerraVfxHandle = symbol;

export interface TerraVfxPlayerOptions {
  readonly recipes: Readonly<Record<string, TerraVfxRecipe>>;
  /** Textures are borrowed. Keep them alive for the lifetime of the player and its snapshots. */
  readonly textures: ReadonlyMap<string, GPUTexture>;
  readonly capacity?: number;
  readonly maxDraws?: number;
}

export interface TerraVfxPlayer {
  readonly activeCount: number;
  /** Returns undefined when the player has reached its capacity. */
  spawn(recipeId: string, options: TerraVfxSpawn): TerraVfxHandle | undefined;
  move(handle: TerraVfxHandle, position: TerraVfxVector): boolean;
  cancel(handle: TerraVfxHandle): boolean;
  advance(seconds: number): void;
  /** Returns a snapshot for sprites.worldEffects. */
  extract(frame: TerraVfxFrame): TerraWorldEffect[];
  clear(): void;
}
