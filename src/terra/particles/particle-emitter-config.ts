/** Deterministic CPU-side particle emitter sampling. This module is independent of GPU/runtime integration. */
export type TerraEmitterVec3 = readonly [number, number, number];

export interface TerraEmitterRange {
  readonly min: number;
  readonly max: number;
}

interface TerraEmitterCommon {
  readonly seed: number;
  readonly origin: TerraEmitterVec3;
  readonly speed: TerraEmitterRange;
  readonly lifetime: TerraEmitterRange;
}

export interface TerraPointEmitterConfig extends TerraEmitterCommon {
  readonly shape: 'point';
  /** Point emitters have no spatial extent. */
  readonly radius: 0;
  readonly direction: TerraEmitterVec3;
}

export interface TerraSphereEmitterConfig extends TerraEmitterCommon {
  readonly shape: 'sphere';
  /** Samples position uniformly from the sphere volume and velocity radially outward. */
  readonly radius: number;
}

export interface TerraConeEmitterConfig extends TerraEmitterCommon {
  readonly shape: 'cone';
  /** Spawn positions are sampled uniformly over a disk perpendicular to direction. */
  readonly radius: number;
  readonly direction: TerraEmitterVec3;
  /** Cone half-angle in radians, in [0, PI]. */
  readonly coneAngleRadians: number;
}

export type TerraParticleEmitterConfig =
  | TerraPointEmitterConfig
  | TerraSphereEmitterConfig
  | TerraConeEmitterConfig;

export interface TerraParticleSpawnSample {
  readonly emissionId: number;
  readonly position: TerraEmitterVec3;
  readonly velocity: TerraEmitterVec3;
  readonly speed: number;
  readonly lifetime: number;
}

export interface TerraParticleEmitter {
  readonly config: TerraParticleEmitterConfig;
  /** Sampling is stateless: the same (seed, emissionId) always returns the same sample. */
  sample(emissionId: number): TerraParticleSpawnSample;
}

export class TerraParticleEmitterConfigError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraParticleEmitterConfigError'; }
}

const MAX_SEED = 0xffff_ffff;
const MAX_ORIGIN_COMPONENT = 1_000_000;
const MAX_RADIUS = 1_000;
const MAX_SPEED = 10_000;
const MIN_LIFETIME = 0.001;
const MAX_LIFETIME = 3_600;
const TWO_PI = Math.PI * 2;

type RecordValue = Record<string, unknown>;

function asRecord(value: unknown, label: string): RecordValue {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new TerraParticleEmitterConfigError(`${label} must be an object`);
  }
  return value as RecordValue;
}

function boundedNumber(value: unknown, label: string, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
    throw new TerraParticleEmitterConfigError(`${label} must be finite and in [${min}, ${max}]`);
  }
  return value;
}

function readVec3(value: unknown, label: string, componentLimit?: number): TerraEmitterVec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraParticleEmitterConfigError(`${label} must be a 3-component vector`);
  }
  const max = componentLimit ?? Number.MAX_VALUE;
  const vector = [
    boundedNumber(value[0], `${label}[0]`, -max, max),
    boundedNumber(value[1], `${label}[1]`, -max, max),
    boundedNumber(value[2], `${label}[2]`, -max, max),
  ] as const;
  return Object.freeze(vector);
}

function normalizeDirection(value: unknown, label: string): TerraEmitterVec3 {
  const vector = readVec3(value, label, MAX_ORIGIN_COMPONENT);
  const length = Math.hypot(vector[0], vector[1], vector[2]);
  if (!(length > 1e-8) || !Number.isFinite(length)) {
    throw new TerraParticleEmitterConfigError(`${label} must be a non-zero finite direction`);
  }
  return Object.freeze([vector[0] / length, vector[1] / length, vector[2] / length]);
}

function readRange(value: unknown, label: string, min: number, max: number): TerraEmitterRange {
  const record = asRecord(value, label);
  const rangeMin = boundedNumber(record.min, `${label}.min`, min, max);
  const rangeMax = boundedNumber(record.max, `${label}.max`, min, max);
  if (rangeMin > rangeMax) {
    throw new TerraParticleEmitterConfigError(`${label}.min must be <= ${label}.max`);
  }
  return Object.freeze({ min: rangeMin, max: rangeMax });
}

/** Validates and snapshots a bounded configuration; returned vectors/ranges are immutable copies. */
export function validateTerraParticleEmitterConfig(value: unknown): TerraParticleEmitterConfig {
  const input = asRecord(value, 'emitter config');
  const seed = boundedNumber(input.seed, 'seed', 0, MAX_SEED);
  if (!Number.isSafeInteger(seed)) throw new TerraParticleEmitterConfigError('seed must be an unsigned 32-bit integer');
  const origin = readVec3(input.origin, 'origin', MAX_ORIGIN_COMPONENT);
  const speed = readRange(input.speed, 'speed', 0, MAX_SPEED);
  const lifetime = readRange(input.lifetime, 'lifetime', MIN_LIFETIME, MAX_LIFETIME);
  const shape = input.shape;

  if (shape === 'point') {
    if (input.radius !== 0) throw new TerraParticleEmitterConfigError('point emitter radius must be exactly zero');
    return Object.freeze({
      seed,
      shape,
      origin,
      speed,
      lifetime,
      radius: 0 as const,
      direction: normalizeDirection(input.direction, 'direction'),
    });
  }
  if (shape === 'sphere') {
    return Object.freeze({
      seed,
      shape,
      origin,
      speed,
      lifetime,
      radius: boundedNumber(input.radius, 'radius', 0, MAX_RADIUS),
    });
  }
  if (shape === 'cone') {
    return Object.freeze({
      seed,
      shape,
      origin,
      speed,
      lifetime,
      radius: boundedNumber(input.radius, 'radius', 0, MAX_RADIUS),
      direction: normalizeDirection(input.direction, 'direction'),
      coneAngleRadians: boundedNumber(input.coneAngleRadians, 'coneAngleRadians', 0, Math.PI),
    });
  }
  throw new TerraParticleEmitterConfigError('shape must be "point", "sphere", or "cone"');
}

function createRandom(seed: number, emissionId: number): () => number {
  let state = (seed ^ Math.imul((emissionId + 1) >>> 0, 0x9e3779b9)) >>> 0;
  if (state === 0) state = 0x6d2b79f5;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x1_0000_0000;
  };
}

function addScaled(a: TerraEmitterVec3, b: TerraEmitterVec3, scale: number): TerraEmitterVec3 {
  return [a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale];
}

function normalize(value: TerraEmitterVec3): TerraEmitterVec3 {
  const length = Math.hypot(value[0], value[1], value[2]);
  return [value[0] / length, value[1] / length, value[2] / length];
}

function sampleSphereDirection(random: () => number): TerraEmitterVec3 {
  const z = random() * 2 - 1;
  const angle = random() * TWO_PI;
  const planar = Math.sqrt(Math.max(0, 1 - z * z));
  return [planar * Math.cos(angle), planar * Math.sin(angle), z];
}

function coneBasis(axis: TerraEmitterVec3): { tangent: TerraEmitterVec3; bitangent: TerraEmitterVec3 } {
  const reference: TerraEmitterVec3 = Math.abs(axis[2]) < 0.999
    ? [0, 0, 1]
    : [0, 1, 0];
  const cross: TerraEmitterVec3 = [
    reference[1] * axis[2] - reference[2] * axis[1],
    reference[2] * axis[0] - reference[0] * axis[2],
    reference[0] * axis[1] - reference[1] * axis[0],
  ];
  const tangent = normalize(cross);
  const bitangent: TerraEmitterVec3 = [
    axis[1] * tangent[2] - axis[2] * tangent[1],
    axis[2] * tangent[0] - axis[0] * tangent[2],
    axis[0] * tangent[1] - axis[1] * tangent[0],
  ];
  return { tangent, bitangent };
}

function sampleValidated(config: TerraParticleEmitterConfig, emissionId: number): TerraParticleSpawnSample {
  if (!Number.isSafeInteger(emissionId) || emissionId < 0 || emissionId > MAX_SEED) {
    throw new TerraParticleEmitterConfigError('emissionId must be an unsigned 32-bit integer');
  }
  const random = createRandom(config.seed, emissionId);
  let position: TerraEmitterVec3;
  let direction: TerraEmitterVec3;

  if (config.shape === 'point') {
    position = config.origin;
    direction = config.direction;
  } else if (config.shape === 'sphere') {
    const surfaceDirection = sampleSphereDirection(random);
    const radialDistance = config.radius * Math.cbrt(random());
    position = addScaled(config.origin, surfaceDirection, radialDistance);
    direction = surfaceDirection;
  } else {
    const { tangent, bitangent } = coneBasis(config.direction);
    const cosTheta = 1 - random() * (1 - Math.cos(config.coneAngleRadians));
    const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
    const azimuth = random() * TWO_PI;
    const tangentScale = Math.cos(azimuth) * sinTheta;
    const bitangentScale = Math.sin(azimuth) * sinTheta;
    direction = normalize([
      config.direction[0] * cosTheta + tangent[0] * tangentScale + bitangent[0] * bitangentScale,
      config.direction[1] * cosTheta + tangent[1] * tangentScale + bitangent[1] * bitangentScale,
      config.direction[2] * cosTheta + tangent[2] * tangentScale + bitangent[2] * bitangentScale,
    ]);

    const diskRadius = config.radius * Math.sqrt(random());
    const diskAngle = random() * TWO_PI;
    position = addScaled(
      addScaled(config.origin, tangent, diskRadius * Math.cos(diskAngle)),
      bitangent,
      diskRadius * Math.sin(diskAngle),
    );
  }

  const speed = config.speed.min + random() * (config.speed.max - config.speed.min);
  const lifetime = config.lifetime.min + random() * (config.lifetime.max - config.lifetime.min);
  return Object.freeze({
    emissionId,
    position: Object.freeze(position) as TerraEmitterVec3,
    velocity: Object.freeze([
      direction[0] * speed,
      direction[1] * speed,
      direction[2] * speed,
    ]) as TerraEmitterVec3,
    speed,
    lifetime,
  });
}

export function createTerraParticleEmitter(config: unknown): TerraParticleEmitter {
  const validatedConfig = validateTerraParticleEmitterConfig(config);
  return Object.freeze({
    config: validatedConfig,
    sample(emissionId: number): TerraParticleSpawnSample {
      return sampleValidated(validatedConfig, emissionId);
    },
  });
}

/** Convenience sampler that validates config for each call; prefer createTerraParticleEmitter for batches. */
export function sampleTerraParticleSpawn(
  config: unknown,
  emissionId: number,
): TerraParticleSpawnSample {
  return createTerraParticleEmitter(config).sample(emissionId);
}
