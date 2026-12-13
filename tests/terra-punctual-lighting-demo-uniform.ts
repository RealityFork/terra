export interface SceneUniformInput {
  readonly viewProjection: Float32Array;
  readonly lightPositionRange: readonly [number, number, number, number];
  readonly emissionInner: readonly [number, number, number, number];
  readonly colorIntensity: readonly [number, number, number, number];
  readonly mode: 0 | 1 | 2;
  readonly outerAngle: number;
  readonly ambient: number;
}

/** Pack the demo's WGSL Scene struct: mat4 + five vec4 slots = 144 bytes. */
export function packSceneUniform(input: SceneUniformInput): ArrayBuffer {
  if (input.viewProjection.length !== 16 || !Array.from(input.viewProjection).every(Number.isFinite)) {
    throw new RangeError('viewProjection must contain 16 finite values');
  }
  for (const [name, values] of [
    ['lightPositionRange', input.lightPositionRange],
    ['emissionInner', input.emissionInner],
    ['colorIntensity', input.colorIntensity],
  ] as const) {
    if (!values.every(Number.isFinite)) throw new RangeError(`${name} must contain finite values`);
  }
  if (!Number.isInteger(input.mode) || input.mode < 0 || input.mode > 2) throw new RangeError('mode must be 0, 1 or 2');
  if (!Number.isFinite(input.outerAngle) || !Number.isFinite(input.ambient)) throw new RangeError('outerAngle and ambient must be finite');

  const buffer = new ArrayBuffer(144);
  const floats = new Float32Array(buffer);
  const uints = new Uint32Array(buffer);
  floats.set(input.viewProjection, 0);
  floats.set(input.lightPositionRange, 16);
  floats.set(input.emissionInner, 20);
  floats.set(input.colorIntensity, 24);
  uints[28] = input.mode;
  floats[32] = input.outerAngle;
  floats[33] = input.ambient;
  return buffer;
}
