import { determinant3x3, writeInverseTranspose3x3 } from '../../geometry/normal-transform.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { StaticDrawScene, DrawPrimitive, ProgrammaticInstancePool } from './static-renderer-state.ts';

export const MODEL_BYTES = 144;
// Packed instances append three vec4s: base color, emissive and PBR factors.
export const INSTANCE_MATERIAL_FLOATS = 3 * 4;
export const INSTANCE_MATERIAL_BYTES = MODEL_BYTES + INSTANCE_MATERIAL_FLOATS * Float32Array.BYTES_PER_ELEMENT;

export function finiteF32(value: number, label: string): number {
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new TerraStaticGlbRendererError(label + ' must be a finite Float32 value');
  }
  return Math.fround(value);
}

export function matrixF32(value: ArrayLike<number>, label: string): Float32Array {
  if (value.length !== 16) throw new TerraStaticGlbRendererError(label + ' must contain exactly 16 values');
  const out = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) {
    const item = value[i];
    if (item === undefined) throw new TerraStaticGlbRendererError(label + '[' + i + '] is missing');
    out[i] = finiteF32(item, label + '[' + i + ']');
  }
  return out;
}

export function packModel(model: Float32Array): Float32Array<ArrayBuffer> {
  const out = new Float32Array(MODEL_BYTES / 4);
  packModelInto(model, out);
  return out;
}

export function packModelInto(model: Float32Array, out: Float32Array, cameraCutout = false): void {
  out.set(model, 0);
  writeModelFlags(out, writeInverseTranspose3x3(model, out, 16), cameraCutout);
}

export function writeModelFlags(out: Float32Array, winding: number, cameraCutout: boolean): void {
  out[32] = winding;
  out[33] = Number(cameraCutout);
  out[34] = 0;
  out[35] = 1;
}

export function writeDrawModel(device: GPUDevice, draw: DrawPrimitive, model: Float32Array): void {
  const packed = packModel(model);
  device.queue.writeBuffer(draw.modelBuffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
}

export function flushProgrammaticModels(device: GPUDevice, pool: ProgrammaticInstancePool | undefined): void {
  if (!pool) return;
  for (const [slot, model] of pool.dirtyModels) device.queue.writeBuffer(pool.buffer, slot * pool.stride, model);
  pool.dirtyModels.clear();
}

export function worldTileOffset(
  origin: readonly [number, number, number], frameOrigin?: readonly [number, number, number],
): number[] {
  return origin.map((value, axis) => value - (frameOrigin?.[axis] ?? 0));
}

export function drawModel(scene: StaticDrawScene, draw: DrawPrimitive, offset?: readonly number[]): Float32Array {
  const model = matrixF32(scene.worldOverrides.get(draw.instance) ?? draw.instance.node.worldMatrix, 'mesh instance worldMatrix');
  if (offset) {
    for (let axis = 0; axis < 3; axis += 1) {
      model[12 + axis] = finiteF32(model[12 + axis]! + offset[axis]!, 'World tile translation');
    }
  }
  return model;
}

/** Shared by passes that use the same effective transform and origin in one submission. */
export function prepareDrawModel(
  device: GPUDevice, scene: StaticDrawScene, draw: DrawPrimitive, offset?: readonly number[],
  prepared?: Map<DrawPrimitive, boolean>,
): boolean {
  const cached = prepared?.get(draw);
  if (cached !== undefined) return cached;
  if (draw.preparedModelMirrored !== undefined) return draw.preparedModelMirrored;
  const model = drawModel(scene, draw, offset);
  const mirrored = determinant3x3(model) < 0;
  if (!draw.programmaticHandle) writeDrawModel(device, draw, model);
  prepared?.set(draw, mirrored);
  return mirrored;
}

export function orderedSceneDraws(scene: StaticDrawScene, viewProjection: Float32Array): readonly DrawPrimitive[] {
  return scene.hasBlend ? [
    ...scene.draws.filter(draw => !draw.blend),
    ...scene.draws.filter(draw => draw.blend).map((draw, index) => {
      const m = scene.worldOverrides.get(draw.instance) ?? draw.instance.node.worldMatrix;
      const [x, y, z] = draw.sortCenter;
      const wx = m[0]! * x + m[4]! * y + m[8]! * z + m[12]!;
      const wy = m[1]! * x + m[5]! * y + m[9]! * z + m[13]!;
      const wz = m[2]! * x + m[6]! * y + m[10]! * z + m[14]!;
      const clipZ = viewProjection[2]! * wx + viewProjection[6]! * wy + viewProjection[10]! * wz + viewProjection[14]!;
      const clipW = viewProjection[3]! * wx + viewProjection[7]! * wy + viewProjection[11]! * wz + viewProjection[15]!;
      const depth = clipW > 1e-8 ? clipZ / clipW : NaN;
      return { draw, index, depth };
    }).sort((a, b) => {
      const aValid = Number.isFinite(a.depth);
      const bValid = Number.isFinite(b.depth);
      if (aValid !== bValid) return aValid ? -1 : 1;
      return aValid ? b.depth - a.depth || a.index - b.index : a.index - b.index;
    }).map(item => item.draw),
  ] : scene.draws;
}
