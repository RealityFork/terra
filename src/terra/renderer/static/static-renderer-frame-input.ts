import { finiteF32, matrixF32 } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError, failStaticRenderer as fail } from './static-renderer-error.ts';
import type { DrawPrimitive } from './static-renderer-state.ts';
import type { TerraStaticGlbRenderer, TerraStaticGlbRendererFrame } from './static-glb-renderer.ts';
import { packCameraCutout, type TerraStaticCameraCutout } from './static-renderer-camera-cutout.ts';

export const SCENE_BYTES = 160;
export const DIFFUSE_SH_BYTES = 160;

export function gpuLodPerspectiveReason(
  projection: Float32Array, width: number, height: number, fov: number, near: number,
): string | undefined {
  const close = (a: number, b: number) => Math.abs(a - b) <= 1e-4 * Math.max(1, Math.abs(a), Math.abs(b));
  const zeroIndices = [1, 2, 3, 4, 6, 7, 8, 9, 12, 13, 15];
  if (zeroIndices.some(index => projection[index] !== 0) ||
      projection[11] !== -1 || projection[0]! <= 0 || projection[5]! <= 0 ||
      projection[10]! > -1 || projection[14]! >= 0) {
    return 'GPU LOD requires a centered WebGPU perspective projection';
  }
  const expectedY = 1 / Math.tan(fov / 2);
  const expectedNear = projection[14]! / projection[10]!;
  if (!close(projection[5]!, expectedY) || !close(projection[0]!, expectedY * height / width) ||
      !close(near, expectedNear)) {
    return 'GPU LOD perspective matrix must match viewport, vertical FOV and near plane';
  }
  return undefined;
}

export function snapshotStaticDirectionalLight(light: Parameters<TerraStaticGlbRenderer['renderWithDirectionalShadow']>[1]) {
  if (!light || !light.direction || !light.radiance || light.direction.length !== 3 || light.radiance.length !== 3) {
    throw new TerraStaticGlbRendererError('Directional light requires direction and radiance vectors');
  }
  const direction = Array.from(light.direction, (value, index) => finiteF32(value, 'direction[' + index + ']'));
  const radiance = Array.from(light.radiance, (value, index) => finiteF32(value, 'radiance[' + index + ']'));
  const length = Math.hypot(...direction);
  if (!Number.isFinite(length) || length < 1e-8 || radiance.some(value => value < 0 || value > 10000)) {
    throw new TerraStaticGlbRendererError('Directional light direction must be nonzero and radiance must be in [0, 10000]');
  }
  return { unit: direction.map(value => Math.fround(value / length)), radiance };
}

export function snapshotRendererFrame(frame: TerraStaticGlbRendererFrame): TerraStaticGlbRendererFrame {
  const viewProjectionMatrix = matrixF32(frame.viewProjectionMatrix, 'viewProjectionMatrix');
  const cameraPosition = Object.freeze([
    finiteF32(frame.cameraPosition[0], 'cameraPosition[0]'),
    finiteF32(frame.cameraPosition[1], 'cameraPosition[1]'),
    finiteF32(frame.cameraPosition[2], 'cameraPosition[2]'),
  ]) as readonly [number, number, number];
  const backgroundColorLinear = frame.backgroundColorLinear === undefined ? undefined : snapshotBackgroundColor(frame.backgroundColorLinear);
  return Object.freeze({ viewProjectionMatrix, cameraPosition, ...(backgroundColorLinear ? { backgroundColorLinear } : {}) });
}

export function snapshotBackgroundColor(color: readonly [number, number, number]): readonly [number, number, number] {
  if (!color || color.length !== 3) fail('backgroundColorLinear must contain exactly 3 values');
  const values = Array.from(color, (value, index) => finiteF32(value, 'backgroundColorLinear[' + index + ']'));
  if (values.some(value => value < 0 || value > 65504)) fail('backgroundColorLinear must be within [0, 65504]');
  return Object.freeze(values) as unknown as readonly [number, number, number];
}

export function usesDirectMaterialWithoutDiffuseSh(draw: DrawPrimitive): boolean {
  return draw.usesIorClearcoatPipeline || draw.usesIorSpecularPipeline || draw.usesIorSpecularClearcoatPipeline ||
    draw.usesSheenPipeline || draw.usesLayeredPipeline;
}

export function usesExtendedDirectMaterial(draw: DrawPrimitive): boolean {
  return draw.mappedMaterial !== undefined || usesDirectMaterialWithoutDiffuseSh(draw);
}

export function packSceneUniform(
  viewProjection: Float32Array,
  cameraPosition: readonly [number, number, number],
  light?: { readonly position: readonly [number, number, number]; readonly intensity: readonly [number, number, number] } | null,
  cameraCutout?: TerraStaticCameraCutout,
): Float32Array {
  const data = new Float32Array(SCENE_BYTES / 4);
  data.set(viewProjection, 0);
  data.set([cameraPosition[0], cameraPosition[1], cameraPosition[2], 1], 16);
  if (light === undefined) {
    // Preserve the built-in renderer's existing direct light for baseline render().
    data.set([2, 4, 3, 1000], 20);
    data.set([4, 4, 4, 1], 24);
  } else if (light === null) {
    data.set([0, 0, 0, 0], 20);
    data.set([0, 0, 0, 1], 24);
  } else {
    data.set([light.position[0], light.position[1], light.position[2], 10000], 20);
    data.set([light.intensity[0], light.intensity[1], light.intensity[2], 1], 24);
  }
  if (cameraCutout) packCameraCutout(data, 28, cameraCutout);
  return data;
}
