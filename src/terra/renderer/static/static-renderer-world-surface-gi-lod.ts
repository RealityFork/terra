import { floatToHalf, halfToFloat } from '../../gi/atlas.ts';
import { popErrorScopes } from './static-renderer-extension-pipelines.ts';
import type { TerraStaticGpuLodReady, TerraStaticGpuLodSurfaceLevel } from './static-renderer-gpu-lod-scene.ts';
import type { DrawPrimitive } from './static-renderer-state.ts';

const SH_COMPONENTS = 27;
const WORDS_PER_VERTEX = 28;
const UNUSED_VERTEX = 0xffffffff;
export const SURFACE_GI_VERTEX_BYTES = WORDS_PER_VERTEX * Uint16Array.BYTES_PER_ELEMENT;

export interface WorldSurfaceGiLodStreams {
  readonly draws: ReadonlyMap<DrawPrimitive, readonly GPUBuffer[]>;
  readonly gpuBytes: number;
  destroy(): void;
}

/** Average signed irradiance in the source vertices belonging to each collapse group. */
export function projectWorldSurfaceGiLevel(source: Uint16Array, level: TerraStaticGpuLodSurfaceLevel): Uint16Array<ArrayBuffer> {
  const mapping = level.sourceVertexToOutputVertex;
  if (source.length !== mapping.length * WORDS_PER_VERTEX) throw new RangeError('Surface GI vertex mapping differs from the source stream');
  const sums = new Float64Array(level.vertexCount * SH_COMPONENTS);
  const counts = new Uint32Array(level.vertexCount);
  for (let vertex = 0; vertex < mapping.length; vertex++) {
    const output = mapping[vertex]!;
    if (output === UNUSED_VERTEX) continue;
    if (output >= level.vertexCount) throw new RangeError('Surface GI vertex mapping exceeds the reduced stream');
    counts[output]!++;
    for (let channel = 0; channel < SH_COMPONENTS; channel++) {
      sums[output * SH_COMPONENTS + channel]! += halfToFloat(source[vertex * WORDS_PER_VERTEX + channel]!);
    }
  }
  const packed = new Uint16Array(level.vertexCount * WORDS_PER_VERTEX);
  for (let vertex = 0; vertex < level.vertexCount; vertex++) {
    const count = counts[vertex]!;
    if (!count) throw new RangeError('Reduced GI vertex has no source coefficients');
    for (let channel = 0; channel < SH_COMPONENTS; channel++) {
      packed[vertex * WORDS_PER_VERTEX + channel] = floatToHalf(sums[vertex * SH_COMPONENTS + channel]! / count);
    }
  }
  return packed;
}

/** Prepare every reduced stream for the tile before making it eligible for GI with LOD. */
export async function createWorldSurfaceGiLodStreams(
  device: GPUDevice, lod: TerraStaticGpuLodReady, source: ReadonlyMap<DrawPrimitive, Uint16Array<ArrayBuffer>>,
  maxGpuBytes: number, isCurrent: () => boolean,
): Promise<WorldSurfaceGiLodStreams | undefined> {
  const levelsByPrimitive = lod.surfaceGiLevels;
  if (!levelsByPrimitive?.size || !isCurrent()) return undefined;
  let gpuBytes = 0;
  for (const draw of source.keys()) for (const level of levelsByPrimitive.get(draw.primitive) ?? []) {
    const bytes = level.vertexCount * SURFACE_GI_VERTEX_BYTES;
    gpuBytes += bytes;
    if (gpuBytes > maxGpuBytes || bytes > device.limits.maxBufferSize) return undefined;
  }
  if (!gpuBytes) return undefined;

  const draws = new Map<DrawPrimitive, readonly GPUBuffer[]>();
  const owned: GPUBuffer[] = [];
  const destroy = () => {
    for (const buffer of owned.splice(0)) buffer.destroy();
  };
  const scopes = { count: 0 };
  let published = false;
  try {
    device.pushErrorScope('out-of-memory'); scopes.count++;
    device.pushErrorScope('validation'); scopes.count++;
    for (const [draw, coefficients] of source) {
      const levels = levelsByPrimitive.get(draw.primitive);
      if (!levels?.length) continue;
      draws.set(draw, levels.map(level => {
        const packed = projectWorldSurfaceGiLevel(coefficients, level);
        const buffer = device.createBuffer({ label: 'Terra world Surface GI reduced coefficients', size: packed.byteLength,
          usage: GPUBufferUsage.VERTEX, mappedAtCreation: true });
        owned.push(buffer);
        new Uint16Array(buffer.getMappedRange()).set(packed);
        buffer.unmap();
        return buffer;
      }));
    }
    const errors = await popErrorScopes(device, scopes);
    if (errors.some(Boolean) || !isCurrent()) return undefined;
    published = true;
    return { draws, gpuBytes, destroy };
  } catch {
    await popErrorScopes(device, scopes).catch(() => []);
    return undefined;
  } finally {
    if (!published) destroy();
  }
}
