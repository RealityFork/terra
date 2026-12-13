import type { TerraSceneInstanceHandle } from './static-renderer-mixed-scene.ts';
import type { TerraProgrammaticInstanceHandle } from '../../scene/programmatic-instances.ts';
import { pickStaticSceneRay } from '../../interaction/scene-ray-picking.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';

/** Geometric source-mesh hit. Use the handle to retain mutable instance identity across edits. */
export interface TerraStaticGlbRendererPickHit {
  readonly instanceIndex: number; readonly nodeIndex: number;
  readonly programmaticHandle?: TerraProgrammaticInstanceHandle;
  readonly sceneInstanceHandle?: TerraSceneInstanceHandle;
  readonly meshIndex: number; readonly primitiveIndex: number; readonly triangleIndex: number;
  readonly distance: number; readonly point: readonly [number, number, number];
  readonly barycentric: readonly [number, number, number];
}

interface PickDraw {
  readonly primitive: StaticPrimitive;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly doubleSided: boolean;
  readonly blend: boolean;
  readonly instance: StaticSceneGLB['scene']['meshInstances'][number];
}
export interface TerraStaticRendererPickScene {
  readonly parsed: StaticSceneGLB;
  readonly scene: StaticSceneGLB['scene'];
  readonly draws: readonly PickDraw[];
  readonly worldOverrides: ReadonlyMap<PickDraw['instance'], Float32Array>;
  readonly morphSkin?: unknown;
}
const MAX_TRIANGLE_INSTANCES = 1_000_000;
const MAX_VERTEX_INSTANCES = 4_000_000;
const MAX_WORKING_BYTES = 32 * 1024 * 1024;

export type TerraStaticPrimitiveBounds = readonly [number, number, number, number, number, number];
type Bounds = TerraStaticPrimitiveBounds;
// Renderer-owned source geometry is immutable for the lifetime of its scene.
const localBounds = new WeakMap<StaticPrimitive, Bounds>();

export function primitiveBounds(primitive: StaticPrimitive): Bounds | undefined {
  const cached = localBounds.get(primitive);
  if (cached) return cached;
  const positions = primitive.positions;
  if (!positions.length || positions.length % 3 !== 0) return undefined;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]!, y = positions[i + 1]!, z = positions[i + 2]!;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return undefined;
    minX = Math.min(minX, x); minY = Math.min(minY, y); minZ = Math.min(minZ, z);
    maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); maxZ = Math.max(maxZ, z);
  }
  const bounds: Bounds = [minX, minY, minZ, maxX, maxY, maxZ];
  localBounds.set(primitive, bounds);
  return bounds;
}

/** Only reject proven misses; numerical uncertainty leaves the exact picker in control. */
function mayHitBounds(bounds: Bounds, matrix: ArrayLike<number>, origin: readonly number[], direction: readonly number[]): boolean {
  if (!matrix || matrix.length !== 16 || matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1 ||
      Array.from(matrix).some(value => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) return true;
  let near = 0, far = Infinity;
  for (let axis = 0; axis < 3; axis++) {
    const a = matrix[axis]!, b = matrix[4 + axis]!, c = matrix[8 + axis]!, translation = matrix[12 + axis]!;
    if (![a, b, c, translation].every(Number.isFinite)) return true;
    const x0 = a * bounds[0], x1 = a * bounds[3];
    const y0 = b * bounds[1], y1 = b * bounds[4];
    const z0 = c * bounds[2], z1 = c * bounds[5];
    const scale = Math.max(1, Math.abs(translation) + Math.max(Math.abs(x0), Math.abs(x1)) +
      Math.max(Math.abs(y0), Math.abs(y1)) + Math.max(Math.abs(z0), Math.abs(z1)));
    // Includes the triangle picker's barycentric tolerance and arithmetic error.
    const margin = scale * 1e-10;
    const min = translation + Math.min(x0, x1) + Math.min(y0, y1) + Math.min(z0, z1) - margin;
    const max = translation + Math.max(x0, x1) + Math.max(y0, y1) + Math.max(z0, z1) + margin;
    if (!Number.isFinite(min) || !Number.isFinite(max)) return true;
    const component = direction[axis]!, point = origin[axis]!;
    if (component === 0) {
      if (point < min || point > max) return false;
      continue;
    }
    const t0 = (min - point) / component, t1 = (max - point) / component;
    if (!Number.isFinite(t0) || !Number.isFinite(t1)) return true;
    near = Math.max(near, Math.min(t0, t1));
    far = Math.min(far, Math.max(t0, t1));
    if (far < near) return false;
  }
  return true;
}

function vector(value: ArrayLike<number>, label: string): [number, number, number] {
  if (!value || typeof value !== 'object' || value.length !== 3) throw new TerraStaticGlbRendererError(label + ' must contain three finite values');
  const result = Array.from(value, component => {
    if (typeof component !== 'number' || !Number.isFinite(component) || !Number.isFinite(Math.fround(component))) {
      throw new TerraStaticGlbRendererError(label + ' must contain three finite Float32 values');
    }
    return Math.fround(component);
  });
  return result as [number, number, number];
}

/** Bounded CPU query against selected source geometry; GPU LOD is intentionally not sampled. */
export function pickTerraStaticRendererScene(
  scene: TerraStaticRendererPickScene | undefined, origin: ArrayLike<number>, direction: ArrayLike<number>,
): TerraStaticGlbRendererPickHit | null {
  if (scene?.morphSkin) throw new TerraStaticGlbRendererError('Ray picking does not support morph+skin geometry');
  const indices = new Map(scene?.scene.meshInstances.map((instance, index) => [instance, index]));
  return pickTerraSourceDraws(scene?.draws ?? [], origin, direction,
    draw => !draw.blend && (draw.primitive.materialIndex === undefined || scene!.parsed.materials[draw.primitive.materialIndex]?.alphaMode === 'OPAQUE'),
    draw => scene!.worldOverrides.get(draw.instance) ?? draw.instance.node.worldMatrix,
    draw => ({ instanceIndex: indices.get(draw.instance)!, nodeIndex: draw.instance.nodeIndex }));
}

export function pickTerraSourceDraws<T extends Pick<PickDraw, 'primitive' | 'doubleSided' | 'meshIndex' | 'primitiveIndex'>>(
  draws: readonly T[], origin: ArrayLike<number>, direction: ArrayLike<number>, isOpaque: (draw: T) => boolean,
  matrixFor: (draw: T, index: number) => ArrayLike<number>,
  identify: (draw: T, index: number) => Pick<TerraStaticGlbRendererPickHit, 'nodeIndex' | 'instanceIndex' | 'sceneInstanceHandle'>,
): TerraStaticGlbRendererPickHit | null {
  const rayOrigin = vector(origin, 'ray origin'), rayDirection = vector(direction, 'ray direction');
  if (!(Math.hypot(...rayDirection) > 0)) throw new TerraStaticGlbRendererError('ray direction must be nonzero');
  let triangles = 0, vertices = 0;
  for (const draw of draws) {
    if (!isOpaque(draw)) {
      throw new TerraStaticGlbRendererError('Ray picking supports OPAQUE materials only');
    }
    triangles += draw.primitive.indices.length / 3;
    vertices += draw.primitive.positions.length / 3;
    if (!Number.isSafeInteger(triangles) || triangles > MAX_TRIANGLE_INSTANCES ||
        !Number.isSafeInteger(vertices) || vertices > MAX_VERTEX_INSTANCES ||
        draw.primitive.positions.byteLength * 2 > MAX_WORKING_BYTES) {
      throw new TerraStaticGlbRendererError('Ray picking scene exceeds triangle or vertex work limits');
    }
  }
  const objects = draws.flatMap((draw, index) => {
    const worldMatrix = matrixFor(draw, index);
    const bounds = primitiveBounds(draw.primitive);
    if (bounds && !mayHitBounds(bounds, worldMatrix, rayOrigin, rayDirection)) return [];
    return [{ id: String(index).padStart(12, '0'), positions: draw.primitive.positions, indices: draw.primitive.indices,
      worldMatrix, doubleSided: draw.doubleSided, frontFace: determinant3x3(worldMatrix) < 0 ? 'cw' as const : 'ccw' as const }];
  });
  const hit = pickStaticSceneRay(objects, rayOrigin, rayDirection);
  if (!hit) return null;
  const index = Number(hit.objectId);
  const draw = draws[index]!;
  return Object.freeze({ ...identify(draw, index),
    meshIndex: draw.meshIndex, primitiveIndex: draw.primitiveIndex, triangleIndex: hit.triangleIndex,
    distance: hit.distance, point: Object.freeze([...hit.point]) as unknown as readonly [number, number, number],
    barycentric: Object.freeze([...hit.barycentric]) as unknown as readonly [number, number, number] });
}
