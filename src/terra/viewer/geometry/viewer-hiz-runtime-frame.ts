import type { PreparedGltfClusterScene } from '../../gltf/gltf-cluster-scene.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  bindViewerHiZGltfClustersToDrawItems,
  type ViewerHiZClusterDrawBinding,
  type ViewerHiZViewerDrawItemLike,
} from './viewer-hiz-draw-bindings.ts';
import type { ViewerHiZGltfClusterAdapter, ViewerHiZGltfClusterUpdate } from './viewer-hiz-gltf-cluster-adapter.ts';
import type { ViewerHiZStaticDepthDraw } from './viewer-hiz-depth-prepass.ts';

export class ViewerHiZRuntimeFrameError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZRuntimeFrameError';
  }
}

export interface ViewerHiZRuntimeDrawItemLike extends ViewerHiZViewerDrawItemLike {
  readonly primitive: StaticPrimitive;
  readonly instance: ViewerHiZViewerDrawItemLike['instance'] & {
    readonly node: { readonly worldMatrix: ArrayLike<number> };
    readonly mirrored?: boolean;
  };
  readonly geometry: ViewerHiZViewerDrawItemLike['geometry'] & {
    readonly indexBuffer: GPUBuffer;
    readonly indexCount: number;
  };
  readonly material: ViewerHiZViewerDrawItemLike['material'] & {
    readonly doubleSided: boolean;
    readonly hasNormalMap?: boolean;
  };
  readonly skinningDeformer?: unknown;
  readonly skinningPntDeformer?: unknown;
  readonly morphDeformer?: unknown;
  readonly attributeAwareLod?: unknown;
}

export interface ViewerHiZRuntimeFrameInput<TDrawItem extends ViewerHiZRuntimeDrawItemLike> {
  readonly prepared: PreparedGltfClusterScene;
  readonly clusterAdapter: ViewerHiZGltfClusterAdapter;
  readonly drawItems: readonly TDrawItem[];
  readonly packedIndexBuffers: ReadonlyMap<number, GPUBuffer>;
  /** Exact same current matrix values must be written to the color scene uniforms and passed here. */
  readonly clipFromWorld: ArrayLike<number>;
  /** Use the viewer's own resolver so material/shadow/double-sided variants remain authoritative. */
  readonly pipelineForDrawItem: (item: TDrawItem) => GPURenderPipeline;
  /** Viewer main geometry layout is Float32x3 POSITION at byte offset zero in a 64-byte stride. */
  readonly vertexStrideBytes: number;
  readonly maxDrawItems?: number;
}

export interface ViewerHiZRuntimeColorDraw<TDrawItem extends ViewerHiZRuntimeDrawItemLike> {
  readonly drawItem: TDrawItem;
  readonly pipeline: GPURenderPipeline;
  readonly modelMatrix: Float32Array;
}

export type ViewerHiZRuntimeFrameResult<TDrawItem extends ViewerHiZRuntimeDrawItemLike> =
  | {
      readonly state: 'ready';
      readonly clipFromWorld: Float32Array;
      /** One copied transform per node; caller must use these same snapshots for color uniform writes. */
      readonly modelMatricesByNode: ReadonlyMap<number, Float32Array>;
      readonly depthDraws: readonly ViewerHiZStaticDepthDraw[];
      readonly adapterUpdate: ViewerHiZGltfClusterUpdate;
      /** Visible per-cluster bindings only; commandIndex/indirect offsets retain original stable indices. */
      readonly clusterBindings: readonly ViewerHiZClusterDrawBinding<TDrawItem>[];
      readonly colorDraws: readonly ViewerHiZRuntimeColorDraw<TDrawItem>[];
    }
  | {
      readonly state: 'fallback';
      readonly reason:
        | 'invalid-input'
        | 'draw-count-cap'
        | 'invalid-camera-matrix'
        | 'invalid-draw-item'
        | 'unsupported-deformation'
        | 'unsupported-material'
        | 'unsupported-geometry-layout'
        | 'node-mismatch'
        | 'transform-mismatch'
        | 'invalid-transform'
        | 'pipeline-unavailable'
        | 'cluster-adapter-fallback'
        | 'cluster-binding-fallback';
    };

const DEFAULT_MAX_DRAW_ITEMS = 16_384;
const VIEWER_POSITION_STRIDE_BYTES = 64;

function fallback<TDrawItem extends ViewerHiZRuntimeDrawItemLike>(
  reason: Extract<ViewerHiZRuntimeFrameResult<TDrawItem>, { state: 'fallback' }>['reason'],
): ViewerHiZRuntimeFrameResult<TDrawItem> {
  return Object.freeze({ state: 'fallback', reason });
}

function copyMatrix(source: ArrayLike<number>): Float32Array | undefined {
  if (!source || typeof source.length !== 'number' || source.length !== 16) return undefined;
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = Number(source[index]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) return undefined;
    result[index] = rounded;
  }
  return result;
}

function isAffine(matrix: Float32Array): boolean {
  const epsilon = 1e-5;
  return Math.abs(matrix[3]!) <= epsilon && Math.abs(matrix[7]!) <= epsilon &&
    Math.abs(matrix[11]!) <= epsilon && Math.abs(matrix[15]! - 1) <= epsilon;
}

function determinant3x3(matrix: Float32Array): number {
  const a = matrix[0]!, b = matrix[4]!, c = matrix[8]!;
  const d = matrix[1]!, e = matrix[5]!, f = matrix[9]!;
  const g = matrix[2]!, h = matrix[6]!, i = matrix[10]!;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

function sameMatrix(left: Float32Array, right: Float32Array): boolean {
  for (let index = 0; index < 16; index += 1) if (left[index] !== right[index]) return false;
  return true;
}

function gpuObject(value: unknown): value is object {
  return value !== null && typeof value === 'object';
}

/**
 * Captures the exact camera and static direct-draw transform/resource mapping
 * needed by depth prepass + Hi-Z indirect rendering. The returned camera and
 * node matrices are snapshots; callers must use the same arrays when writing
 * the color scene/model uniforms for this frame. Run after animation/node world
 * transforms are updated and before any render-pass encoding.
 *
 * This helper intentionally rejects deformation and LOD draw items. The depth
 * prepass uses the viewer's unchanged 64-byte source vertex layout; the cluster
 * index buffers address those same source vertices. Material/pipeline identity
 * is retained from the viewer item and viewer pipeline resolver.
 */
export function prepareViewerHiZRuntimeFrame<TDrawItem extends ViewerHiZRuntimeDrawItemLike>(
  input: ViewerHiZRuntimeFrameInput<TDrawItem>,
): ViewerHiZRuntimeFrameResult<TDrawItem> {
  if (!input || typeof input !== 'object' || !input.prepared || !input.clusterAdapter ||
      !Array.isArray(input.drawItems) || !input.packedIndexBuffers ||
      typeof input.pipelineForDrawItem !== 'function') return fallback('invalid-input');
  const maxDrawItems = input.maxDrawItems ?? DEFAULT_MAX_DRAW_ITEMS;
  if (!Number.isSafeInteger(maxDrawItems) || maxDrawItems <= 0 || input.drawItems.length > maxDrawItems) {
    return fallback('draw-count-cap');
  }
  if (input.vertexStrideBytes !== VIEWER_POSITION_STRIDE_BYTES) return fallback('unsupported-geometry-layout');

  const clipFromWorld = copyMatrix(input.clipFromWorld);
  if (!clipFromWorld) return fallback('invalid-camera-matrix');

  const nodeMatrices = new Map<number, Float32Array>();
  const depthDraws: ViewerHiZStaticDepthDraw[] = [];
  const colorDraws: ViewerHiZRuntimeColorDraw<TDrawItem>[] = [];

  for (const item of input.drawItems) {
    if (!item || typeof item !== 'object' || !item.instance || !item.geometry || !item.material ||
        !Number.isSafeInteger(item.instance.nodeIndex) || item.instance.nodeIndex < 0 ||
        !item.instance.node || !item.primitive) return fallback('invalid-draw-item');
    if (!item.instance.visible) continue;
    if (item.skinningDeformer || item.skinningPntDeformer || item.morphDeformer || item.attributeAwareLod) {
      return fallback('unsupported-deformation');
    }
    if (item.material.alphaMode !== 'OPAQUE') return fallback('unsupported-material');
    if (!gpuObject(item.geometry.vertexBuffer) || !gpuObject(item.geometry.indexBuffer) ||
        !gpuObject(item.material.materialBindGroup) || !gpuObject(item.instance.modelBindGroup) ||
        !Number.isSafeInteger(item.geometry.indexCount) || item.geometry.indexCount <= 0 ||
        item.geometry.indexCount % 3 !== 0) return fallback('invalid-draw-item');

    const sceneNode = input.prepared.scene.getNode(item.instance.nodeIndex);
    if (sceneNode !== item.instance.node) return fallback('node-mismatch');

    const modelMatrix = copyMatrix(item.instance.node.worldMatrix);
    if (!modelMatrix || !isAffine(modelMatrix)) return fallback('invalid-transform');
    const determinant = determinant3x3(modelMatrix);
    if (!Number.isFinite(determinant) || determinant === 0) return fallback('invalid-transform');
    if (item.instance.mirrored !== undefined && item.instance.mirrored !== (determinant < 0)) {
      return fallback('transform-mismatch');
    }
    const previous = nodeMatrices.get(item.instance.nodeIndex);
    if (previous && !sameMatrix(previous, modelMatrix)) return fallback('transform-mismatch');
    if (!previous) nodeMatrices.set(item.instance.nodeIndex, modelMatrix);

    let pipeline: GPURenderPipeline;
    try {
      pipeline = input.pipelineForDrawItem(item);
    } catch {
      return fallback('pipeline-unavailable');
    }
    if (!gpuObject(pipeline)) return fallback('pipeline-unavailable');

    colorDraws.push(Object.freeze({ drawItem: item, pipeline, modelMatrix }));
    depthDraws.push(Object.freeze({
      visible: true,
      alphaMode: 'OPAQUE',
      doubleSided: item.material.doubleSided,
      vertexBuffer: item.geometry.vertexBuffer,
      indexBuffer: item.geometry.indexBuffer,
      indexFormat: 'uint32',
      indexCount: item.geometry.indexCount,
      modelMatrix,
    }));
  }

  const adapterUpdate = input.clusterAdapter.updateWorldBounds();
  if (adapterUpdate.state !== 'ready') return fallback('cluster-adapter-fallback');
  const mapped = bindViewerHiZGltfClustersToDrawItems(
    input.prepared,
    adapterUpdate,
    input.drawItems,
    input.packedIndexBuffers,
  );
  if (mapped.state !== 'ready') return fallback('cluster-binding-fallback');

  const visibleBindings = mapped.bindings.filter((binding) => binding.drawItem.instance.visible);
  if (visibleBindings.some((binding) => !nodeMatrices.has(binding.cluster.nodeIndex))) {
    return fallback('node-mismatch');
  }

  return Object.freeze({
    state: 'ready',
    clipFromWorld,
    modelMatricesByNode: nodeMatrices,
    depthDraws: Object.freeze(depthDraws),
    adapterUpdate,
    clusterBindings: Object.freeze(visibleBindings),
    colorDraws: Object.freeze(colorDraws),
  });
}
