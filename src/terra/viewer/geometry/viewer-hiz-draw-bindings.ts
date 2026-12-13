import type { PreparedGltfClusterScene, PreparedGltfInstanceCluster } from '../../gltf/gltf-cluster-scene.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { ViewerHiZGltfClusterCommand, ViewerHiZGltfClusterUpdate } from './viewer-hiz-gltf-cluster-adapter.ts';

export class ViewerHiZDrawBindingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZDrawBindingError';
  }
}

export interface ViewerHiZViewerDrawItemLike {
  readonly primitive: StaticPrimitive;
  readonly instance: {
    readonly nodeIndex: number;
    readonly visible: boolean;
    readonly modelBindGroup: GPUBindGroup;
  };
  readonly geometry: {
    readonly vertexBuffer: GPUBuffer;
  };
  readonly material: {
    readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
    readonly materialBindGroup: GPUBindGroup;
  };
}

export interface ViewerHiZClusterDrawBinding<TDrawItem extends ViewerHiZViewerDrawItemLike> {
  readonly command: ViewerHiZGltfClusterCommand;
  readonly cluster: PreparedGltfInstanceCluster;
  readonly drawItem: TDrawItem;
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexFormat: 'uint32';
  readonly indexCount: number;
  readonly indirectOffset: number;
}

export type ViewerHiZDrawBindingResult<TDrawItem extends ViewerHiZViewerDrawItemLike> =
  | {
      readonly state: 'ready';
      readonly bindings: readonly ViewerHiZClusterDrawBinding<TDrawItem>[];
    }
  | {
      readonly state: 'fallback';
      readonly reason:
        | 'adapter-fallback'
        | 'command-count-mismatch'
        | 'invalid-command-mapping'
        | 'missing-draw-item'
        | 'ambiguous-draw-item'
        | 'unsupported-material'
        | 'missing-index-buffer'
        | 'invalid-gpu-resource';
      readonly bindings: readonly [];
    };

function fallback<TDrawItem extends ViewerHiZViewerDrawItemLike>(
  reason: Extract<ViewerHiZDrawBindingResult<TDrawItem>, { state: 'fallback' }>['reason'],
): ViewerHiZDrawBindingResult<TDrawItem> {
  return Object.freeze({ state: 'fallback', reason, bindings: Object.freeze([]) as readonly [] });
}

function isGpuObject(value: unknown): value is object {
  return value !== null && typeof value === 'object';
}

/**
 * Joins the existing GLB cluster adapter's indexed commands to viewer draw
 * items and the GPU packed-index buffer for each source primitive. This is a
 * pure mapping step: it uploads nothing and returns no partial binding list.
 *
 * The caller builds sourcePrimitiveIndex → packed cluster index buffer from the
 * already-prepared cluster resources. Each output command keeps the exact
 * node/primitive material and model bind groups, plus the 20-byte indexed
 * indirect argument offset consumed by drawIndexedIndirect().
 */
export function bindViewerHiZGltfClustersToDrawItems<TDrawItem extends ViewerHiZViewerDrawItemLike>(
  prepared: PreparedGltfClusterScene,
  adapterUpdate: ViewerHiZGltfClusterUpdate,
  drawItems: readonly TDrawItem[],
  packedIndexBuffers: ReadonlyMap<number, GPUBuffer>,
): ViewerHiZDrawBindingResult<TDrawItem> {
  if (adapterUpdate.state !== 'ready') return fallback('adapter-fallback');
  if (!prepared || !Array.isArray(prepared.clusters) || !Array.isArray(drawItems) ||
      !packedIndexBuffers || typeof packedIndexBuffers.get !== 'function') {
    return fallback('invalid-command-mapping');
  }
  if (adapterUpdate.commands.length !== prepared.clusters.length) {
    return fallback('command-count-mismatch');
  }

  const itemByNode = new Map<number, Map<StaticPrimitive, TDrawItem>>();
  const duplicateKeys = new Set<number>();
  for (const item of drawItems) {
    if (!item || typeof item !== 'object' || !item.instance || !item.geometry || !item.material ||
        !Number.isSafeInteger(item.instance.nodeIndex) || item.instance.nodeIndex < 0 ||
        !item.primitive || typeof item.primitive !== 'object') {
      return fallback('invalid-gpu-resource');
    }
    let primitives = itemByNode.get(item.instance.nodeIndex);
    if (!primitives) {
      primitives = new Map<StaticPrimitive, TDrawItem>();
      itemByNode.set(item.instance.nodeIndex, primitives);
    }
    if (primitives.has(item.primitive)) {
      duplicateKeys.add(item.instance.nodeIndex);
    } else {
      primitives.set(item.primitive, item);
    }
  }

  const bindings: ViewerHiZClusterDrawBinding<TDrawItem>[] = [];
  for (let index = 0; index < adapterUpdate.commands.length; index += 1) {
    const command = adapterUpdate.commands[index]!;
    const cluster = prepared.clusters[index]!;
    if (!command || command.commandIndex !== index || cluster.commandIndex !== index ||
        command.nodeIndex !== cluster.nodeIndex || command.meshIndex !== cluster.meshIndex ||
        command.sourcePrimitiveIndex !== cluster.primitiveClusters.sourcePrimitiveIndex ||
        command.clusterIndex !== cluster.clusterIndex ||
        command.draw.indexCount !== cluster.indexCount || command.draw.firstIndex !== cluster.firstIndex ||
        command.draw.baseVertex !== 0) {
      return fallback('invalid-command-mapping');
    }
    if (duplicateKeys.has(cluster.nodeIndex)) return fallback('ambiguous-draw-item');
    const item = itemByNode.get(cluster.nodeIndex)?.get(cluster.primitive);
    if (!item) return fallback('missing-draw-item');
    if (item.material.alphaMode !== 'OPAQUE') return fallback('unsupported-material');

    const indexBuffer = packedIndexBuffers.get(cluster.primitiveClusters.sourcePrimitiveIndex);
    if (!isGpuObject(indexBuffer) || !isGpuObject(item.geometry.vertexBuffer) ||
        !isGpuObject(item.material.materialBindGroup) || !isGpuObject(item.instance.modelBindGroup)) {
      return fallback(indexBuffer ? 'invalid-gpu-resource' : 'missing-index-buffer');
    }
    const indirectOffset = index * 20;
    if (!Number.isSafeInteger(indirectOffset) || indirectOffset % 4 !== 0) {
      return fallback('invalid-command-mapping');
    }
    bindings.push(Object.freeze({
      command,
      cluster,
      drawItem: item,
      vertexBuffer: item.geometry.vertexBuffer,
      indexBuffer,
      indexFormat: 'uint32' as const,
      indexCount: cluster.indexCount,
      indirectOffset,
    }));
  }

  return Object.freeze({
    state: 'ready',
    bindings: Object.freeze(bindings),
  });
}
