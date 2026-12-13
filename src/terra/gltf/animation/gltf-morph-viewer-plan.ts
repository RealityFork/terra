import { estimateGltfGpuMorphInstanceBufferBytes } from './gltf-morph-instance.ts';
import type { PreparedGltfGpuMorphPrimitive } from './gltf-morph-gltf-adapter.ts';

const DEFAULT_MAX_INSTANCE_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_TOTAL_GPU_BYTES = 128 * 1024 * 1024;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;

/** One selected-scene draw slot that requires a morph deformer. */
export interface GltfMorphViewerSlot {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number;
  readonly vertexCount: number;
  readonly targetCount: number;
  /** True when the same draw slot is also skinned; morph+skin is unsupported. */
  readonly skinned?: boolean;
}

export interface GltfMorphViewerPlanOptions {
  readonly maxVerticesPerInstance?: number;
  readonly maxTargetsPerInstance?: number;
  readonly maxGpuBytesPerInstance?: number;
  /** Aggregate morph deformer buffer budget across all selected node instances. */
  readonly maxTotalGpuBytes?: number;
}

export interface GltfMorphViewerPlanEntry {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number;
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly gpuBufferBytes: number;
  readonly primitive: PreparedGltfGpuMorphPrimitive;
}

export interface GltfMorphViewerPlan {
  readonly entries: readonly GltfMorphViewerPlanEntry[];
  readonly totalGpuBufferBytes: number;
}

export class GltfMorphViewerPlanError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphViewerPlanError';
  }
}

function validIndex(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfMorphViewerPlanError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function positiveLimit(value: unknown, fallback: number, label: string, allowZero = false): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isSafeInteger(resolved) || resolved < (allowZero ? 0 : 1)) {
    throw new GltfMorphViewerPlanError(label + ' must be a ' + (allowZero ? 'non-negative' : 'positive') + ' safe integer');
  }
  return resolved;
}

function slotKey(value: { readonly meshIndex: number; readonly primitiveIndex: number; readonly nodeIndex: number }): string {
  return value.meshIndex + '/' + value.primitiveIndex + '/' + value.nodeIndex;
}

/**
 * Match every target-bearing scene draw slot to exactly one node-bound adapter
 * result, reject unsupported morph+skin combinations, and preflight aggregate
 * deformer buffer budgets before a viewer creates any GPU resources.
 *
 * This is metadata planning only. It does not allocate or upload GPU resources.
 */
export function planGltfMorphViewerInstances(
  slots: readonly GltfMorphViewerSlot[],
  prepared: readonly PreparedGltfGpuMorphPrimitive[],
  options: GltfMorphViewerPlanOptions = {},
): GltfMorphViewerPlan {
  if (!Array.isArray(slots) || !Array.isArray(prepared)) {
    throw new GltfMorphViewerPlanError('slots and prepared primitives must be arrays');
  }
  if (options === null || typeof options !== 'object') {
    throw new GltfMorphViewerPlanError('options must be an object');
  }

  const maxVertices = positiveLimit(options.maxVerticesPerInstance, DEFAULT_MAX_VERTICES, 'maxVerticesPerInstance');
  const maxTargets = positiveLimit(options.maxTargetsPerInstance, DEFAULT_MAX_TARGETS, 'maxTargetsPerInstance');
  const maxInstanceBytes = positiveLimit(options.maxGpuBytesPerInstance, DEFAULT_MAX_INSTANCE_GPU_BYTES, 'maxGpuBytesPerInstance');
  const maxTotalBytes = positiveLimit(options.maxTotalGpuBytes, DEFAULT_MAX_TOTAL_GPU_BYTES, 'maxTotalGpuBytes', true);

  const slotByKey = new Map<string, GltfMorphViewerSlot>();
  for (let index = 0; index < slots.length; index += 1) {
    const slot = slots[index]!;
    const meshIndex = validIndex(slot.meshIndex, 'slots[' + index + '].meshIndex');
    const primitiveIndex = validIndex(slot.primitiveIndex, 'slots[' + index + '].primitiveIndex');
    const nodeIndex = validIndex(slot.nodeIndex, 'slots[' + index + '].nodeIndex');
    const vertexCount = validIndex(slot.vertexCount, 'slots[' + index + '].vertexCount');
    const targetCount = validIndex(slot.targetCount, 'slots[' + index + '].targetCount');
    if (vertexCount < 1 || targetCount < 1) {
      throw new GltfMorphViewerPlanError('morph slots require positive vertex and target counts');
    }
    const key = slotKey({ meshIndex, primitiveIndex, nodeIndex });
    if (slotByKey.has(key)) throw new GltfMorphViewerPlanError('duplicate scene morph slot ' + key);
    slotByKey.set(key, { ...slot, meshIndex, primitiveIndex, nodeIndex, vertexCount, targetCount });
  }

  const preparedByKey = new Map<string, PreparedGltfGpuMorphPrimitive>();
  for (let index = 0; index < prepared.length; index += 1) {
    const primitive = prepared[index]!;
    const meshIndex = validIndex(primitive.meshIndex, 'prepared[' + index + '].meshIndex');
    const primitiveIndex = validIndex(primitive.primitiveIndex, 'prepared[' + index + '].primitiveIndex');
    if (primitive.nodeIndex === undefined) {
      throw new GltfMorphViewerPlanError('prepared morph entries require an explicit nodeIndex');
    }
    const nodeIndex = validIndex(primitive.nodeIndex, 'prepared[' + index + '].nodeIndex');
    const key = slotKey({ meshIndex, primitiveIndex, nodeIndex });
    if (preparedByKey.has(key)) throw new GltfMorphViewerPlanError('duplicate prepared morph entry ' + key);
    if (!slotByKey.has(key)) throw new GltfMorphViewerPlanError('prepared morph entry has no selected-scene slot ' + key);
    preparedByKey.set(key, primitive);
  }

  const entries: GltfMorphViewerPlanEntry[] = [];
  let totalGpuBufferBytes = 0;
  for (const [key, slot] of slotByKey) {
    if (slot.skinned) {
      throw new GltfMorphViewerPlanError('morph+skin is unsupported for scene slot ' + key);
    }
    const primitive = preparedByKey.get(key);
    if (primitive === undefined) {
      throw new GltfMorphViewerPlanError('scene morph slot has no prepared source ' + key);
    }
    if (primitive.vertexCount !== slot.vertexCount || primitive.targetCount !== slot.targetCount) {
      throw new GltfMorphViewerPlanError('prepared counts do not match scene slot ' + key);
    }
    if (slot.vertexCount > maxVertices) {
      throw new GltfMorphViewerPlanError('vertex count exceeds maxVerticesPerInstance for ' + key);
    }
    if (slot.targetCount > maxTargets) {
      throw new GltfMorphViewerPlanError('target count exceeds maxTargetsPerInstance for ' + key);
    }

    const gpuBufferBytes = estimateGltfGpuMorphInstanceBufferBytes(slot.vertexCount, slot.targetCount);
    if (gpuBufferBytes > maxInstanceBytes) {
      throw new GltfMorphViewerPlanError('instance buffers exceed maxGpuBytesPerInstance for ' + key);
    }
    totalGpuBufferBytes += gpuBufferBytes;
    if (!Number.isSafeInteger(totalGpuBufferBytes) || totalGpuBufferBytes > maxTotalBytes) {
      throw new GltfMorphViewerPlanError('aggregate morph buffers exceed maxTotalGpuBytes');
    }
    entries.push(Object.freeze({
      meshIndex: slot.meshIndex,
      primitiveIndex: slot.primitiveIndex,
      nodeIndex: slot.nodeIndex,
      vertexCount: slot.vertexCount,
      targetCount: slot.targetCount,
      gpuBufferBytes,
      primitive,
    }));
  }

  if (preparedByKey.size !== entries.length) {
    throw new GltfMorphViewerPlanError('prepared morph entries do not exactly cover scene morph slots');
  }
  return Object.freeze({ entries: Object.freeze(entries), totalGpuBufferBytes });
}
