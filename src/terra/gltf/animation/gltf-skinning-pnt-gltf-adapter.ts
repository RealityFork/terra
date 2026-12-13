import { parseGLB } from '../glb.ts';
import {
  parseSkinnedSceneGLB,
  type GltfSkinnedMeshInstance,
  type GltfSkinnedPrimitive,
  type GltfSkinnedSceneOptions,
  type ImportedGltfSkinnedScene,
} from './gltf-skinned-scene.ts';
import {
  createGltfGpuSkinningPntInstance,
  skinPntAttributesCpu,
  type GltfGpuSkinningPntDrawBuffers,
  type GltfGpuSkinningPntInstance,
  type GltfGpuSkinningPntOptions,
  type GltfGpuSkinningPntSource,
} from './gltf-skinning-pnt.ts';
import type { GltfGpuMorphPntPassSetup } from './gltf-morph-pnt-fail-closed.ts';

const DEFAULT_MAX_GLB_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_TRACKED_CPU_BYTES = 96 * 1024 * 1024;
const DEFAULT_MAX_JOINTS = 256;
const DEFAULT_MAX_NODES = 8192;
const DEFAULT_MAX_PRIMITIVES = 256;

export class GltfSkinningPntGlbError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSkinningPntGlbError';
  }
}

export interface GltfSkinningPntGlbOptions {
  /** Required node binding; ambiguous scenes are never resolved by first match. */
  readonly nodeIndex: number;
  readonly primitiveIndex: number;
  readonly drawArgs: GltfGpuSkinningPntOptions['drawArgs'];
  /** Input container byte limit. Caller-owned input storage is outside the retained CPU budget. */
  readonly maxGlbBytes?: number;
  /**
   * Aggregate tracked-cap split across decoded accessor cache, retained scene primitive
   * arrays, and the P/N/T instance's retained snapshots. JSON/BIN input, inverse-bind and
   * animation helper allocations, transient parser copies, JS objects, and GPU driver
   * overhead are excluded; maxGlbBytes and structural caps bound their source input.
   */
  readonly maxTrackedCpuBytes?: number;
  readonly maxGpuBufferBytes?: number;
  readonly maxJointCount?: number;
  readonly maxNodeCount?: number;
  readonly maxPrimitiveCount?: number;
  readonly sceneIndex?: GltfSkinnedSceneOptions['sceneIndex'];
}

export interface GltfSkinningPntGlbInstance {
  readonly imported: ImportedGltfSkinnedScene;
  readonly meshInstance: GltfSkinnedMeshInstance;
  readonly primitive: GltfSkinnedPrimitive;
  readonly source: GltfGpuSkinningPntSource;
  readonly gpu: GltfGpuSkinningPntInstance;
  readonly trackedCpuBudgetBytes: number;
  readonly meshIndex: number;
  readonly nodeIndex: number;
  readonly primitiveIndex: number;
  /** Current scene pose CPU oracle. Negative, mixed-parity, or unstable frames reject. */
  skinCpu(): ReturnType<typeof skinPntAttributesCpu>;
  /** Compute node-bound joint matrices and submit the complete fail-closed P/N/T draw. */
  submitFrame(
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuSkinningPntDrawBuffers) => void,
  ): void;
  dispose(): void;
}

type RecordValue = Record<string, unknown>;

function isRecord(value: unknown): value is RecordValue {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfSkinningPntGlbError(label + ' must be a positive safe integer');
  }
  return result;
}

function nonNegativeIndex(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfSkinningPntGlbError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function inspectGlbBounds(
  input: ArrayBuffer | Uint8Array,
  limits: { maxJoints: number; maxNodes: number; maxPrimitives: number },
): void {
  const parsed = parseGLB(input);
  const document = parsed.json;
  const nodes = document.nodes;
  const meshes = document.meshes;
  const skins = document.skins;
  if (!Array.isArray(nodes) || nodes.length > limits.maxNodes) {
    throw new GltfSkinningPntGlbError('GLB node count is missing or exceeds maxNodeCount');
  }
  if (!Array.isArray(meshes)) throw new GltfSkinningPntGlbError('GLB meshes must be an array');
  if (!Array.isArray(skins) || skins.length === 0) throw new GltfSkinningPntGlbError('GLB must contain at least one skin');
  let primitiveCount = 0;
  for (let meshIndex = 0; meshIndex < meshes.length; meshIndex += 1) {
    const mesh = meshes[meshIndex];
    if (!isRecord(mesh) || !Array.isArray(mesh.primitives) || mesh.primitives.length === 0) {
      throw new GltfSkinningPntGlbError('mesh ' + meshIndex + ' must contain primitives');
    }
    primitiveCount += mesh.primitives.length;
    if (primitiveCount > limits.maxPrimitives) {
      throw new GltfSkinningPntGlbError('primitive count exceeds maxPrimitiveCount');
    }
  }
  for (let skinIndex = 0; skinIndex < skins.length; skinIndex += 1) {
    const skin = skins[skinIndex];
    if (!isRecord(skin) || !Array.isArray(skin.joints) || skin.joints.length === 0 ||
        skin.joints.length > limits.maxJoints) {
      throw new GltfSkinningPntGlbError('skin ' + skinIndex + ' joint count is missing or exceeds maxJointCount');
    }
  }
}

function assertSource(primitive: GltfSkinnedPrimitive, jointCount: number): GltfGpuSkinningPntSource {
  if (primitive.tangents === null) {
    throw new GltfSkinningPntGlbError('selected primitive must provide TANGENT FLOAT VEC4');
  }
  if (primitive.positions.length === 0 || primitive.positions.length % 3 !== 0 ||
      primitive.normals.length !== primitive.positions.length ||
      primitive.tangents.length !== primitive.vertexCount * 4 ||
      primitive.jointIndices0.length !== primitive.vertexCount * 4 ||
      primitive.weights0.length !== primitive.vertexCount * 4) {
    throw new GltfSkinningPntGlbError('selected primitive P/N/T/JOINTS_0/WEIGHTS_0 counts do not match');
  }
  return {
    positions: primitive.positions,
    normals: primitive.normals,
    tangents: primitive.tangents,
    jointIndices0: primitive.jointIndices0,
    weights0: primitive.weights0,
    jointCount,
  };
}

/**
 * Import one explicitly selected glTF 2.0 skinned mesh node + primitive and
 * create a standalone GPU P/N/T instance. TANGENT.xyz uses the same blended
 * joint linear transform, is projected off the inverse-transpose skinned normal,
 * then normalized. TANGENT.w is preserved only when every active influence has
 * positive parity; negative/mixed parity and singular/ill-conditioned transforms
 * reject before pose upload/submission.
 *
 * The parser's extension/morph rejection defines the core-only input subset.
 * Only JOINTS_0/WEIGHTS_0 are handled; TANGENT must be unnormalized FLOAT VEC4.
 * This module does not handle JOINTS_1/WEIGHTS_1, morph+skin, animation interpolation
 * policy, material/texture rendering, or viewer integration.
 */
export async function createGltfSkinningPntInstanceFromGlb(
  device: GPUDevice,
  input: ArrayBuffer | Uint8Array,
  options: GltfSkinningPntGlbOptions,
): Promise<GltfSkinningPntGlbInstance> {
  const maxGlbBytes = positiveLimit(options.maxGlbBytes, DEFAULT_MAX_GLB_BYTES, 'maxGlbBytes');
  const maxTrackedCpuBytes = positiveLimit(
    options.maxTrackedCpuBytes,
    DEFAULT_MAX_TRACKED_CPU_BYTES,
    'maxTrackedCpuBytes',
  );
  const maxJointCount = positiveLimit(options.maxJointCount, DEFAULT_MAX_JOINTS, 'maxJointCount');
  const maxNodeCount = positiveLimit(options.maxNodeCount, DEFAULT_MAX_NODES, 'maxNodeCount');
  const maxPrimitiveCount = positiveLimit(options.maxPrimitiveCount, DEFAULT_MAX_PRIMITIVES, 'maxPrimitiveCount');
  const nodeIndex = nonNegativeIndex(options.nodeIndex, 'nodeIndex');
  const primitiveIndex = nonNegativeIndex(options.primitiveIndex, 'primitiveIndex');
  const inputBytes = input instanceof Uint8Array ? input.byteLength : input?.byteLength;
  if (typeof inputBytes !== 'number' || inputBytes > maxGlbBytes) {
    throw new GltfSkinningPntGlbError('GLB input is missing or exceeds maxGlbBytes');
  }
  if (maxTrackedCpuBytes < 3) {
    throw new GltfSkinningPntGlbError('maxTrackedCpuBytes must reserve at least one byte for each tracked allocation class');
  }
  inspectGlbBounds(input, { maxJoints: maxJointCount, maxNodes: maxNodeCount, maxPrimitives: maxPrimitiveCount });

  const decodedBytes = Math.floor(maxTrackedCpuBytes / 3);
  const parsedOutputBytes = Math.floor(maxTrackedCpuBytes / 3);
  const pntSnapshotBytes = maxTrackedCpuBytes - decodedBytes - parsedOutputBytes;
  let imported: ImportedGltfSkinnedScene;
  try {
    imported = parseSkinnedSceneGLB(input, {
      sceneIndex: options.sceneIndex,
      maxDecodedBytes: decodedBytes,
      maxOutputBytes: parsedOutputBytes,
    });
  } catch (error) {
    throw new GltfSkinningPntGlbError(error instanceof Error ? error.message : String(error));
  }
  const meshInstance = imported.meshInstances.find((candidate) => candidate.nodeIndex === nodeIndex);
  if (!meshInstance) {
    throw new GltfSkinningPntGlbError('nodeIndex does not resolve to a selected skinned mesh instance');
  }
  const primitive = meshInstance.primitives.find((candidate) => candidate.primitiveIndex === primitiveIndex);
  if (!primitive) {
    throw new GltfSkinningPntGlbError('primitiveIndex does not belong to the selected mesh node');
  }
  const source = assertSource(primitive, meshInstance.skin.joints.length);
  const gpu = await createGltfGpuSkinningPntInstance(device, source, {
    drawArgs: options.drawArgs,
    maxGpuBufferBytes: options.maxGpuBufferBytes,
    maxCpuSnapshotBytes: pntSnapshotBytes,
  });
  let disposed = false;
  const ensureAlive = (): void => {
    if (disposed) throw new GltfSkinningPntGlbError('GLB P/N/T instance is disposed');
  };
  return Object.freeze({
    imported,
    meshInstance,
    primitive,
    source,
    gpu,
    trackedCpuBudgetBytes: maxTrackedCpuBytes,
    meshIndex: meshInstance.meshIndex,
    nodeIndex,
    primitiveIndex,
    skinCpu() {
      ensureAlive();
      return skinPntAttributesCpu(source, imported.computeJointMatrices(meshInstance));
    },
    submitFrame(
      renderPass: GPURenderPassDescriptor,
      setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuSkinningPntDrawBuffers) => void,
    ) {
      ensureAlive();
      gpu.submitFrame(imported.computeJointMatrices(meshInstance), renderPass, setupDrawState);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      gpu.dispose();
    },
  });
}
