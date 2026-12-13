/**
 * Conservative preflight for the viewer's opt-in GPU skin path.
 *
 * The returned conservative CPU estimate includes decoded skin primitive typed-array payloads,
 * the viewer's Float64 static-attribute copies, per-instance pose palettes and
 * inverse-bind snapshots plus transient matrix validation scratch, per-deformer helper
 * snapshots, and the largest one-at-a-time packed input staging array. GPU bytes
 * include the viewer's shared 64-byte source geometry plus every indirect
 * deformer-owned buffer. It excludes the input GLB/JSON/BIN, parser decode cache,
 * materials/model uniforms, JS object/collection overhead, WebGPU driver
 * allocations, and other viewer features. It is not a tab-wide memory limit.
 */
import type { ImportedGltfSkinnedScene } from '../../gltf/animation/gltf-skinned-scene.ts';

export const VIEWER_SKINNING_DEFAULT_MAX_CPU_BYTES = 64 * 1024 * 1024;
export const VIEWER_SKINNING_DEFAULT_MAX_GPU_BYTES = 128 * 1024 * 1024;
export const VIEWER_SKINNING_DEFAULT_MAX_DEFORMER_SNAPSHOT_BYTES = 16 * 1024 * 1024;

export class ViewerSkinningBudgetError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerSkinningBudgetError';
  }
}

export interface ViewerSkinningBudgetPrimitive {
  /** Stable identifier shared by instances that reference one source mesh primitive. */
  readonly id: string;
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly hasTexcoords0: boolean;
}

export interface ViewerSkinningBudgetSkin {
  /** Stable identifier; multiple mesh instances can share one skin. */
  readonly id: string;
  readonly jointCount: number;
}

export interface ViewerSkinningBudgetInstance {
  readonly skinId: string;
  /** Primitive identifiers referenced by this mesh instance. */
  readonly primitiveIds: readonly string[];
}

export interface ViewerSkinningBudgetOptions {
  readonly maxCpuBytes?: number;
  readonly maxGpuBytes?: number;
  readonly maxDeformerSnapshotBytes?: number;
}

export interface ViewerSkinningBudgetEstimate {
  readonly sourceCpuBytes: number;
  readonly deformerSnapshotCpuBytes: number;
  readonly poseAndInverseBindCpuBytes: number;
  readonly peakPackedStagingCpuBytes: number;
  readonly cpuBytes: number;
  readonly sourceGeometryGpuBytes: number;
  readonly deformerGpuBytes: number;
  readonly gpuBytes: number;
  readonly deformerCount: number;
}

/** Map parsed GLB records to the exact per-scene budget model used by the viewer. */
export function createViewerSkinningBudgetInput(scene: ImportedGltfSkinnedScene): {
  readonly primitives: readonly ViewerSkinningBudgetPrimitive[];
  readonly skins: readonly ViewerSkinningBudgetSkin[];
  readonly instances: readonly ViewerSkinningBudgetInstance[];
} {
  const primitiveIds = new Map<object, string>();
  const primitives = scene.primitives.map((primitive) => {
    const id = `${primitive.meshIndex}:${primitive.primitiveIndex}`;
    primitiveIds.set(primitive, id);
    return Object.freeze({
      id,
      vertexCount: primitive.vertexCount,
      indexCount: primitive.indices.length,
      hasTexcoords0: primitive.texcoords0 !== null,
    });
  });
  const skins = scene.skins.skins.map((skin) => Object.freeze({
    id: String(skin.skinIndex),
    jointCount: skin.joints.length,
  }));
  const instances = scene.meshInstances.map((instance) => Object.freeze({
    skinId: String(instance.skinIndex),
    primitiveIds: Object.freeze(instance.primitives.map((primitive) => {
      const id = primitiveIds.get(primitive);
      if (id === undefined) throw new ViewerSkinningBudgetError('parsed mesh instance references an unknown primitive');
      return id;
    })),
  }));
  return Object.freeze({
    primitives: Object.freeze(primitives),
    skins: Object.freeze(skins),
    instances: Object.freeze(instances),
  });
}

function safeCount(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    throw new ViewerSkinningBudgetError(label + ' must be a positive safe integer');
  }
  return value;
}

function checkedAdd(total: number, value: number, label: string): number {
  const result = total + value;
  if (!Number.isSafeInteger(result)) {
    throw new ViewerSkinningBudgetError(label + ' exceeds the safe integer range');
  }
  return result;
}

function checkedMultiply(a: number, b: number, label: string): number {
  const result = a * b;
  if (!Number.isSafeInteger(result)) {
    throw new ViewerSkinningBudgetError(label + ' exceeds the safe integer range');
  }
  return result;
}

function limit(value: number | undefined, fallback: number, label: string): number {
  const result = value ?? fallback;
  if (!Number.isSafeInteger(result) || result < 0) {
    throw new ViewerSkinningBudgetError(label + ' must be a nonnegative safe integer');
  }
  return result;
}

function dense<T>(values: readonly T[], label: string): void {
  if (!Array.isArray(values) || values.length === 0) {
    throw new ViewerSkinningBudgetError(label + ' must be a nonempty array');
  }
  for (let index = 0; index < values.length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(values, index)) {
      throw new ViewerSkinningBudgetError(label + ' must not be sparse');
    }
  }
}

/**
 * Estimate the owned CPU/GPU payload for one complete skinned viewer scene
 * before any per-instance deformer is allocated. Repeated primitive IDs share
 * source geometry/source CPU arrays, but each instance × primitive pair gets
 * its own snapshot, palette upload, outputs and indirect draw resources.
 */
export function estimateViewerSkinningSceneBudget(
  primitives: readonly ViewerSkinningBudgetPrimitive[],
  skins: readonly ViewerSkinningBudgetSkin[],
  instances: readonly ViewerSkinningBudgetInstance[],
  options: ViewerSkinningBudgetOptions = {},
): ViewerSkinningBudgetEstimate {
  dense(primitives, 'primitives');
  dense(skins, 'skins');
  dense(instances, 'instances');
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new ViewerSkinningBudgetError('options must be an object');
  }
  const maxCpu = limit(options.maxCpuBytes, VIEWER_SKINNING_DEFAULT_MAX_CPU_BYTES, 'maxCpuBytes');
  const maxGpu = limit(options.maxGpuBytes, VIEWER_SKINNING_DEFAULT_MAX_GPU_BYTES, 'maxGpuBytes');
  const maxSnapshot = limit(
    options.maxDeformerSnapshotBytes,
    VIEWER_SKINNING_DEFAULT_MAX_DEFORMER_SNAPSHOT_BYTES,
    'maxDeformerSnapshotBytes',
  );

  const primitiveById = new Map<string, ViewerSkinningBudgetPrimitive>();
  for (let index = 0; index < primitives.length; index += 1) {
    const primitive = primitives[index]!;
    if (!primitive || typeof primitive !== 'object' || typeof primitive.id !== 'string' || primitive.id.length === 0) {
      throw new ViewerSkinningBudgetError('primitives[' + index + '].id must be a nonempty string');
    }
    if (primitiveById.has(primitive.id)) {
      throw new ViewerSkinningBudgetError('primitive IDs must be unique: ' + primitive.id);
    }
    safeCount(primitive.vertexCount, 'primitives[' + index + '].vertexCount');
    safeCount(primitive.indexCount, 'primitives[' + index + '].indexCount');
    if (primitive.indexCount % 3 !== 0) {
      throw new ViewerSkinningBudgetError('primitives[' + index + '].indexCount must describe triangles');
    }
    if (typeof primitive.hasTexcoords0 !== 'boolean') {
      throw new ViewerSkinningBudgetError('primitives[' + index + '].hasTexcoords0 must be boolean');
    }
    primitiveById.set(primitive.id, primitive);
  }

  const skinById = new Map<string, ViewerSkinningBudgetSkin>();
  for (let index = 0; index < skins.length; index += 1) {
    const skin = skins[index]!;
    if (!skin || typeof skin !== 'object' || typeof skin.id !== 'string' || skin.id.length === 0) {
      throw new ViewerSkinningBudgetError('skins[' + index + '].id must be a nonempty string');
    }
    if (skinById.has(skin.id)) throw new ViewerSkinningBudgetError('skin IDs must be unique: ' + skin.id);
    safeCount(skin.jointCount, 'skins[' + index + '].jointCount');
    skinById.set(skin.id, skin);
  }

  let sourceCpuBytes = 0;
  let sourceGeometryGpuBytes = 0;
  for (const primitive of primitives) {
    const vertexBytes = checkedMultiply(primitive.vertexCount, 1, 'vertex count');
    const perVertexSourceCpu = primitive.hasTexcoords0 ? 132 : 108; // parser arrays + Float64 viewer attributes
    sourceCpuBytes = checkedAdd(
      sourceCpuBytes,
      checkedAdd(
        checkedMultiply(vertexBytes, perVertexSourceCpu, 'source primitive CPU bytes'),
        checkedMultiply(primitive.indexCount, 8, 'parser + viewer index CPU bytes'),
        'source primitive CPU bytes',
      ),
      'source CPU bytes',
    );
    sourceGeometryGpuBytes = checkedAdd(
      sourceGeometryGpuBytes,
      checkedAdd(
        checkedMultiply(primitive.vertexCount, 64, 'source interleaved vertex buffer bytes'),
        checkedMultiply(primitive.indexCount, 4, 'source index buffer bytes'),
        'source geometry bytes',
      ),
      'source geometry GPU bytes',
    );
  }

  let poseAndInverseBindCpuBytes = 0;
  for (const skin of skins) {
    // Parsed inverse bind matrices (16×f32) retained once per skin.
    poseAndInverseBindCpuBytes = checkedAdd(
      poseAndInverseBindCpuBytes,
      checkedMultiply(skin.jointCount, 64, 'parsed inverse bind matrix bytes'),
      'pose and inverse-bind CPU bytes',
    );
  }

  let deformerSnapshotCpuBytes = 0;
  let deformerGpuBytes = 0;
  let peakPackedStagingCpuBytes = 0;
  let deformerCount = 0;
  for (let instanceIndex = 0; instanceIndex < instances.length; instanceIndex += 1) {
    const instance = instances[instanceIndex]!;
    if (!instance || typeof instance !== 'object' || typeof instance.skinId !== 'string') {
      throw new ViewerSkinningBudgetError('instances[' + instanceIndex + '].skinId must be a string');
    }
    const skin = skinById.get(instance.skinId);
    if (!skin) throw new ViewerSkinningBudgetError('instances[' + instanceIndex + '] references unknown skin ' + instance.skinId);
    dense(instance.primitiveIds, 'instances[' + instanceIndex + '].primitiveIds');
    const seenPrimitives = new Set<string>();
    // One ViewerSkinPose belongs to this mesh instance, independent of how many
    // primitives share its skin. The 256 B/joint multiplier conservatively includes
    // retained palettes, inverse-bind snapshots, and transient matrix validation scratch.
    poseAndInverseBindCpuBytes = checkedAdd(
      poseAndInverseBindCpuBytes,
      checkedMultiply(skin.jointCount, 256, 'instance pose palettes and update validation scratch bytes'),
      'pose and inverse-bind CPU bytes',
    );
    for (let primitiveIndex = 0; primitiveIndex < instance.primitiveIds.length; primitiveIndex += 1) {
      const primitiveId = instance.primitiveIds[primitiveIndex]!;
      if (typeof primitiveId !== 'string' || seenPrimitives.has(primitiveId)) {
        throw new ViewerSkinningBudgetError('instances[' + instanceIndex + '].primitiveIds must be unique strings');
      }
      seenPrimitives.add(primitiveId);
      const primitive = primitiveById.get(primitiveId);
      if (!primitive) throw new ViewerSkinningBudgetError('instance references unknown primitive ' + primitiveId);

      const vertexCount = primitive.vertexCount;
      const indexCount = primitive.indexCount;
      const snapshotBytes = checkedAdd(
        checkedMultiply(vertexCount, 60, 'deformer snapshot vertex bytes'),
        checkedMultiply(indexCount, 4, 'deformer snapshot index bytes'),
        'deformer snapshot bytes',
      );
      if (snapshotBytes > maxSnapshot) {
        throw new ViewerSkinningBudgetError(
          'deformer snapshot for instance ' + instanceIndex + ' primitive ' + primitiveId +
          ' exceeds the per-deformer limit ' + maxSnapshot,
        );
      }
      deformerSnapshotCpuBytes = checkedAdd(deformerSnapshotCpuBytes, snapshotBytes, 'deformer snapshot CPU bytes');
      // The helper creates one packed xyz→vec4 temporary at a time while the
      // persistent source snapshot remains resident.
      peakPackedStagingCpuBytes = Math.max(
        peakPackedStagingCpuBytes,
        checkedMultiply(vertexCount, 16, 'packed input staging bytes'),
      );

      // Helper-owned storage: 4 vec4 inputs, 2 vec4 outputs, matrices,
      // status/params/draw template/indirect args, and an aligned uint32 index buffer.
      let gpuBytes = checkedMultiply(vertexCount, 96, 'deformer vertex buffer bytes');
      gpuBytes = checkedAdd(gpuBytes, checkedMultiply(skin.jointCount, 64, 'deformer palette GPU bytes'), 'deformer GPU bytes');
      gpuBytes = checkedAdd(gpuBytes, checkedMultiply(indexCount, 4, 'deformer index buffer bytes'), 'deformer GPU bytes');
      gpuBytes = checkedAdd(gpuBytes, 60, 'deformer fixed buffers');
      deformerGpuBytes = checkedAdd(deformerGpuBytes, gpuBytes, 'deformer GPU bytes');
      deformerCount = checkedAdd(deformerCount, 1, 'deformer count');
    }
  }

  const cpuBytes = checkedAdd(
    checkedAdd(sourceCpuBytes, deformerSnapshotCpuBytes, 'CPU skinning bytes'),
    checkedAdd(poseAndInverseBindCpuBytes, peakPackedStagingCpuBytes, 'CPU skinning bytes'),
    'CPU skinning bytes',
  );
  const gpuBytes = checkedAdd(sourceGeometryGpuBytes, deformerGpuBytes, 'GPU skinning bytes');
  if (cpuBytes > maxCpu) {
    throw new ViewerSkinningBudgetError('estimated skinning CPU payload exceeds viewer cap ' + maxCpu + ' bytes');
  }
  if (gpuBytes > maxGpu) {
    throw new ViewerSkinningBudgetError('estimated skinning GPU buffers exceed viewer cap ' + maxGpu + ' bytes');
  }

  return Object.freeze({
    sourceCpuBytes,
    deformerSnapshotCpuBytes,
    poseAndInverseBindCpuBytes,
    peakPackedStagingCpuBytes,
    cpuBytes,
    sourceGeometryGpuBytes,
    deformerGpuBytes,
    gpuBytes,
    deformerCount,
  });
}
