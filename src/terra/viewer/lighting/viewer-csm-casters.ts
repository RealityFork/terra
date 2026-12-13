import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticMaterial, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  VIEWER_CSM_MAX_PACKED_CASTER_BYTES,
  VIEWER_CSM_MAX_PACKED_CASTER_COUNT,
  VIEWER_CSM_MAX_PACKED_CASTER_VERTICES,
} from './viewer-cascaded-shadow-controller.ts';

export const VIEWER_CSM_MAX_SOURCE_PRIMITIVES = 65_536;
export const VIEWER_CSM_MAX_SCENE_MESH_INSTANCES = 65_536;
export const VIEWER_CSM_MAX_PRIMITIVE_INSTANCE_VISITS = 262_144;

export interface ViewerCsmPreparedCasters {
  /** World-space, tightly packed float32x3 triangle list, ready for GPU upload. */
  readonly positions: Float32Array;
  readonly vertexCount: number;
  /** OPAQUE primitive-instance pairs included in positions. */
  readonly casterCount: number;
  readonly omittedMaskCount: number;
  readonly omittedBlendCount: number;
  readonly byteLength: number;
}

/**
 * Expands every OPAQUE primitive instance in the selected glTF scene into one
 * bounded world-space triangle list. All scene instances are included regardless
 * of editor selection; glTF core has no per-node visibility state here. MASK and
 * BLEND are skipped and counted. Animated/skinned/projective inputs fail closed.
 *
 * Preflight validates the full selected output and its byte budget before the
 * sole output Float32Array allocation. The staging array is capped at 12,000,000
 * bytes/1,000,000 vertices. Uploading at the cap temporarily holds up to 24 MB
 * of packed CPU and GPU payload; retained source GLB arrays, JS metadata and
 * driver overhead are excluded from those figures.
 */
export function prepareViewerCsmCasters(scene: StaticSceneGLB): ViewerCsmPreparedCasters {
  if (scene === null || typeof scene !== 'object' ||
      !Array.isArray(scene.primitives) || !Array.isArray(scene.materials) ||
      scene.scene === null || typeof scene.scene !== 'object' ||
      !Array.isArray(scene.scene.meshInstances)) {
    throw new TypeError('CSM preparation requires a parsed static scene with mesh instances, primitives, and materials');
  }
  const maybeAnimated = scene as StaticSceneGLB & { animations?: unknown; skins?: unknown };
  if ((Array.isArray(maybeAnimated.animations) && maybeAnimated.animations.length > 0) ||
      (Array.isArray(maybeAnimated.skins) && maybeAnimated.skins.length > 0)) {
    throw new RangeError('CSM caster preparation supports only static unskinned scene geometry');
  }
  if (scene.primitives.length > VIEWER_CSM_MAX_SOURCE_PRIMITIVES) {
    throw new RangeError('static primitive count exceeds the CSM preparation limit');
  }
  if (scene.scene.meshInstances.length > VIEWER_CSM_MAX_SCENE_MESH_INSTANCES) {
    throw new RangeError('scene mesh-instance count exceeds the CSM preparation limit');
  }

  const primitivesByMesh = new Map<number, StaticPrimitive[]>();
  for (const primitive of scene.primitives) {
    if (!Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0) {
      throw new RangeError('primitive meshIndex must be a nonnegative safe integer');
    }
    const list = primitivesByMesh.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    primitivesByMesh.set(primitive.meshIndex, list);
  }

  let visits = 0;
  let casterCount = 0;
  let omittedMaskCount = 0;
  let omittedBlendCount = 0;
  let totalVertices = 0;

  for (const instance of scene.scene.meshInstances) {
    if (!Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
        !Number.isSafeInteger(instance.nodeIndex) || instance.nodeIndex < 0) {
      throw new RangeError('mesh instance indices must be nonnegative safe integers');
    }
    const matrix = readAffineWorldMatrix(instance.node.worldMatrix);
    const primitives = primitivesByMesh.get(instance.meshIndex) ?? [];
    for (const primitive of primitives) {
      visits += 1;
      if (visits > VIEWER_CSM_MAX_PRIMITIVE_INSTANCE_VISITS) {
        throw new RangeError('primitive-instance visits exceed the bounded CSM preparation limit');
      }
      const alphaMode = getAlphaMode(primitive, scene.materials);
      if (alphaMode === 'MASK') {
        omittedMaskCount += 1;
        continue;
      }
      if (alphaMode === 'BLEND') {
        omittedBlendCount += 1;
        continue;
      }
      if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length % 3 !== 0) {
        throw new RangeError('CSM caster indices must be a uint32 triangle list');
      }
      if (primitive.indices.length > VIEWER_CSM_MAX_PACKED_CASTER_VERTICES - totalVertices) {
        throw new RangeError('expanded CSM caster vertices exceed the 12,000,000-byte staging limit');
      }
      validatePrimitive(primitive, matrix);
      if (primitive.indices.length === 0) continue;
      casterCount += 1;
      totalVertices += primitive.indices.length;
      if (casterCount > VIEWER_CSM_MAX_PACKED_CASTER_COUNT) {
        throw new RangeError('opaque primitive-instance count exceeds the CSM caster limit');
      }
      if (!Number.isSafeInteger(totalVertices) || totalVertices > VIEWER_CSM_MAX_PACKED_CASTER_VERTICES ||
          totalVertices * 12 > VIEWER_CSM_MAX_PACKED_CASTER_BYTES) {
        throw new RangeError('expanded CSM caster vertices exceed the 12,000,000-byte staging limit');
      }
    }
  }

  const positions = new Float32Array(totalVertices * 3);
  let destinationVertex = 0;
  for (const instance of scene.scene.meshInstances) {
    const matrix = readAffineWorldMatrix(instance.node.worldMatrix);
    const primitives = primitivesByMesh.get(instance.meshIndex) ?? [];
    for (const primitive of primitives) {
      if (getAlphaMode(primitive, scene.materials) !== 'OPAQUE' || primitive.indices.length === 0) continue;
      for (let indexOffset = 0; indexOffset < primitive.indices.length; indexOffset += 1) {
        const sourceVertex = primitive.indices[indexOffset]!;
        const sourceOffset = sourceVertex * 3;
        writeWorldVertex(positions, destinationVertex * 3, primitive.positions, sourceOffset, matrix);
        destinationVertex += 1;
      }
    }
  }
  return {
    positions,
    vertexCount: totalVertices,
    casterCount,
    omittedMaskCount,
    omittedBlendCount,
    byteLength: positions.byteLength,
  };
}

type AlphaMode = StaticMaterial['alphaMode'];

function getAlphaMode(primitive: StaticPrimitive, materials: readonly StaticMaterial[]): AlphaMode {
  if (primitive.materialIndex === undefined) return 'OPAQUE';
  if (!Number.isSafeInteger(primitive.materialIndex) || primitive.materialIndex < 0 ||
      primitive.materialIndex >= materials.length) {
    throw new RangeError('primitive materialIndex is outside the parsed material array');
  }
  const mode: unknown = materials[primitive.materialIndex]!.alphaMode;
  if (mode !== 'OPAQUE' && mode !== 'MASK' && mode !== 'BLEND') {
    throw new RangeError('primitive material alphaMode is unsupported');
  }
  return mode;
}

function readAffineWorldMatrix(matrix: ArrayLike<number>): Float32Array {
  if (matrix === null || matrix === undefined || matrix.length !== 16) {
    throw new RangeError('world matrix must contain 16 values');
  }
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index];
    if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new RangeError('world matrix must contain finite Float32 values');
    }
    result[index] = value;
  }
  if (result[3] !== 0 || result[7] !== 0 || result[11] !== 0 || result[15] !== 1) {
    throw new RangeError('projective world matrices are unsupported by CSM caster preparation');
  }
  return result;
}

function validatePrimitive(primitive: StaticPrimitive, matrix: Float32Array): void {
  if (primitive.mode !== 4) throw new RangeError('CSM casters must use glTF TRIANGLES mode');
  if (!(primitive.positions instanceof Float32Array) || primitive.positions.length % 3 !== 0) {
    throw new RangeError('CSM caster POSITION must be tightly packed float32x3');
  }
  if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length % 3 !== 0) {
    throw new RangeError('CSM caster indices must be a uint32 triangle list');
  }
  for (let offset = 0; offset < primitive.indices.length; offset += 1) {
    const sourceVertex = primitive.indices[offset]!;
    if (sourceVertex * 3 + 2 >= primitive.positions.length) {
      throw new RangeError('CSM caster index exceeds POSITION data');
    }
    validateWorldVertex(primitive.positions, sourceVertex * 3, matrix);
  }
}

function validateWorldVertex(positions: Float32Array, sourceOffset: number, matrix: Float32Array): void {
  const x = positions[sourceOffset], y = positions[sourceOffset + 1], z = positions[sourceOffset + 2];
  if (x === undefined || y === undefined || z === undefined || !Number.isFinite(x) ||
      !Number.isFinite(y) || !Number.isFinite(z)) {
    throw new RangeError('CSM caster POSITION must contain finite coordinates');
  }
  for (const world of [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ]) {
    if (!Number.isFinite(world) || !Number.isFinite(Math.fround(world))) {
      throw new RangeError('transformed CSM caster POSITION is outside finite Float32 range');
    }
  }
}

function writeWorldVertex(
  output: Float32Array,
  outputOffset: number,
  positions: Float32Array,
  sourceOffset: number,
  matrix: Float32Array,
): void {
  const x = positions[sourceOffset]!, y = positions[sourceOffset + 1]!, z = positions[sourceOffset + 2]!;
  output[outputOffset] = matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!;
  output[outputOffset + 1] = matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!;
  output[outputOffset + 2] = matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!;
}

/**
 * Uploads a prepared CPU staging array to one mapped VERTEX buffer. Caller owns
 * destroy(). The prepared CPU array remains live, so packed payload peaks at
 * 24 MB at the 12 MB staging cap, excluding source arrays and driver overhead.
 * A scene with no OPAQUE casters receives a 12-byte no-draw VERTEX placeholder
 * so an independently prepared MASK callback can still submit the CSM passes.
 */
export async function uploadViewerCsmCasters(
  device: GPUDevice,
  prepared: ViewerCsmPreparedCasters,
  label = 'Terra CSM world-space caster vertices',
): Promise<GPUBuffer> {
  const data = prepared.positions;
  if (!(data instanceof Float32Array) || data.length % 3 !== 0 ||
      prepared.vertexCount !== data.length / 3 || prepared.vertexCount % 3 !== 0 ||
      data.byteLength !== prepared.byteLength ||
      !Number.isSafeInteger(prepared.casterCount) || prepared.casterCount < 0 ||
      prepared.casterCount > VIEWER_CSM_MAX_PACKED_CASTER_COUNT ||
      ((prepared.casterCount === 0) !== (prepared.vertexCount === 0)) ||
      prepared.casterCount * 3 > prepared.vertexCount ||
      !Number.isSafeInteger(prepared.omittedMaskCount) || prepared.omittedMaskCount < 0 ||
      !Number.isSafeInteger(prepared.omittedBlendCount) || prepared.omittedBlendCount < 0) {
    throw new RangeError('prepared CSM caster record is inconsistent');
  }
  if (data.byteLength > VIEWER_CSM_MAX_PACKED_CASTER_BYTES ||
      data.length / 3 > VIEWER_CSM_MAX_PACKED_CASTER_VERTICES ||
      !Number.isSafeInteger(data.byteLength)) {
    throw new RangeError('prepared CSM caster buffer exceeds the 12,000,000-byte limit');
  }
  const bufferByteLength = Math.max(12, data.byteLength);
  if (bufferByteLength > device.limits.maxBufferSize) {
    throw new RangeError('prepared CSM caster buffer exceeds device maxBufferSize');
  }
  for (let index = 0; index < data.length; index += 1) {
    if (!Number.isFinite(data[index])) {
      throw new RangeError('prepared CSM caster data must contain finite Float32 values');
    }
  }

  let pushed = 0;
  let buffer: GPUBuffer | undefined;
  let operationFailed = false;
  let operationError: unknown;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); pushed += 1;
    device.pushErrorScope('out-of-memory'); pushed += 1;
    buffer = device.createBuffer({
      label: data.byteLength === 0 ? label + ' (empty placeholder)' : label,
      size: bufferByteLength,
      usage: GPUBufferUsage.VERTEX,
      mappedAtCreation: true,
    });
    new Uint8Array(buffer.getMappedRange()).set(
      new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    );
    buffer.unmap();
  } catch (error) {
    operationFailed = true;
    operationError = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (pushed > 0) {
    pushed -= 1;
    try { pops.push(device.popErrorScope()); }
    catch (error) { errors.push(error); }
  }
  const settled = await Promise.allSettled(pops);
  for (const item of settled) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (operationFailed || errors.length > 0) {
    try { buffer?.destroy(); } catch (error) { errors.push(error); }
    const cause = operationFailed ? operationError : errors[0];
    const details = [
      ...(operationFailed ? [operationError] : []),
      ...errors,
    ].map(error => {
      if (error instanceof Error) return error.message;
      if (typeof error === 'object' && error !== null && 'message' in error) {
        return String((error as { message?: unknown }).message);
      }
      return String(error);
    }).join('; ');
    throw new Error((label || 'CSM caster buffer') + ' upload failed' + (details ? ': ' + details : ''), { cause });
  }
  return buffer!;
}
