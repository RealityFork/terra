import { allocateGLB, parseGLB } from '../glb.ts';
import { readAccessor, type GLTFComponentType } from '../gltf-accessor.ts';
import { generateGltfTangentsWithSeams } from '../gltf-tangents.ts';
import type { GltfSkinnedPrimitive } from './gltf-skinned-scene.ts';

type Json = Record<string, unknown>;
type Primitive = { attributes: Record<string, number>; indices?: number; targets?: Record<string, number>[] };
const componentBytes: Record<GLTFComponentType, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const normalizedMax: Partial<Record<GLTFComponentType, number>> = { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 };
const align4 = (bytes: number) => Math.ceil(bytes / 4) * 4;

function writer(view: DataView, type: GLTFComponentType) {
  switch (type) {
    case 5120: return (offset: number, value: number) => view.setInt8(offset, value);
    case 5121: return (offset: number, value: number) => view.setUint8(offset, value);
    case 5122: return (offset: number, value: number) => view.setInt16(offset, value, true);
    case 5123: return (offset: number, value: number) => view.setUint16(offset, value, true);
    case 5125: return (offset: number, value: number) => view.setUint32(offset, value, true);
    case 5126: return (offset: number, value: number) => view.setFloat32(offset, value, true);
  }
}

function unusedTangentBasis(normals: Float32Array) {
  const tangents = new Float32Array(normals.length / 3 * 4);
  for (let i = 0, offset = 0; i < normals.length; i += 3, offset += 4) {
    const x = normals[i]!, y = normals[i + 1]!, z = normals[i + 2]!;
    // The PNT kernel still needs an orthogonal basis even when the material never samples it.
    const basis = Math.abs(x) < 0.75 ? [0, -z, y] : [z, 0, -x];
    const length = Math.hypot(...basis);
    if (!(length > 0)) throw new Error('Skinned tangent import requires directional normals');
    for (let axis = 0; axis < 3; axis += 1) tangents[offset + axis] = basis[axis]! / length;
    tangents[offset + 3] = 1;
  }
  return tangents;
}

/** Append tangent and necessary seam-split streams while preserving image, node and animation indices. */
export function completeSkinnedGlbTangents(
  bytes: Uint8Array<ArrayBuffer>, primitives: readonly GltfSkinnedPrimitive[], maxBytes: number,
): Uint8Array<ArrayBuffer> {
  if (!primitives.some(primitive => !primitive.tangents)) return bytes;
  const { json, bin } = parseGLB(bytes);
  const buffers = json.buffers as Json[];
  const accessors = json.accessors as Json[];
  const views = json.bufferViews as Json[];
  const meshes = json.meshes as { primitives: Primitive[] }[];
  if (!bin || buffers.length !== 1 || buffers[0]?.uri !== undefined) throw new Error('Skinned tangent import requires a self-contained GLB');
  let binaryLength = buffers[0]!.byteLength as number;
  const chunks: { offset: number; data: Uint8Array }[] = [];
  const sourceBinary = bin.subarray(0, binaryLength);

  function addStream(accessor: Json, stride: number, count: number, vertex: boolean, populate: (view: DataView) => void) {
    const offset = align4(binaryLength);
    const length = stride * count;
    binaryLength = offset + length;
    // Keep temporary appended data plus the eventual GLB under the working budget.
    if (!Number.isSafeInteger(binaryLength) || bytes.byteLength + 2 * (binaryLength - sourceBinary.byteLength) > maxBytes) {
      throw new Error('Skinned tangent import exceeds the CPU byte budget');
    }
    const data = new Uint8Array(length);
    populate(new DataView(data.buffer));
    chunks.push({ offset, data });
    const bufferView = views.length;
    views.push({ buffer: 0, byteOffset: offset, byteLength: length, ...(vertex ? { byteStride: stride } : {}) });
    return accessors.push({ ...accessor, count, bufferView }) - 1;
  }

  function remapStream(index: number, sourceVertices: readonly number[], sourceCount: number) {
    const source = readAccessor(json, [sourceBinary], index, { maxDecodedBytes: maxBytes });
    if (source.count !== sourceCount || source.componentsPerElement > 4 || source.type.startsWith('MAT')) {
      throw new Error('Skinned tangent import cannot remap this vertex attribute');
    }
    const { type, componentType, normalized, componentsPerElement, values } = source;
    const size = componentBytes[componentType];
    const stride = align4(componentsPerElement * size);
    const scale = normalized ? normalizedMax[componentType]! : 1;
    const original = accessors[index]!;
    return addStream({ type, componentType, normalized,
      ...(original.min === undefined ? {} : { min: original.min }),
      ...(original.max === undefined ? {} : { max: original.max }),
    }, stride, sourceVertices.length, true, view => {
      const set = writer(view, componentType);
      for (const [vertex, sourceVertex] of sourceVertices.entries()) {
        for (let component = 0; component < componentsPerElement; component += 1) {
          const value = values[sourceVertex * componentsPerElement + component]!;
          set(vertex * stride + component * size, normalized ? Math.round(value * scale) : value);
        }
      }
    });
  }

  for (const primitive of new Set(primitives)) {
    if (primitive.tangents) continue;
    const raw = meshes[primitive.meshIndex]!.primitives[primitive.primitiveIndex]!;
    if (raw.attributes.TANGENT !== undefined) continue;
    let tangents: Float32Array;
    if (primitive.material.textures.normal) {
      if (!primitive.texcoords0) throw new Error('Skinned tangent import requires TEXCOORD_0 for a normal texture');
      const result = generateGltfTangentsWithSeams({
        positions: primitive.positions, normals: primitive.normals, texcoords: primitive.texcoords0, indices: primitive.indices,
      });
      tangents = result.tangents;
      if (result.sourceVertices.length !== primitive.vertexCount) {
        const remap = new Map<number, number>();
        for (const attributes of [raw.attributes, ...(raw.targets ?? [])]) {
          for (const [name, index] of Object.entries(attributes)) {
            let target = remap.get(index);
            if (target === undefined) {
              target = remapStream(index, result.sourceVertices, primitive.vertexCount);
              remap.set(index, target);
            }
            attributes[name] = target;
          }
        }
        const indices = result.indices;
        raw.indices = addStream({ type: 'SCALAR', componentType: 5125 }, 4, indices.length, false, view => {
          for (const [index, value] of indices.entries()) view.setUint32(index * 4, value, true);
        });
      }
    } else {
      tangents = unusedTangentBasis(primitive.normals);
    }
    raw.attributes.TANGENT = addStream({ type: 'VEC4', componentType: 5126 }, 16, tangents.length / 4, true, view => {
      for (const [index, value] of tangents.entries()) view.setFloat32(index * 4, value, true);
    });
  }

  buffers[0]!.byteLength = binaryLength;
  const { bytes: packed, bin: destination } = allocateGLB(json, binaryLength, maxBytes - (binaryLength - sourceBinary.byteLength));
  destination.set(sourceBinary);
  for (const { offset, data } of chunks) destination.set(data, offset);
  return packed;
}
