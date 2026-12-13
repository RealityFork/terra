import { AccessorError, readAccessor } from '../gltf-accessor.ts';
import { Node } from '../../scene/scene-graph.ts';

export class GltfSkinError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSkinError';
  }
}

export type GltfNodeResolver = (nodeIndex: number) => Node | undefined;

export interface GltfSkin {
  readonly skinIndex: number;
  readonly name: string | undefined;
  readonly jointNodeIndices: readonly number[];
  readonly joints: readonly Node[];
  readonly skeletonNodeIndex: number | undefined;
  readonly skeleton: Node | undefined;
  /** One column-major inverse bind matrix per joint, copied from the accessor. */
  readonly inverseBindMatrices: readonly Float32Array[];
}

export interface ImportedGltfSkins {
  readonly skins: readonly GltfSkin[];
  /** Node-index to skin-index bindings, validated against the document. */
  readonly nodeSkinBindings: ReadonlyMap<number, number>;
  getSkinForNode(nodeIndex: number): GltfSkin | undefined;
}

type JsonRecord = Record<string, unknown>;

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfSkinError(`${label} must be an object`);
  }
  return value as JsonRecord;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfSkinError(`${label} must be an array`);
  return value;
}

function index(value: unknown, length: number, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value >= length) {
    throw new GltfSkinError(`${label} must be an integer in [0, ${length})`);
  }
  return value;
}

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function rejectStridedInverseBindAccessor(document: JsonRecord, accessorIndex: number, label: string): void {
  const accessors = document.accessors;
  if (!Array.isArray(accessors)) return;
  const accessor = accessors[accessorIndex];
  if (accessor === null || typeof accessor !== 'object' || Array.isArray(accessor)) return;
  const bufferViewIndex = (accessor as JsonRecord).bufferView;
  if (bufferViewIndex === undefined) return;
  if (typeof bufferViewIndex !== 'number' || !Number.isSafeInteger(bufferViewIndex) || bufferViewIndex < 0) return;
  const bufferViews = document.bufferViews;
  if (!Array.isArray(bufferViews)) return;
  const bufferView = bufferViews[bufferViewIndex];
  if (bufferView === null || typeof bufferView !== 'object' || Array.isArray(bufferView)) return;
  if ((bufferView as JsonRecord).byteStride !== undefined) {
    throw new GltfSkinError(`${label} bufferView must not define byteStride; inverse bind matrices are tightly packed`);
  }
}

function multiply(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const out = new Float64Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let value = 0;
      for (let k = 0; k < 4; k += 1) value += a[k * 4 + row]! * b[column * 4 + k]!;
      out[column * 4 + row] = value;
    }
  }
  return out;
}

function assertFiniteAffine(matrix: ArrayLike<number>, label: string): void {
  if (matrix.length !== 16) throw new GltfSkinError(`${label} must be a 4x4 matrix`);
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(matrix[i])) throw new GltfSkinError(`${label} contains a non-finite value`);
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new GltfSkinError(`${label} must be affine`);
  }
}

/** Invert an affine column-major matrix, rejecting singular or numerically unstable linear parts. */
function invertAffine(matrix: ArrayLike<number>, label: string): Float64Array {
  assertFiniteAffine(matrix, label);
  const a00 = matrix[0]!, a01 = matrix[4]!, a02 = matrix[8]!;
  const a10 = matrix[1]!, a11 = matrix[5]!, a12 = matrix[9]!;
  const a20 = matrix[2]!, a21 = matrix[6]!, a22 = matrix[10]!;
  const c00 = a11 * a22 - a12 * a21;
  const c01 = a02 * a21 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const c10 = a12 * a20 - a10 * a22;
  const c11 = a00 * a22 - a02 * a20;
  const c12 = a02 * a10 - a00 * a12;
  const c20 = a10 * a21 - a11 * a20;
  const c21 = a01 * a20 - a00 * a21;
  const c22 = a00 * a11 - a01 * a10;
  const determinant = a00 * c00 + a01 * c10 + a02 * c20;
  const scale = Math.max(Math.abs(a00), Math.abs(a01), Math.abs(a02), Math.abs(a10), Math.abs(a11), Math.abs(a12), Math.abs(a20), Math.abs(a21), Math.abs(a22));
  if (scale === 0 || !Number.isFinite(determinant) || Math.abs(determinant) <= 1e-12 * scale * scale * scale) {
    throw new GltfSkinError(`${label} is singular or too close to singular to invert`);
  }

  const inverseDeterminant = 1 / determinant;
  const out = new Float64Array(16);
  out[0] = c00 * inverseDeterminant;
  out[4] = c01 * inverseDeterminant;
  out[8] = c02 * inverseDeterminant;
  out[1] = c10 * inverseDeterminant;
  out[5] = c11 * inverseDeterminant;
  out[9] = c12 * inverseDeterminant;
  out[2] = c20 * inverseDeterminant;
  out[6] = c21 * inverseDeterminant;
  out[10] = c22 * inverseDeterminant;
  const tx = matrix[12]!, ty = matrix[13]!, tz = matrix[14]!;
  out[12] = -(out[0]! * tx + out[4]! * ty + out[8]! * tz);
  out[13] = -(out[1]! * tx + out[5]! * ty + out[9]! * tz);
  out[14] = -(out[2]! * tx + out[6]! * ty + out[10]! * tz);
  out[15] = 1;
  if (![...out].every(Number.isFinite)) {
    throw new GltfSkinError(`${label} inverse contains non-finite values`);
  }
  return out;
}

function resolveRequired(resolver: GltfNodeResolver, nodeIndex: number, label: string): Node {
  const node = resolver(nodeIndex);
  if (!(node instanceof Node)) {
    throw new GltfSkinError(`${label} node ${nodeIndex} is not available in the supplied scene`);
  }
  return node;
}

function isAncestor(ancestor: Node, node: Node): boolean {
  for (let current: Node | null = node; current !== null; current = current.parent) {
    if (current === ancestor) return true;
  }
  return false;
}

function findCommonRoot(joints: readonly Node[], sourceSceneNodes: ReadonlySet<Node>): Node | undefined {
  const ancestorChains = joints.map((joint) => {
    const chain: Node[] = [];
    const visited = new Set<Node>();
    for (let current: Node | null = joint; current !== null; current = current.parent) {
      if (visited.has(current)) throw new GltfSkinError('supplied scene hierarchy contains a parent cycle');
      visited.add(current);
      chain.push(current);
    }
    return chain;
  });
  const otherAncestors = ancestorChains.slice(1).map((chain) => new Set(chain));
  return ancestorChains[0]!.find((candidate) =>
    sourceSceneNodes.has(candidate) && otherAncestors.every((ancestors) => ancestors.has(candidate)));
}

/**
 * Read glTF skin metadata and inverse-bind matrices against an already-resolved
 * node hierarchy. The resolver must return scene nodes by source glTF node index
 * (and return undefined for nodes outside the supplied/selected scene).
 * Inverse-bind accessors use the existing strict accessor reader and must be
 * FLOAT MAT4 with at least one element per joint.
 */
export function readGltfSkins(
  document: unknown,
  buffers: readonly Uint8Array[],
  resolveNode: GltfNodeResolver,
): ImportedGltfSkins {
  const root = record(document, 'glTF document');
  const nodes = array(root.nodes ?? [], 'nodes');
  const rawSkins = array(root.skins ?? [], 'skins');
  const resolvedSourceNodes = new Map<number, Node | undefined>();
  const sourceSceneNodes = new Set<Node>();
  for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex += 1) {
    const node = resolveNode(nodeIndex);
    if (node !== undefined && !(node instanceof Node)) {
      throw new GltfSkinError(`nodes[${nodeIndex}] resolver result must be a Terra Node`);
    }
    resolvedSourceNodes.set(nodeIndex, node);
    if (node instanceof Node) sourceSceneNodes.add(node);
  }
  const cachedResolver: GltfNodeResolver = (nodeIndex) => resolvedSourceNodes.get(nodeIndex);

  const skins: GltfSkin[] = rawSkins.map((rawSkin, skinIndex) => {
    const definition = record(rawSkin, `skins[${skinIndex}]`);
    if (definition.extensions !== undefined) {
      throw new GltfSkinError(`skins[${skinIndex}].extensions are not supported`);
    }
    const rawJoints = array(definition.joints, `skins[${skinIndex}].joints`);
    if (rawJoints.length === 0) {
      throw new GltfSkinError(`skins[${skinIndex}].joints must contain at least one node`);
    }
    const jointNodeIndices = rawJoints.map((value, jointIndex) =>
      index(value, nodes.length, `skins[${skinIndex}].joints[${jointIndex}]`));
    if (new Set(jointNodeIndices).size !== jointNodeIndices.length) {
      throw new GltfSkinError(`skins[${skinIndex}].joints entries must be unique`);
    }
    const joints = jointNodeIndices.map((nodeIndex, jointIndex) =>
      resolveRequired(cachedResolver, nodeIndex, `skins[${skinIndex}].joints[${jointIndex}]`));
    if (findCommonRoot(joints, sourceSceneNodes) === undefined) {
      throw new GltfSkinError(`skins[${skinIndex}].joints must have a common root in the supplied scene hierarchy`);
    }

    let skeletonNodeIndex: number | undefined;
    let skeleton: Node | undefined;
    if (definition.skeleton !== undefined) {
      skeletonNodeIndex = index(definition.skeleton, nodes.length, `skins[${skinIndex}].skeleton`);
      skeleton = resolveRequired(cachedResolver, skeletonNodeIndex, `skins[${skinIndex}].skeleton`);
      if (joints.some((joint) => !isAncestor(skeleton!, joint))) {
        throw new GltfSkinError(`skins[${skinIndex}].skeleton must be an ancestor of every joint in the supplied hierarchy`);
      }
    }

    let inverseBindMatrices: Float32Array[];
    if (definition.inverseBindMatrices === undefined) {
      inverseBindMatrices = jointNodeIndices.map(() => identity());
    } else {
      const accessorIndex = definition.inverseBindMatrices;
      if (typeof accessorIndex !== 'number' || !Number.isSafeInteger(accessorIndex) || accessorIndex < 0) {
        throw new GltfSkinError(`skins[${skinIndex}].inverseBindMatrices must be a non-negative integer accessor index`);
      }
      try {
        rejectStridedInverseBindAccessor(root, accessorIndex, `skins[${skinIndex}].inverseBindMatrices`);
        const accessor = readAccessor(document, buffers, accessorIndex);
        if (accessor.type !== 'MAT4' || accessor.componentType !== 5126 || accessor.normalized) {
          throw new GltfSkinError(`skins[${skinIndex}].inverseBindMatrices must reference an unnormalized FLOAT MAT4 accessor`);
        }
        if (accessor.count < jointNodeIndices.length) {
          throw new GltfSkinError(`skins[${skinIndex}].inverseBindMatrices accessor count must be at least the joint count`);
        }
        for (let matrixIndex = 0; matrixIndex < accessor.count; matrixIndex += 1) {
          const offset = matrixIndex * 16;
          if (accessor.values[offset + 3] !== 0 || accessor.values[offset + 7] !== 0 ||
              accessor.values[offset + 11] !== 0 || accessor.values[offset + 15] !== 1) {
            throw new GltfSkinError(
              `skins[${skinIndex}].inverseBindMatrices[${matrixIndex}] fourth row must be [0, 0, 0, 1]`,
            );
          }
        }
        inverseBindMatrices = jointNodeIndices.map((_, jointIndex) => {
          const offset = jointIndex * 16;
          const values = accessor.values.slice(offset, offset + 16);
          if (values.length !== 16 || [...values].some((value) => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) {
            throw new GltfSkinError(`skins[${skinIndex}].inverseBindMatrices[${jointIndex}] contains invalid float values`);
          }
          return Float32Array.from(values);
        });
      } catch (error) {
        if (error instanceof GltfSkinError) throw error;
        if (error instanceof AccessorError) {
          throw new GltfSkinError(`skins[${skinIndex}].inverseBindMatrices: ${error.message}`);
        }
        throw error;
      }
    }

    if (definition.name !== undefined && typeof definition.name !== 'string') {
      throw new GltfSkinError(`skins[${skinIndex}].name must be a string`);
    }
    return {
      skinIndex,
      name: definition.name as string | undefined,
      jointNodeIndices,
      joints,
      skeletonNodeIndex,
      skeleton,
      inverseBindMatrices,
    };
  });

  const nodeSkinBindings = new Map<number, number>();
  for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex += 1) {
    const nodeDefinition = record(nodes[nodeIndex], `nodes[${nodeIndex}]`);
    if (nodeDefinition.skin === undefined) continue;
    if (nodeDefinition.mesh === undefined) {
      throw new GltfSkinError(`nodes[${nodeIndex}].skin requires a mesh on the same node`);
    }
    const skinIndex = index(nodeDefinition.skin, skins.length, `nodes[${nodeIndex}].skin`);
    resolveRequired(cachedResolver, nodeIndex, `nodes[${nodeIndex}].skin`);
    nodeSkinBindings.set(nodeIndex, skinIndex);
  }

  return {
    skins,
    nodeSkinBindings,
    getSkinForNode(nodeIndex: number): GltfSkin | undefined {
      const skinIndex = nodeSkinBindings.get(nodeIndex);
      return skinIndex === undefined ? undefined : skins[skinIndex];
    },
  };
}

/**
 * Compute joint transforms in the mesh node's local space:
 * inverse(meshWorld) * jointWorld * inverseBindMatrix.
 *
 * Read this after updating the node hierarchy for the current animation pose.
 * Singular mesh transforms are errors; output has one packed column-major
 * matrix per skin.joints entry. An optional output buffer must have exact size,
 * must not overlap inverse-bind storage, and is left unchanged when validation
 * fails. This computes transforms only; it does not apply JOINTS/WEIGHTS to
 * vertices or perform GPU skinning.
 */
export function computeSkinJointMatrices(
  skin: GltfSkin,
  meshNode: Node,
  output?: Float32Array,
): Float32Array {
  if (!skin || !Array.isArray(skin.joints) || !Array.isArray(skin.inverseBindMatrices)) {
    throw new GltfSkinError('skin must provide joint and inverse bind matrix arrays');
  }
  const jointCount = skin.joints.length;
  const matrixCount = jointCount * 16;
  if (output !== undefined && output.length !== matrixCount) {
    throw new GltfSkinError(`output must contain exactly ${matrixCount} Float32 values`);
  }
  if (skin.inverseBindMatrices.length < jointCount) {
    throw new GltfSkinError('skin must provide one inverse bind matrix per joint');
  }
  if (output !== undefined) {
    const outputStart = output.byteOffset;
    const outputEnd = outputStart + output.byteLength;
    for (let jointIndex = 0; jointIndex < jointCount; jointIndex += 1) {
      const inverseBind = skin.inverseBindMatrices[jointIndex]!;
      if (output.buffer === inverseBind.buffer &&
          outputStart < inverseBind.byteOffset + inverseBind.byteLength &&
          inverseBind.byteOffset < outputEnd) {
        throw new GltfSkinError(`output overlaps inverse bind matrix ${jointIndex}`);
      }
    }
  }
  const meshWorld = meshNode.worldMatrix;
  const inverseMeshWorld = invertAffine(meshWorld, 'mesh node world matrix');
  const target = output ?? new Float32Array(matrixCount);

  const calculateJointMatrix = (jointIndex: number): Float64Array => {
    const joint = skin.joints[jointIndex]!;
    const jointWorld = joint.worldMatrix;
    assertFiniteAffine(jointWorld, `joint ${jointIndex} world matrix`);
    const meshRelativeJoint = multiply(inverseMeshWorld, jointWorld);
    const inverseBind = skin.inverseBindMatrices[jointIndex]!;
    if (inverseBind.length !== 16) {
      throw new GltfSkinError(`inverse bind matrix ${jointIndex} must contain 16 values`);
    }
    assertFiniteAffine(inverseBind, `inverse bind matrix ${jointIndex}`);
    const skinMatrix = multiply(meshRelativeJoint, inverseBind);
    for (let component = 0; component < 16; component += 1) {
      const value = skinMatrix[component]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new GltfSkinError(`computed joint matrix ${jointIndex} is outside finite Float32 range`);
      }
    }
    return skinMatrix;
  };

  // Validate every result before writing any caller-owned buffer. This keeps a
  // failed late joint from publishing a partially updated pose.
  if (output !== undefined) {
    for (let jointIndex = 0; jointIndex < jointCount; jointIndex += 1) {
      calculateJointMatrix(jointIndex);
    }
  }
  for (let jointIndex = 0; jointIndex < jointCount; jointIndex += 1) {
    const skinMatrix = calculateJointMatrix(jointIndex);
    for (let component = 0; component < 16; component += 1) {
      target[jointIndex * 16 + component] = skinMatrix[component]!;
    }
  }
  return target;
}
