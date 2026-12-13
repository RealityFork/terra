import { mat4 } from '../../math.ts';
import { Node } from '../scene/scene-graph.ts';

/** The subset of glTF 2.0 JSON consumed by this hierarchy importer. */
export interface GltfSceneDocument {
  nodes?: GltfNodeDefinition[];
  meshes?: GltfMeshDefinition[];
  scenes?: GltfSceneDefinition[];
  scene?: number;
  skins?: unknown[];
}

export interface GltfNodeDefinition {
  name?: string;
  extensions?: unknown;
  children?: number[];
  mesh?: number;
  skin?: number;
  weights?: number[];
  matrix?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
}

export interface GltfMeshDefinition {
  weights?: number[];
  primitives?: Array<{ targets?: unknown[] }>;
}

export interface GltfSceneDefinition {
  name?: string;
  nodes?: number[];
}

export interface GltfSceneImportOptions {
  /** Allow morph metadata for an external evaluator; default preserves the reject-by-default scene importer. */
  readonly morphHandling?: 'reject' | 'external';
  /** Extensions whose required and node-level data are validated/handled separately. */
  readonly externalExtensions?: readonly string[];
}

/** A mesh reference attached to one particular node instance. */
export interface GltfMeshInstance {
  readonly meshIndex: number;
  readonly nodeIndex: number;
  readonly node: Node;
}

/** A selected glTF scene represented by Terra nodes and mesh-instance links. */
export interface ImportedGltfScene {
  /** The selected index, or null when roots were inferred because scenes were absent. */
  readonly sceneIndex: number | null;
  readonly roots: readonly Node[];
  /** Nodes in this selected scene, ordered by glTF node index; use getNode for indexed lookup. */
  readonly nodes: readonly Node[];
  readonly meshInstances: readonly GltfMeshInstance[];
  /** Returns the Terra node for a glTF node index, or undefined when outside this scene. */
  getNode(nodeIndex: number): Node | undefined;
}

type JsonObject = Record<string, unknown>;

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function fail(path: string, message: string): never {
  throw new Error(`Invalid glTF scene at ${path}: ${message}`);
}

function validateIndex(value: unknown, length: number, path: string): number {
  if (!Number.isInteger(value) || (value as number) < 0 || (value as number) >= length) {
    fail(path, `index must be an integer in [0, ${length})`);
  }
  return value as number;
}

function validateArray(value: unknown, length: number, path: string): number[] {
  if (!Array.isArray(value) || value.length !== length) {
    fail(path, `must contain exactly ${length} numbers`);
  }
  const result: number[] = [];
  for (let i = 0; i < length; i += 1) {
    const entry: unknown = value[i];
    if (typeof entry !== 'number' || !Number.isFinite(entry) || !Number.isFinite(Math.fround(entry))) {
      fail(`${path}[${i}]`, 'must be a finite Float32 number');
    }
    result.push(entry);
  }
  return result;
}

function validateDocument(
  value: unknown,
  morphHandling: 'reject' | 'external',
  externalExtensions: readonly string[],
): {
  nodes: GltfNodeDefinition[];
  meshes: GltfMeshDefinition[];
  scenes: GltfSceneDefinition[] | undefined;
  defaultScene: number | undefined;
} {
  if (!isObject(value)) {
    fail('$', 'expected an object');
  }
  if (value.extensionsRequired !== undefined) {
    if (!Array.isArray(value.extensionsRequired)) {
      fail('extensionsRequired', 'must be an array');
    }
    if (value.extensionsRequired.length === 0) {
      fail('extensionsRequired', 'must contain at least one extension when present');
    }
    for (const extension of value.extensionsRequired) {
      if (typeof extension !== 'string') {
        fail('extensionsRequired', 'entries must be strings');
      }
    }
    const allowed = new Set(externalExtensions);
    const unsupported = value.extensionsRequired.filter((extension) => !allowed.has(extension));
    if (unsupported.length > 0) {
      fail('extensionsRequired', `required extensions are unsupported: ${unsupported.join(', ')}`);
    }
  }

  const rawNodes = value.nodes ?? [];
  if (!Array.isArray(rawNodes)) {
    fail('nodes', 'must be an array');
  }
  const nodes = rawNodes.map((node, index) => {
    if (!isObject(node)) {
      fail(`nodes[${index}]`, 'must be an object');
    }
    return node as GltfNodeDefinition;
  });

  const rawMeshes = value.meshes ?? [];
  if (!Array.isArray(rawMeshes)) {
    fail('meshes', 'must be an array');
  }
  const meshes = rawMeshes.map((mesh, index) => {
    if (!isObject(mesh)) {
      fail(`meshes[${index}]`, 'must be an object');
    }
    const definition = mesh as GltfMeshDefinition;
    if (morphHandling === 'reject' && (definition.weights !== undefined || definition.primitives?.some((primitive) => primitive.targets !== undefined))) {
      fail(`meshes[${index}]`, 'morph targets/weights are not supported');
    }
    return definition;
  });

  let scenes: GltfSceneDefinition[] | undefined;
  if (value.scenes !== undefined) {
    if (!Array.isArray(value.scenes)) {
      fail('scenes', 'must be an array');
    }
    scenes = value.scenes.map((scene, index) => {
      if (!isObject(scene)) {
        fail(`scenes[${index}]`, 'must be an object');
      }
      return scene as GltfSceneDefinition;
    });
  }

  if (value.skins !== undefined && (!Array.isArray(value.skins) || value.skins.length > 0)) {
    fail('skins', 'skinning is not supported');
  }
  if (value.scene !== undefined && (!Number.isInteger(value.scene) || (value.scene as number) < 0)) {
    fail('scene', 'must be a non-negative integer');
  }

  return { nodes, meshes, scenes, defaultScene: value.scene as number | undefined };
}

function localTransform(definition: GltfNodeDefinition, index: number): Float32Array {
  const path = `nodes[${index}]`;
  if (definition.matrix !== undefined && (
    definition.translation !== undefined ||
    definition.rotation !== undefined ||
    definition.scale !== undefined
  )) {
    fail(path, 'matrix and TRS properties are mutually exclusive');
  }

  if (definition.matrix !== undefined) {
    return new Float32Array(validateArray(definition.matrix, 16, `${path}.matrix`));
  }

  const translation = definition.translation === undefined
    ? [0, 0, 0]
    : validateArray(definition.translation, 3, `${path}.translation`);
  const rotation = definition.rotation === undefined
    ? [0, 0, 0, 1]
    : validateArray(definition.rotation, 4, `${path}.rotation`);
  const scale = definition.scale === undefined
    ? [1, 1, 1]
    : validateArray(definition.scale, 3, `${path}.scale`);

  const [x, y, z, w] = rotation;
  const norm = Math.hypot(x!, y!, z!, w!);
  if (Math.abs(norm - 1) > 1e-5) {
    fail(`${path}.rotation`, 'must be a unit quaternion');
  }

  const xx = x! * x!;
  const yy = y! * y!;
  const zz = z! * z!;
  const xy = x! * y!;
  const xz = x! * z!;
  const yz = y! * z!;
  const wx = w! * x!;
  const wy = w! * y!;
  const wz = w! * z!;

  // glTF stores quaternions as XYZW and composes column-major transforms T * R * S.
  const result = mat4.create();
  result[0] = (1 - 2 * (yy + zz)) * scale[0]!;
  result[1] = (2 * (xy + wz)) * scale[0]!;
  result[2] = (2 * (xz - wy)) * scale[0]!;
  result[4] = (2 * (xy - wz)) * scale[1]!;
  result[5] = (1 - 2 * (xx + zz)) * scale[1]!;
  result[6] = (2 * (yz + wx)) * scale[1]!;
  result[8] = (2 * (xz + wy)) * scale[2]!;
  result[9] = (2 * (yz - wx)) * scale[2]!;
  result[10] = (1 - 2 * (xx + yy)) * scale[2]!;
  result[12] = translation[0]!;
  result[13] = translation[1]!;
  result[14] = translation[2]!;
  return result;
}

/**
 * Imports static glTF 2.0 node/scene hierarchy data only.
 *
 * Mesh payloads, buffers, materials, cameras, animation, skinning, and morph
 * evaluation are intentionally outside this API. Required extensions are rejected
 * because this importer cannot apply extension-defined scene semantics. Each node
 * that references a mesh produces a separate meshInstances record, even when mesh indices repeat.
 */
export function importGltfScene(
  document: unknown,
  requestedSceneIndex?: number,
  options: GltfSceneImportOptions = {},
): ImportedGltfScene {
  const morphHandling = options.morphHandling ?? 'reject';
  if (morphHandling !== 'reject' && morphHandling !== 'external') fail('options.morphHandling', 'must be reject or external');
  const externalExtensions = options.externalExtensions ?? [];
  if (!Array.isArray(externalExtensions) || externalExtensions.some((name) => typeof name !== 'string' || name.length === 0)) {
    fail('options.externalExtensions', 'must be an array of non-empty strings');
  }
  const { nodes: definitions, meshes, scenes, defaultScene } = validateDocument(document, morphHandling, externalExtensions);
  const childrenByNode: number[][] = definitions.map(() => []);
  const parentByNode: Array<number | undefined> = definitions.map(() => undefined);

  for (let index = 0; index < definitions.length; index += 1) {
    const definition = definitions[index]!;
    if (definition.skin !== undefined) {
      fail(`nodes[${index}].skin`, 'skinning is not supported');
    }
    if (definition.extensions !== undefined) {
      if (!isObject(definition.extensions)) {
        fail(`nodes[${index}].extensions`, 'must be an object');
      }
      if (Object.prototype.hasOwnProperty.call(definition.extensions, 'EXT_mesh_gpu_instancing')) {
        fail(`nodes[${index}].extensions.EXT_mesh_gpu_instancing`, 'mesh instancing is unsupported by importGltfScene');
      }
    }
    if (definition.weights !== undefined && morphHandling === 'reject') {
      fail(`nodes[${index}].weights`, 'morph weights are not supported');
    }
    if (definition.name !== undefined && typeof definition.name !== 'string') {
      fail(`nodes[${index}].name`, 'must be a string');
    }
    localTransform(definition, index);

    if (definition.mesh !== undefined) {
      validateIndex(definition.mesh, meshes.length, `nodes[${index}].mesh`);
    }
    if (definition.children !== undefined && !Array.isArray(definition.children)) {
      fail(`nodes[${index}].children`, 'must be an array');
    }
    const children = definition.children ?? [];
    for (let childPosition = 0; childPosition < children.length; childPosition += 1) {
      const child = validateIndex(children[childPosition], definitions.length, `nodes[${index}].children[${childPosition}]`);
      if (child === index) {
        fail(`nodes[${index}].children[${childPosition}]`, 'node hierarchy contains a cycle');
      }
      if (parentByNode[child] !== undefined) {
        fail(`nodes[${index}].children[${childPosition}]`, 'a node may have only one parent');
      }
      parentByNode[child] = index;
      childrenByNode[index]!.push(child);
    }
  }

  const visitState = new Uint8Array(definitions.length);
  const visit = (index: number): void => {
    if (visitState[index] === 1) {
      fail(`nodes[${index}]`, 'node hierarchy contains a cycle');
    }
    if (visitState[index] === 2) return;
    visitState[index] = 1;
    for (const child of childrenByNode[index]!) visit(child);
    visitState[index] = 2;
  };
  for (let index = 0; index < definitions.length; index += 1) visit(index);

  let sceneIndex: number | null;
  let rootIndices: number[];
  if (scenes === undefined) {
    if (requestedSceneIndex !== undefined) {
      fail('scenes', 'cannot select a scene when the document has no scenes');
    }
    if (defaultScene !== undefined) {
      fail('scene', 'references a default scene but scenes are absent');
    }
    sceneIndex = null;
    rootIndices = parentByNode.flatMap((parent, index) => parent === undefined ? [index] : []);
  } else {
    if (scenes.length === 0) {
      fail('scenes', 'must contain at least one scene');
    }
    const selected = requestedSceneIndex ?? defaultScene ?? (scenes.length === 1 ? 0 : undefined);
    if (selected === undefined) {
      fail('scene', 'select a scene index when multiple scenes have no default');
    }
    sceneIndex = validateIndex(selected, scenes.length, 'scene');
    const scene = scenes[sceneIndex]!;
    if (scene.nodes !== undefined && !Array.isArray(scene.nodes)) {
      fail(`scenes[${sceneIndex}].nodes`, 'must be an array');
    }
    rootIndices = (scene.nodes ?? []).map((nodeIndex, rootPosition) => {
      const node = validateIndex(nodeIndex, definitions.length, `scenes[${sceneIndex}].nodes[${rootPosition}]`);
      if (parentByNode[node] !== undefined) {
        fail(`scenes[${sceneIndex}].nodes[${rootPosition}]`, 'scene roots must not have a parent');
      }
      return node;
    });
    if (new Set(rootIndices).size !== rootIndices.length) {
      fail(`scenes[${sceneIndex}].nodes`, 'root node indices must be unique');
    }
  }

  const selectedIndices = new Set<number>();
  const collect = (index: number): void => {
    if (selectedIndices.has(index)) return;
    selectedIndices.add(index);
    for (const child of childrenByNode[index]!) collect(child);
  };
  for (const root of rootIndices) collect(root);

  const nodeMap = new Map<number, Node>();
  for (const index of selectedIndices) {
    const definition = definitions[index]!;
    nodeMap.set(index, new Node(definition.name ?? '', localTransform(definition, index)));
  }
  for (const index of selectedIndices) {
    const node = nodeMap.get(index)!;
    for (const childIndex of childrenByNode[index]!) {
      const child = nodeMap.get(childIndex);
      if (child !== undefined) node.add(child);
    }
  }
  const roots = rootIndices.map((index) => nodeMap.get(index)!);
  const meshInstances: GltfMeshInstance[] = [];
  for (const index of selectedIndices) {
    const meshIndex = definitions[index]!.mesh;
    if (meshIndex !== undefined) {
      meshInstances.push({ meshIndex, nodeIndex: index, node: nodeMap.get(index)! });
    }
  }

  const orderedNodes = [...selectedIndices].sort((a, b) => a - b).map((index) => nodeMap.get(index)!);
  const orderedInstances = meshInstances.sort((a, b) => a.nodeIndex - b.nodeIndex);
  return {
    sceneIndex,
    roots,
    nodes: orderedNodes,
    meshInstances: orderedInstances,
    getNode: (nodeIndex: number) => nodeMap.get(nodeIndex),
  };
}
