import { Node } from '../../scene/scene-graph.ts';
import { inverseTranspose3x3 } from '../../geometry/normal-transform.ts';
import { normalizeGltfMaterialParameters } from '../../materials/pbr.ts';
import type { StaticAttribute, StaticMaterial, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { GltfMaterialDescriptor, GltfMaterialDescriptors } from '../../gltf/materials/gltf-materials.ts';
import type { ViewerPatchGiDirectLight } from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import { snapshotTerraPatchGiPbrBridgeLightOptions } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { transformPunctualLightNode } from '../../lighting/punctual-light-transform.ts';

import { describeProgrammaticMaterial, snapshotProgrammaticMaterial, validateProgrammaticMaterialGeometry,
  type ProgrammaticMaterialSnapshot, type TerraProgrammaticMaterial } from './static-renderer-programmatic-materials.ts';

export interface TerraProgrammaticMesh {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly indices: Uint32Array;
  /** Packed UV0 pairs. Required by textured materials. */
  readonly texcoords?: Float32Array;
  /** Packed XYZW tangent basis with handedness ±1. Required by normal maps. */
  readonly tangents?: Float32Array;
}
export interface TerraProgrammaticLight {
  readonly node: Node; readonly kind: 'point' | 'directional' | 'spot'; readonly color: readonly [number, number, number];
  readonly intensity: number; readonly range?: number; readonly innerConeAngle?: number; readonly outerConeAngle?: number;
}
export interface TerraProgrammaticSceneInput {
  readonly roots: readonly Node[];
  readonly meshes: readonly TerraProgrammaticMesh[];
  readonly materials: readonly TerraProgrammaticMaterial[];
  readonly meshBindings: readonly { readonly node: Node; readonly meshIndex: number; readonly materialIndex: number }[];
  readonly lights: readonly TerraProgrammaticLight[];
}
export interface TerraProgrammaticSceneLimits {
  readonly maxNodes?: number; readonly maxDepth?: number; readonly maxMeshes?: number; readonly maxMaterials?: number;
  readonly maxDraws?: number; readonly maxLights?: number; readonly maxSnapshotBytes?: number; readonly maxGpuBytes?: number;
  readonly maxTextureBytes?: number;
  readonly retainInstanceMeshes?: boolean;
}
export interface TerraProgrammaticLightBinding {
  readonly nodeIndex: number; readonly kind: 'point' | 'directional' | 'spot';
  readonly color: readonly [number, number, number]; readonly intensity: number; readonly range?: number;
  readonly innerConeAngle?: number; readonly outerConeAngle?: number;
}
export interface TerraProgrammaticUpdateState {
  readonly parentIndices: readonly number[]; readonly localMatrices: readonly Float32Array[];
  readonly lightBindings: readonly TerraProgrammaticLightBinding[];
}
export interface TerraProgrammaticSceneUpdate {
  readonly sceneGeneration: number;
  readonly nodes?: readonly { readonly nodeIndex: number; readonly localMatrix: ArrayLike<number> }[];
  readonly lights?: readonly { readonly lightIndex: number; readonly color?: readonly [number, number, number];
    readonly intensity?: number; readonly range?: number | null; readonly innerConeAngle?: number; readonly outerConeAngle?: number }[];
}
export interface TerraProgrammaticUpdateSnapshot {
  readonly sceneGeneration: number;
  readonly nodes: readonly { readonly nodeIndex: number; readonly localMatrix: Float32Array }[];
  readonly lights: readonly { readonly lightIndex: number; readonly color?: readonly [number, number, number];
    readonly intensity?: number; readonly range?: number | null; readonly innerConeAngle?: number; readonly outerConeAngle?: number }[];
}
export interface TerraProgrammaticSceneSnapshot {
  readonly parsed: StaticSceneGLB; readonly materials: GltfMaterialDescriptors;
  readonly instanceMeshes: readonly StaticPrimitive[];
  readonly lights: readonly ViewerPatchGiDirectLight[]; readonly updateState: TerraProgrammaticUpdateState;
  readonly materialInputs: readonly ProgrammaticMaterialSnapshot[];
  readonly snapshotBytes: number; readonly gpuBytes: number; readonly textureBytes: number;
}
export class TerraProgrammaticSceneError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraProgrammaticSceneError'; }
}
function fail(message: string): never { throw new TerraProgrammaticSceneError(message); }
function limit(value: number | undefined, fallback: number, hard: number, label: string): number {
  const n = value ?? fallback;
  if (!Number.isSafeInteger(n) || n < 0 || n > hard) fail(label + ' must be a safe integer within the hard limit');
  return n;
}
function record(value: unknown, label: string, allowed: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail(label + ' must be an object');
  const data = value as Record<string, unknown>;
  for (const key of Object.keys(data)) if (!allowed.includes(key)) fail(label + ' unsupported property ' + key);
  return data;
}
function affine(matrix: Float32Array): void {
  if (matrix.length !== 16 || matrix.some(value => !Number.isFinite(value)) ||
      matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) fail('node transform must be finite affine');
  try { inverseTranspose3x3(matrix); } catch { fail('node world transform must be invertible'); }
}
function idx(value: unknown, size: number, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0 || (value as number) >= size) fail(label + ' is outside its array');
  return value as number;
}

function checkedColor(value: unknown): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3 || ![0, 1, 2].every(i => Object.hasOwn(value, i)) ||
      value.some(c => typeof c !== 'number' || !Number.isFinite(c) || c < 0 || c > 1)) fail('light color is invalid');
  return [value[0], value[1], value[2]];
}
function checkedIntensity(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) fail('light intensity is invalid');
  return value;
}
function checkedCone(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > Math.PI / 2) fail(label + ' is invalid');
  return value;
}
function nonnegativeId(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) fail(label + ' must be a nonnegative safe integer');
  return value as number;
}

/** Copies caller-owned inputs before enqueue. Workspace is bounded by 4096 nodes and 8 lights. */
export function snapshotTerraProgrammaticSceneUpdate(input: TerraProgrammaticSceneUpdate): TerraProgrammaticUpdateSnapshot {
  record(input, 'update', ['sceneGeneration', 'nodes', 'lights']);
  const sceneGeneration = nonnegativeId(input.sceneGeneration, 'sceneGeneration');
  const nodes = input.nodes ?? [], lights = input.lights ?? [];
  if (!Array.isArray(nodes) || !Array.isArray(lights) || nodes.length > 4096 || lights.length > 8) fail('update count limit exceeded');
  const seenNodes = new Set<number>(), seenLights = new Set<number>();
  const nodeCopies = Array.from({ length: nodes.length }, (_, i) => {
    if (!Object.hasOwn(nodes, i)) fail('node updates must be dense');
    const item = nodes[i]!;
    record(item, 'node update', ['nodeIndex', 'localMatrix']);
    const nodeIndex = nonnegativeId(item.nodeIndex, 'nodeIndex');
    if (seenNodes.has(nodeIndex)) fail('duplicate node update'); seenNodes.add(nodeIndex);
    const values = item.localMatrix;
    if (!values || values.length !== 16) fail('node local transform must have 16 values');
    const localMatrix = new Float32Array(16);
    for (let j = 0; j < 16; j++) {
      if (typeof values[j] !== 'number' || !Number.isFinite(values[j])) fail('node local transform must be finite');
      localMatrix[j] = values[j]!;
    }
    affine(localMatrix);
    return { nodeIndex, localMatrix };
  });
  const lightCopies = Array.from({ length: lights.length }, (_, i) => {
    if (!Object.hasOwn(lights, i)) fail('light updates must be dense');
    const item = lights[i]!;
    record(item, 'light update', ['lightIndex', 'color', 'intensity', 'range', 'innerConeAngle', 'outerConeAngle']);
    const lightIndex = nonnegativeId(item.lightIndex, 'lightIndex');
    if (seenLights.has(lightIndex)) fail('duplicate light update'); seenLights.add(lightIndex);
    const color = item.color === undefined ? undefined : checkedColor(item.color);
    const intensity = item.intensity === undefined ? undefined : checkedIntensity(item.intensity);
    const range = item.range;
    if (range !== undefined && range !== null && (typeof range !== 'number' || !Number.isFinite(range) || range <= 0)) fail('light range is invalid');
    const innerConeAngle = item.innerConeAngle === undefined ? undefined : checkedCone(item.innerConeAngle, 'inner cone angle');
    const outerConeAngle = item.outerConeAngle === undefined ? undefined : checkedCone(item.outerConeAngle, 'outer cone angle');
    return { lightIndex, ...(color === undefined ? {} : { color }), ...(intensity === undefined ? {} : { intensity }),
      ...(range === undefined ? {} : { range }), ...(innerConeAngle === undefined ? {} : { innerConeAngle }),
      ...(outerConeAngle === undefined ? {} : { outerConeAngle }) };
  });
  return { sceneGeneration, nodes: nodeCopies, lights: lightCopies };
}

function programmaticWorldLights(bindings: readonly TerraProgrammaticLightBinding[], nodes: readonly Node[]): readonly ViewerPatchGiDirectLight[] {
  const sourceLights: ViewerPatchGiDirectLight[] = bindings.map(light => {
    const matrix = nodes[light.nodeIndex]!.worldMatrix;
    const rgb = light.color.map(c => c * light.intensity) as [number, number, number];
    if (light.kind === 'point') return { kind:'point', light:{ position:[matrix[12]!, matrix[13]!, matrix[14]!], intensity:rgb,
      ...(light.range === undefined ? {} : { range:light.range }) } };
    const direction = transformPunctualLightNode(matrix).direction;
    if (light.kind === 'spot') return { kind:'spot', light:{ type:'spot', position:[matrix[12]!, matrix[13]!, matrix[14]!],
      emissionDirection:direction, color:light.color, intensity:light.intensity,
      innerConeAngle:light.innerConeAngle!, outerConeAngle:light.outerConeAngle!,
      ...(light.range === undefined ? {} : { range:light.range }) } };
    return { kind:'directional', light:{ directionToLight:[-direction[0],-direction[1],-direction[2]], irradiance:rgb } };
  });
  return snapshotTerraPatchGiPbrBridgeLightOptions({ directLights:sourceLights }, true).directLights!;
}

/** Conservative logical payload for the bounded staging workspace, not a JS heap measurement. */
export function estimateTerraProgrammaticUpdateWorkspaceBytes(state: TerraProgrammaticUpdateState): number {
  return state.localMatrices.length * 320 + state.lightBindings.length * 256;
}

/** Creates a detached candidate; neither the old state nor active scene nodes are modified. */
export function prepareTerraProgrammaticSceneUpdate(state: TerraProgrammaticUpdateState, update: TerraProgrammaticUpdateSnapshot):
    { readonly updateState: TerraProgrammaticUpdateState; readonly lights: readonly ViewerPatchGiDirectLight[]; readonly workspaceBytes: number } {
  const localMatrices = state.localMatrices.map(matrix => matrix.slice());
  for (const item of update.nodes) localMatrices[idx(item.nodeIndex, localMatrices.length, 'nodeIndex')] = item.localMatrix.slice();
  const lightBindings = state.lightBindings.map(light => ({ ...light, color: [...light.color] as [number, number, number] }));
  for (const item of update.lights) {
    const i = idx(item.lightIndex, lightBindings.length, 'lightIndex'), old = lightBindings[i]!;
    if (old.kind === 'directional' && item.range !== undefined) fail('directional light cannot have range');
    if (old.kind !== 'spot' && (item.innerConeAngle !== undefined || item.outerConeAngle !== undefined)) fail('cone angles require a spot light');
    const range = item.range === undefined ? old.range : item.range === null ? undefined : item.range;
    lightBindings[i] = { nodeIndex:old.nodeIndex, kind:old.kind, color:item.color ? [...item.color] : old.color,
      intensity:item.intensity ?? old.intensity, ...(range === undefined ? {} : { range }),
      ...(old.kind === 'spot' ? { innerConeAngle:item.innerConeAngle ?? old.innerConeAngle!, outerConeAngle:item.outerConeAngle ?? old.outerConeAngle! } : {}) };
  }
  const nodes = localMatrices.map(matrix => new Node('', matrix));
  for (let i = 0; i < nodes.length; i++) {
    const parent = state.parentIndices[i]!;
    if (parent >= 0) nodes[parent]!.add(nodes[i]!);
  }
  for (const node of nodes) affine(node.worldMatrix);
  const lights = programmaticWorldLights(lightBindings, nodes);
  return { updateState:{ parentIndices:state.parentIndices.slice(), localMatrices, lightBindings }, lights,
    workspaceBytes:estimateTerraProgrammaticUpdateWorkspaceBytes(state) };
}

/**
 * Conservative logical staging reservation for a transactional GI pose update.
 * Includes cloned nodes/instances, bounded patch/blocker/sample intermediates,
 * and one new 72-byte-per-expanded-vertex raster copy. It excludes the retained
 * active scene and update-state workspace, which the caller must also reserve.
 * Logical payload accounting is not a measurement of the JavaScript heap.
 */
export function estimateProgrammaticStagedGiWorkspaceBytes(
  parsed: StaticSceneGLB, state: TerraProgrammaticUpdateState, patchCount: number,
): number {
  const nodeCount = state.localMatrices.length, instanceCount = parsed.scene.meshInstances.length;
  if (nodeCount > 4096 || state.parentIndices.length !== nodeCount || instanceCount > 4096 ||
      parsed.primitives.length > 1024 || !Number.isSafeInteger(patchCount) || patchCount < 1 || patchCount > 128) {
    fail('programmatic GI staging count limit exceeded');
  }
  return nodeCount * 256 + instanceCount * 64 + patchCount * (1024 + 3 * 72);
}

/**
 * Temporary selected-scene view for GI validation. The graph and instance
 * records are detached; immutable canonical geometry/materials are shared.
 * Callers must preflight workspace and must not publish this view as the
 * active scene after committing the update.
 */
export function createProgrammaticStagedGiScene(
  parsed: StaticSceneGLB, state: TerraProgrammaticUpdateState,
): StaticSceneGLB {
  const nodeCount = state.localMatrices.length;
  if (nodeCount > 4096 || state.parentIndices.length !== nodeCount ||
      parsed.scene.nodes.length !== nodeCount || parsed.scene.meshInstances.length > 4096 ||
      parsed.primitives.length > 1024) fail('programmatic GI staging count limit exceeded');
  for (let i = 0; i < nodeCount; i++) {
    const parent = state.parentIndices[i]!;
    if (!Number.isSafeInteger(parent) || parent < -1 || parent >= i) fail('programmatic GI staging parent index is invalid');
    if (parsed.scene.nodes[i]!.parent !== (parent < 0 ? null : parsed.scene.nodes[parent])) fail('programmatic GI staging hierarchy mismatch');
    let depth = 1, ancestor = parent;
    while (ancestor >= 0) {
      if (++depth > 128) fail('programmatic GI staging depth limit exceeded');
      ancestor = state.parentIndices[ancestor]!;
    }
    affine(state.localMatrices[i]!);
  }
  const instances = parsed.scene.meshInstances;
  for (const instance of instances) {
    const nodeIndex = idx(instance.nodeIndex, nodeCount, 'nodeIndex');
    if (instance.node !== parsed.scene.nodes[nodeIndex]) fail('programmatic GI staging instance/node identity mismatch');
  }
  const nodes = state.localMatrices.map((matrix, i) => new Node(parsed.scene.nodes[i]!.name, matrix));
  for (let i = 0; i < nodeCount; i++) {
    const parent = state.parentIndices[i]!;
    if (parent >= 0) nodes[parent]!.add(nodes[i]!);
  }
  for (const node of nodes) affine(node.worldMatrix);
  const meshInstances = instances.map(instance => ({ ...instance, node:nodes[instance.nodeIndex]! }));
  const scene = { ...parsed.scene, roots:nodes.filter((_, i) => state.parentIndices[i] === -1), nodes, meshInstances,
    getNode:(nodeIndex:number) => nodes[nodeIndex] };
  return { scene, primitives:parsed.primitives, materials:parsed.materials };
}

/** Synchronous detached snapshot; logical payload estimates are not physical JS heap bounds. */
export function snapshotTerraProgrammaticScene(input: TerraProgrammaticSceneInput, limits: TerraProgrammaticSceneLimits = {}): TerraProgrammaticSceneSnapshot {
  const maxNodes = limit(limits.maxNodes, 4096, 4096, 'maxNodes');
  const maxDepth = limit(limits.maxDepth, 128, 128, 'maxDepth');
  const maxMeshes = limit(limits.maxMeshes, 1024, 1024, 'maxMeshes');
  const maxMaterials = limit(limits.maxMaterials, 1024, 1024, 'maxMaterials');
  const maxDraws = limit(limits.maxDraws, 4096, 4096, 'maxDraws');
  const maxLights = limit(limits.maxLights, 8, 8, 'maxLights');
  const maxSnapshotBytes = limit(limits.maxSnapshotBytes, 64 * 1024 * 1024, 256 * 1024 * 1024, 'maxSnapshotBytes');
  const maxGpuBytes = limit(limits.maxGpuBytes, 256 * 1024 * 1024, 256 * 1024 * 1024, 'maxGpuBytes');
  const maxTextureBytes = limit(limits.maxTextureBytes, maxGpuBytes, 256 * 1024 * 1024, 'maxTextureBytes');
  record(input, 'scene', ['roots','meshes','materials','meshBindings','lights']);
  const { roots, meshes, materials, meshBindings, lights } = input;
  if (![roots, meshes, materials, meshBindings, lights].every(Array.isArray)) fail('scene fields must be arrays');
  if (roots.length > maxNodes || meshes.length > maxMeshes || materials.length > maxMaterials || meshBindings.length > maxDraws || lights.length > maxLights) fail('scene count limit exceeded');
  for (const values of [roots, meshes, materials, meshBindings, lights]) {
    for (let i = 0; i < values.length; i++) if (!Object.hasOwn(values, i)) fail('scene arrays must be dense');
  }
  const nodes: Node[] = [], index = new Map<Node, number>(), parentIndices: number[] = [], localMatrices: Float32Array[] = [];
  const stack = roots.map(node => ({ node, parent: -1, depth: 1 })).reverse();
  while (stack.length) {
    const { node, parent, depth } = stack.pop()!;
    if (!(node instanceof Node) || index.has(node)) fail('nodes must be unique Node instances without cycles');
    if (depth > maxDepth || nodes.length >= maxNodes) fail('node depth or count limit exceeded');
    if ((parent < 0 && node.parent !== null) || (parent >= 0 && node.parent !== nodes[parent])) fail('inconsistent node parent');
    const children = node.children;
    if (children.length > maxNodes || stack.length + children.length > maxNodes || typeof node.name !== 'string' || node.name.length > 256) fail('node name or child count limit exceeded');
    const id = nodes.length; index.set(node, id); nodes.push(node); parentIndices.push(parent);
    const local = node.localMatrix;
    if (local.some(value => !Number.isFinite(value)) || local[3] !== 0 || local[7] !== 0 || local[11] !== 0 || local[15] !== 1) fail('node local transform must be finite affine');
    localMatrices.push(local);
    for (let i = children.length - 1; i >= 0; i--) stack.push({ node: children[i]!, parent: id, depth: depth + 1 });
  }
  let snapshotBytes = nodes.length * 336 + meshBindings.length * 64 + materials.length * 128 + lights.length * 192, gpuBytes = materials.length * 224 + meshBindings.length * 144;
  const lengths: Array<{vertices:number; indices:number}> = [];
  for (const [i, mesh] of meshes.entries()) {
    record(mesh, 'mesh ' + i, ['positions','normals','indices','texcoords','tangents']);
    if (!(mesh.positions instanceof Float32Array) || !(mesh.normals instanceof Float32Array) || !(mesh.indices instanceof Uint32Array) ||
        mesh.positions.length === 0 || mesh.positions.length % 3 || mesh.normals.length !== mesh.positions.length ||
        mesh.indices.length === 0 || mesh.indices.length % 3) fail('mesh geometry must contain matching Float32 XYZ and Uint32 triangles');
    const vertices = mesh.positions.length / 3;
    const { texcoords, tangents } = mesh;
    if (texcoords !== undefined && (!(texcoords instanceof Float32Array) || texcoords.length !== vertices * 2)) fail('mesh UV0 requires Float32 pairs');
    if (tangents !== undefined && (!(tangents instanceof Float32Array) || tangents.length !== vertices * 4 || !texcoords)) fail('mesh tangents require UV0 and Float32 XYZW');
    for (const array of [mesh.positions, mesh.normals, mesh.indices, texcoords, tangents]) {
      if (array && (!(array.buffer instanceof ArrayBuffer) || (array.buffer as ArrayBuffer & { readonly resizable?: boolean }).resizable === true)) fail('mesh arrays must have fixed, non-shared storage');
    }
    snapshotBytes += vertices * 72 + mesh.indices.byteLength + 3 * ((texcoords?.byteLength ?? 0) + (tangents?.byteLength ?? 0));
    lengths.push({ vertices, indices: mesh.indices.length });
  }
  const pairs = new Map<string, number>();
  for (const binding of meshBindings) {
    record(binding, 'mesh binding', ['node','meshIndex','materialIndex']);
    if (!index.has(binding.node)) fail('mesh binding node is outside selected roots');
    const meshIndex = idx(binding.meshIndex, meshes.length, 'meshIndex'), materialIndex = idx(binding.materialIndex, materials.length, 'materialIndex');
    const key = meshIndex + ':' + materialIndex;
    if (!pairs.has(key)) { pairs.set(key, pairs.size); gpuBytes += lengths[meshIndex]!.vertices * 64 + lengths[meshIndex]!.indices * 4; }
  }
  if (!Number.isSafeInteger(snapshotBytes) || snapshotBytes > maxSnapshotBytes || !Number.isSafeInteger(gpuBytes) || gpuBytes > maxGpuBytes) fail('scene logical payload budget exceeded');
  const materialDescriptors: GltfMaterialDescriptor[] = [], staticMaterials: StaticMaterial[] = [];
  let textureBytes = 0;
  const materialInputs = materials.map((input, i) => {
    const material = snapshotProgrammaticMaterial(input, bytes => {
      textureBytes += bytes;
      if (textureBytes > maxTextureBytes || snapshotBytes + textureBytes > maxSnapshotBytes ||
          gpuBytes + textureBytes > maxGpuBytes) fail('Programmatic scene texture budget exceeded');
    });
    const { descriptor, materialInfo } = describeProgrammaticMaterial(material, material.textures, i);
    materialDescriptors.push(descriptor);
    staticMaterials.push(materialInfo);
    return material;
  });
  snapshotBytes += textureBytes;
  const copies = meshes.map(mesh => {
    for (const value of mesh.positions) if (!Number.isFinite(value)) fail('mesh position must be finite');
    for (const value of mesh.normals) if (!Number.isFinite(value)) fail('mesh normal must be finite');
    for (const value of mesh.indices) if (value >= mesh.positions.length / 3) fail('mesh index out of range');
    const positions = mesh.positions.slice(), normals = mesh.normals.slice(), indices = mesh.indices.slice(), count = positions.length / 3;
    const make = (values: Float32Array, componentsPerElement = 3): StaticAttribute => ({
      values: Float64Array.from(values), count, componentsPerElement, componentType: 5126, normalized: false,
    });
    const attributes: Record<string, StaticAttribute> = { POSITION: make(positions), NORMAL: make(normals) };
    if (mesh.texcoords) {
      if (!mesh.texcoords.every(Number.isFinite)) fail('mesh UV0 must be finite');
      attributes.TEXCOORD_0 = make(mesh.texcoords, 2);
    }
    if (mesh.tangents) {
      for (let offset = 0; offset < mesh.tangents.length; offset += 4) {
        const [x, y, z, w] = mesh.tangents.subarray(offset, offset + 4);
        if (!Number.isFinite(Math.hypot(x!, y!, z!)) || Math.hypot(x!, y!, z!) === 0 || (w !== 1 && w !== -1)) fail('Invalid mesh tangent basis');
      }
      attributes.TANGENT = make(mesh.tangents, 4);
    }
    return { positions, normals, indices, attributes };
  });
  const cloned = nodes.map((node, i) => new Node(node.name, localMatrices[i]));
  for (let i = 0; i < cloned.length; i++) if (parentIndices[i]! >= 0) cloned[parentIndices[i]!]!.add(cloned[i]!);
  for (const node of cloned) affine(node.worldMatrix);
  const primitives: StaticPrimitive[] = Array.from(pairs.entries(), ([key, meshIndex]) => {
    const [geometryIndex, materialIndex] = key.split(':').map(Number);
    const primitive: StaticPrimitive = { ...copies[geometryIndex!]!, meshIndex, primitiveIndex:0, mode:4, materialIndex:materialIndex! };
    validateProgrammaticMaterialGeometry(primitive, materialInputs[materialIndex!]!.textures);
    return primitive;
  });
  const meshInstances = meshBindings.map(binding => {
    const nodeIndex = index.get(binding.node)!;
    return { meshIndex:pairs.get(binding.meshIndex + ':' + binding.materialIndex)!, nodeIndex, node:cloned[nodeIndex]! };
  });
  const lightBindings: TerraProgrammaticLightBinding[] = lights.map(light => {
    record(light, 'light', ['node','kind','color','intensity','range','innerConeAngle','outerConeAngle']);
    const nodeIndex = index.get(light.node); if (nodeIndex === undefined) fail('light node is outside selected roots');
    const color = checkedColor(light.color), intensity = checkedIntensity(light.intensity);
    if (light.kind !== 'point' && light.kind !== 'directional' && light.kind !== 'spot') fail('unsupported light kind');
    if (light.kind === 'directional' && light.range !== undefined) fail('directional light cannot have range');
    if (light.kind !== 'spot' && (light.innerConeAngle !== undefined || light.outerConeAngle !== undefined)) fail('cone angles require a spot light');
    if (light.range !== undefined && (!Number.isFinite(light.range) || light.range <= 0)) fail('light range is invalid');
    const cones = light.kind === 'spot' ? { innerConeAngle:checkedCone(light.innerConeAngle ?? 0, 'inner cone angle'),
      outerConeAngle:checkedCone(light.outerConeAngle ?? Math.PI / 4, 'outer cone angle') } : {};
    return { nodeIndex, kind:light.kind, color, intensity, ...(light.range === undefined ? {} : { range:light.range }), ...cones };
  });
  const frozenLights = programmaticWorldLights(lightBindings, cloned);
  const updateState: TerraProgrammaticUpdateState = { parentIndices:parentIndices.slice(), localMatrices:localMatrices.map(m => m.slice()), lightBindings };
  const scene = { sceneIndex:null, roots:cloned.filter((_,i) => parentIndices[i] === -1), nodes:cloned, meshInstances,
    getNode: (nodeIndex:number) => cloned[nodeIndex] };
  const defaultParameters = normalizeGltfMaterialParameters();
  const defaultMaterial: GltfMaterialDescriptor = { sourceIndex:null, parameters:defaultParameters,
    textures:{baseColor:null,metallicRoughness:null,normal:null,occlusion:null,emissive:null} };
  const instanceMeshes: StaticPrimitive[] = limits.retainInstanceMeshes
    ? copies.map((geometry, meshIndex) => ({ ...geometry, meshIndex, primitiveIndex: 0, mode: 4 })) : [];
  return { parsed:{scene,primitives,materials:staticMaterials}, materials:{materials:materialDescriptors,defaultMaterial},
    instanceMeshes, lights:frozenLights, updateState, materialInputs, snapshotBytes, gpuBytes, textureBytes };
}
