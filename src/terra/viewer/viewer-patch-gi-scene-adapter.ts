import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  evaluateTerraPointLightAtPatch,
  TERRA_PATCH_GI_MAX_RADIANCE,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraDiffusePointLight,
  type TerraGiTriangle,
} from '../gi/patch/patch-diffuse-gi.ts';
import { evaluateTerraPatchGiSpotLightAtPatch, type TerraPatchGiSpotLight } from '../gi/patch/patch-gi-punctual-source.ts';
import {
  evaluateTerraDirectionalPatchLightCpu,
  type TerraDirectionalPatchLight,
} from '../gi/patch/patch-directional-light.ts';
import type { StaticSceneGLB } from '../gltf/gltf-static-scene.ts';
import type { StaticMaterial, StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import { evaluateGltfEmissiveRadiance } from '../gltf/materials/gltf-emissive-strength.ts';
import { determinant3x3, inverseTranspose3x3 } from '../geometry/normal-transform.ts';
import { validateWorldGiBaseColorGeometry } from '../gi/world/world-gi-base-color-geometry.ts';

export const VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES = 1024;
export const VIEWER_PATCH_GI_MAX_MESH_INSTANCES = 4096;
/** Bounds direct-light CPU evaluation and temporal-signature size per frame. */
export const VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS = 8;

export type ViewerPatchGiDirectLight =
  | { readonly kind: 'point'; readonly light: TerraDiffusePointLight }
  | { readonly kind: 'directional'; readonly light: TerraDirectionalPatchLight }
  | { readonly kind: 'spot'; readonly light: TerraPatchGiSpotLight };

export interface ViewerPatchGiSceneAdapterOptions {
  /** Upper bound for sampled receiver/emitter patches; at most the solver's 128. */
  readonly maxPatches?: number;
  /** All eligible OPAQUE triangles are retained as blockers; at most the solver's 256. */
  readonly maxBlockerTriangles?: number;
  /** Bounds input traversal and lookup-table creation before output allocation. */
  readonly maxSourcePrimitives?: number;
  readonly maxMeshInstances?: number;
  /** Optional legacy single source; mutually exclusive with directLights. */
  readonly directLight?: ViewerPatchGiDirectLight;
  /** Bounded list of direct sources summed in linear radiance before one-bounce solve. */
  readonly directLights?: readonly ViewerPatchGiDirectLight[];
}

export interface ViewerPatchGiSceneAdapterResult {
  readonly patches: readonly TerraDiffusePatch[];
  readonly blockerTriangles: readonly TerraGiTriangle[];
  readonly sourceTriangleCount: number;
  readonly opaquePrimitiveInstanceCount: number;
  readonly skippedNonOpaquePrimitiveInstanceCount: number;
  readonly sampledPatchCount: number;
  readonly patchSampling: 'all-triangles';
  readonly directRadianceSource: 'none' | 'point-light' | 'directional-light' | 'spot-light' | 'mixed-lights';
  readonly directLightCount: number;
  /** Number of source patches with nonzero constant emissive radiance. */
  readonly emissivePatchCount: number;
}

export class ViewerPatchGiSceneAdapterError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'ViewerPatchGiSceneAdapterError';
  }
}

interface TriangleRecord {
  readonly triangle: TerraGiTriangle;
  readonly patch: TerraDiffusePatch;
  readonly emission: readonly [number, number, number];
}

function validatePositiveLimit(value: number, maximum: number, label: string): number {
  if (!Number.isSafeInteger(value) || value <= 0 || value > maximum) {
    throw new ViewerPatchGiSceneAdapterError(`${label} must be an integer in [1, ${maximum}]`);
  }
  return value;
}

function validateScene(scene: StaticSceneGLB, maxPrimitives: number, maxInstances: number): void {
  if (!scene || typeof scene !== 'object' || !Array.isArray(scene.primitives) ||
      !Array.isArray(scene.materials) || !scene.scene || !Array.isArray(scene.scene.meshInstances)) {
    throw new ViewerPatchGiSceneAdapterError('scene must be a parsed StaticSceneGLB with a selected scene');
  }
  if (scene.primitives.length > maxPrimitives) {
    throw new ViewerPatchGiSceneAdapterError('source primitive count exceeds maxSourcePrimitives');
  }
  if (scene.scene.meshInstances.length > maxInstances) {
    throw new ViewerPatchGiSceneAdapterError('selected scene mesh instances exceed maxMeshInstances');
  }
}

function materialForPrimitive(
  scene: StaticSceneGLB,
  primitive: StaticPrimitive,
  worldTextured = false,
): {
  readonly material: StaticMaterial | undefined;
  readonly albedo: readonly [number, number, number];
  readonly emission: readonly [number, number, number];
} {
  if (primitive.materialIndex === undefined) {
    if (worldTextured) throw new ViewerPatchGiSceneAdapterError('world textured geometry requires a material');
    // glTF's default metallic-roughness material is metallicFactor=1, so it has no diffuse share.
    return { material: undefined, albedo: [0, 0, 0], emission: [0, 0, 0] };
  }
  if (!Number.isSafeInteger(primitive.materialIndex) || primitive.materialIndex < 0 ||
      primitive.materialIndex >= scene.materials.length) {
    throw new ViewerPatchGiSceneAdapterError('primitive references an invalid material index');
  }
  const material = scene.materials[primitive.materialIndex]!;
  if (worldTextured) validateWorldGiBaseColorGeometry(material, primitive);
  if (!material || (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND')) {
    throw new ViewerPatchGiSceneAdapterError('material alphaMode is unsupported');
  }
  if (material.alphaMode !== 'OPAQUE') return { material, albedo: [0, 0, 0], emission: [0, 0, 0] };
  if (material.textureInfos?.emissive !== null && material.textureInfos?.emissive !== undefined) {
    throw new ViewerPatchGiSceneAdapterError('emissive textures are unsupported; emissive texture color is not sampled');
  }
  if (!ArrayBuffer.isView(material.baseColorFactor) || material.baseColorFactor.length < 3) {
    throw new ViewerPatchGiSceneAdapterError('material baseColorFactor must contain at least three finite values');
  }
  if (!worldTextured && material.textureInfos && Object.values(material.textureInfos).some((info) => info !== null)) {
    throw new ViewerPatchGiSceneAdapterError('textured materials are unsupported; texture color is not sampled');
  }
  if (!ArrayBuffer.isView(material.emissiveFactor) || material.emissiveFactor.length !== 3 ||
      ![0, 1, 2].every((index) => Number.isFinite(material.emissiveFactor[index]) &&
        material.emissiveFactor[index]! >= 0 && material.emissiveFactor[index]! <= 1)) {
    throw new ViewerPatchGiSceneAdapterError('material emissiveFactor must contain three finite linear values in [0, 1]');
  }
  let emission: readonly [number, number, number];
  try {
    const evaluated = evaluateGltfEmissiveRadiance(
      material.emissiveFactor,
      [1, 1, 1],
      material.emissiveStrength ?? 1,
    );
    emission = [evaluated[0]!, evaluated[1]!, evaluated[2]!];
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new ViewerPatchGiSceneAdapterError('material emissive radiance is invalid: ' + detail, { cause: error });
  }
  if (emission.some((value) => value > TERRA_PATCH_GI_MAX_RADIANCE)) {
    throw new ViewerPatchGiSceneAdapterError(
      'material emissive radiance exceeds the one-bounce solver limit ' + TERRA_PATCH_GI_MAX_RADIANCE,
    );
  }
  if (!Number.isFinite(material.metallicFactor) || material.metallicFactor < 0 || material.metallicFactor > 1) {
    throw new ViewerPatchGiSceneAdapterError('material metallicFactor must be finite and in [0, 1]');
  }
  const diffuseWeight = 1 - material.metallicFactor;
  const albedo = [0, 1, 2].map((index) => {
    const value = material.baseColorFactor[index]!;
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new ViewerPatchGiSceneAdapterError('material baseColorFactor RGB must be finite and in [0, 1]');
    }
    return Math.fround(value * diffuseWeight);
  }) as [number, number, number];
  // World-only geometry supplies positions/normals; texture energy is sampled
  // later on GPU. Zero prevents these placeholders becoming fake patch light.
  return { material, albedo: worldTextured ? [0, 0, 0] : albedo, emission };
}

function validateWorldMatrix(matrix: ArrayLike<number>, label: string): void {
  if (matrix.length !== 16) throw new ViewerPatchGiSceneAdapterError(label + ' must contain 16 values');
  for (let index = 0; index < 16; index += 1) {
    if (!Number.isFinite(matrix[index])) {
      throw new ViewerPatchGiSceneAdapterError(label + ' contains a non-finite value');
    }
  }
  if (Math.abs(matrix[3]!) > 1e-6 || Math.abs(matrix[7]!) > 1e-6 ||
      Math.abs(matrix[11]!) > 1e-6 || Math.abs(matrix[15]! - 1) > 1e-6) {
    throw new ViewerPatchGiSceneAdapterError(label + ' must be affine; projective node transforms are unsupported');
  }
}

function transformPosition(
  positions: Float32Array,
  vertexIndex: number,
  matrix: ArrayLike<number>,
  label: string,
): [number, number, number] {
  const sourceOffset = vertexIndex * 3;
  if (!Number.isSafeInteger(vertexIndex) || vertexIndex < 0 || sourceOffset + 2 >= positions.length) {
    throw new ViewerPatchGiSceneAdapterError(label + ' index references a missing vertex');
  }
  const x = positions[sourceOffset]!;
  const y = positions[sourceOffset + 1]!;
  const z = positions[sourceOffset + 2]!;
  if (![x, y, z].every(Number.isFinite)) {
    throw new ViewerPatchGiSceneAdapterError(label + ' contains a non-finite position');
  }
  const world: [number, number, number] = [
    Math.fround(matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!),
    Math.fround(matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!),
    Math.fround(matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!),
  ];
  if (!world.every(Number.isFinite) || world.some((value) => Math.abs(value) > 1e4)) {
    throw new ViewerPatchGiSceneAdapterError(label + ' world position is outside the GI solver range [-10000, 10000]');
  }
  return world;
}

function subtract(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}

function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [
    a[1]! * b[2]! - a[2]! * b[1]!,
    a[2]! * b[0]! - a[0]! * b[2]!,
    a[0]! * b[1]! - a[1]! * b[0]!,
  ];
}

function recordTriangle(
  a: [number, number, number],
  b: [number, number, number],
  c: [number, number, number],
  albedo: readonly [number, number, number],
  emission: readonly [number, number, number],
  label: string,
  mirrored: boolean,
): TriangleRecord {
  const twiceAreaVector = cross(subtract(b, a), subtract(c, a));
  const twiceArea = Math.hypot(...twiceAreaVector);
  if (!Number.isFinite(twiceArea) || twiceArea <= 1e-10) {
    throw new ViewerPatchGiSceneAdapterError(label + ' is degenerate after world transform');
  }
  const area = Math.fround(twiceArea * 0.5);
  if (!Number.isFinite(area) || area <= 0 || area > 1e4) {
    throw new ViewerPatchGiSceneAdapterError(label + ' area is outside the GI solver range (0, 10000]');
  }
  const triangle: TerraGiTriangle = Object.freeze({ a, b, c });
  const patch: TerraDiffusePatch = Object.freeze({
    center: Object.freeze([
      Math.fround((a[0] + b[0] + c[0]) / 3),
      Math.fround((a[1] + b[1] + c[1]) / 3),
      Math.fround((a[2] + b[2] + c[2]) / 3),
    ]) as readonly [number, number, number],
    area,
    normal: Object.freeze([
      Math.fround((mirrored ? -twiceAreaVector[0]! : twiceAreaVector[0]!) / twiceArea),
      Math.fround((mirrored ? -twiceAreaVector[1]! : twiceAreaVector[1]!) / twiceArea),
      Math.fround((mirrored ? -twiceAreaVector[2]! : twiceAreaVector[2]!) / twiceArea),
    ]) as readonly [number, number, number],
    albedo,
    radiance: emission,
  });
  return { triangle, patch, emission };
}

/**
 * Extract bounded world-space one-bounce GI inputs from exactly the selected
 * static GLB scene. All OPAQUE triangles are kept as blockers. Receiver/source
 * patches are one-to-one with source triangles. If either patch or blocker caps
 * would be exceeded, preparation fails instead of returning an incomplete
 * representation. A caller may provide up to eight point, directional, or spot lights;
 * their linear contributions are summed into outgoing patch radiance before
 * one bounce, with overflow rejected against the solver's per-patch cap.
 * Non-emissive patches have zero outgoing radiance
 * without direct light. MASK/BLEND primitive instances are omitted from both
 * patches and blockers. MASK alpha coverage and BLEND transmission are not
 * evaluated and can leak light. Vertex colors, double-sided opaque materials,
 * emissive textures, and other textures are unsupported. Constant emissiveFactor
 * is linear RGB; validated emissiveStrength multiplies it before direct outgoing
 * radiance in linear space; no tone mapping is applied. This is a single-bounce diffuse
 * approximation, not dynamic GI, recursive transport, Lumen, or an IBL/ambient-light substitute.
 */
export function prepareViewerPatchGiScene(
  scene: StaticSceneGLB,
  options: ViewerPatchGiSceneAdapterOptions = {},
): ViewerPatchGiSceneAdapterResult {
  return prepareViewerPatchGiSceneInternal(scene, options, false);
}

/** Geometry-only world bounce input; patch albedo is not evaluated textured radiance. */
export function prepareViewerWorldGiTexturedGeometry(scene: StaticSceneGLB): ViewerPatchGiSceneAdapterResult {
  return prepareViewerPatchGiSceneInternal(scene, {}, true);
}

function prepareViewerPatchGiSceneInternal(
  scene: StaticSceneGLB,
  options: ViewerPatchGiSceneAdapterOptions,
  worldTextured: boolean,
): ViewerPatchGiSceneAdapterResult {
  if (!options || typeof options !== 'object') throw new ViewerPatchGiSceneAdapterError('options must be an object');
  const maxPatches = validatePositiveLimit(options.maxPatches ?? TERRA_PATCH_GI_MAX_PATCHES, TERRA_PATCH_GI_MAX_PATCHES, 'maxPatches');
  const maxBlockers = validatePositiveLimit(
    options.maxBlockerTriangles ?? TERRA_PATCH_GI_MAX_TRIANGLES,
    TERRA_PATCH_GI_MAX_TRIANGLES,
    'maxBlockerTriangles',
  );
  const maxPrimitives = validatePositiveLimit(
    options.maxSourcePrimitives ?? VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES,
    VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES,
    'maxSourcePrimitives',
  );
  const maxInstances = validatePositiveLimit(
    options.maxMeshInstances ?? VIEWER_PATCH_GI_MAX_MESH_INSTANCES,
    VIEWER_PATCH_GI_MAX_MESH_INSTANCES,
    'maxMeshInstances',
  );
  validateScene(scene, maxPrimitives, maxInstances);

  const primitivesByMesh = new Map<number, StaticPrimitive[]>();
  for (const primitive of scene.primitives) {
    if (!primitive || !Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 ||
        !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) {
      throw new ViewerPatchGiSceneAdapterError('primitive mesh/primitive indices are invalid');
    }
    const list = primitivesByMesh.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    primitivesByMesh.set(primitive.meshIndex, list);
  }

  const records: TriangleRecord[] = [];
  let opaquePrimitiveInstanceCount = 0;
  let skippedNonOpaquePrimitiveInstanceCount = 0;
  for (let instanceIndex = 0; instanceIndex < scene.scene.meshInstances.length; instanceIndex += 1) {
    const instance = scene.scene.meshInstances[instanceIndex]!;
    if (!instance || !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0) {
      throw new ViewerPatchGiSceneAdapterError('mesh instance ' + instanceIndex + ' is invalid');
    }
    const primitives = primitivesByMesh.get(instance.meshIndex);
    if (!primitives) continue;
    const matrix = instance.node.worldMatrix;
    validateWorldMatrix(matrix, 'mesh instance ' + instanceIndex + ' worldMatrix');
    // Match the raster normal matrix/front-face policy; a singular transform has
    // no defined orientation even when an individual triangle retains area.
    try { inverseTranspose3x3(matrix); } catch (error) {
      throw new ViewerPatchGiSceneAdapterError('mesh instance ' + instanceIndex + ' worldMatrix must have an invertible normal transform', { cause:error });
    }
    const mirrored = determinant3x3(matrix) < 0;
    for (const primitive of primitives) {
      if (primitive.mode !== 4 || !(primitive.positions instanceof Float32Array) ||
          !(primitive.indices instanceof Uint32Array) || primitive.positions.length % 3 !== 0 ||
          primitive.indices.length % 3 !== 0) {
        throw new ViewerPatchGiSceneAdapterError('mesh instance ' + instanceIndex + ' contains unsupported triangle geometry');
      }
      const { material, albedo, emission } = materialForPrimitive(scene, primitive, worldTextured);
      if (material && material.alphaMode !== 'OPAQUE') {
        skippedNonOpaquePrimitiveInstanceCount += 1;
        continue;
      }
      if (primitive.attributes && Object.prototype.hasOwnProperty.call(primitive.attributes, 'COLOR_0')) {
        throw new ViewerPatchGiSceneAdapterError('OPAQUE vertex COLOR_0 is unsupported; per-vertex diffuse albedo is not sampled');
      }
      if (material?.doubleSided) {
        throw new ViewerPatchGiSceneAdapterError('double-sided OPAQUE materials are unsupported');
      }
      opaquePrimitiveInstanceCount += 1;
      const triangleCount = primitive.indices.length / 3;
      if (records.length + triangleCount > maxBlockers) {
        throw new ViewerPatchGiSceneAdapterError(
          'selected OPAQUE triangle count exceeds maxBlockerTriangles; no partial blocker set was returned',
        );
      }
      for (let triangleIndex = 0; triangleIndex < triangleCount; triangleIndex += 1) {
        const first = triangleIndex * 3;
        const a = transformPosition(primitive.positions, primitive.indices[first]!, matrix, 'triangle ' + triangleIndex);
        const b = transformPosition(primitive.positions, primitive.indices[first + 1]!, matrix, 'triangle ' + triangleIndex);
        const c = transformPosition(primitive.positions, primitive.indices[first + 2]!, matrix, 'triangle ' + triangleIndex);
        records.push(recordTriangle(a, b, c, albedo, emission, 'triangle ' + triangleIndex, mirrored));
      }
    }
  }
  if (records.length === 0) {
    throw new ViewerPatchGiSceneAdapterError('selected scene has no supported OPAQUE triangles for one-bounce transport');
  }
  if (records.length > maxPatches) {
    throw new ViewerPatchGiSceneAdapterError(
      'selected OPAQUE triangle count exceeds maxPatches; no partial patch set was returned',
    );
  }

  const patches: TerraDiffusePatch[] = records.map((record) => record.patch);
  const blockerTriangles = records.map((record) => record.triangle);
  const checked = validateTerraPatchGiInput(patches, blockerTriangles);
  const base = Object.freeze({
    patches: Object.freeze(checked.patches),
    blockerTriangles: Object.freeze(checked.triangles),
    sourceTriangleCount: records.length,
    opaquePrimitiveInstanceCount,
    skippedNonOpaquePrimitiveInstanceCount,
    sampledPatchCount: checked.patches.length,
    patchSampling: 'all-triangles' as const,
    directRadianceSource: 'none' as const,
    directLightCount: 0,
    emissivePatchCount: records.reduce((count, record) => count + (record.emission.some((value) => value > 0) ? 1 : 0), 0),
  });
  return applyViewerPatchGiDirectLights(base, options);
}

/** Apply only changing direct sources to immutable cached world geometry/material patches. */
export function applyViewerPatchGiDirectLights(
  base: ViewerPatchGiSceneAdapterResult,
  options: Pick<ViewerPatchGiSceneAdapterOptions, 'directLight' | 'directLights'> = {},
): ViewerPatchGiSceneAdapterResult {
  if (!base || typeof base !== 'object' || !Array.isArray(base.patches) ||
      !Array.isArray(base.blockerTriangles) || base.patches.length !== base.blockerTriangles.length ||
      base.patches.length < 1 || base.patches.length > TERRA_PATCH_GI_MAX_PATCHES ||
      base.blockerTriangles.length > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new ViewerPatchGiSceneAdapterError('base GI geometry is invalid or exceeds solver limits');
  }
  if (options.directLight !== undefined && options.directLights !== undefined) {
    throw new ViewerPatchGiSceneAdapterError('provide directLight or directLights, not both');
  }
  const directLights = options.directLights === undefined
    ? (options.directLight === undefined ? [] : [options.directLight])
    : options.directLights;
  if (!Array.isArray(directLights) || directLights.length > VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS) {
    throw new ViewerPatchGiSceneAdapterError('directLights must be an array with at most ' + VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS + ' entries');
  }
  const patches: TerraDiffusePatch[] = base.patches.map((patch) => Object.freeze({
    ...patch,
    radiance: Object.freeze([...patch.radiance]) as readonly [number, number, number],
  }));
  const kinds = new Set<'point' | 'directional' | 'spot'>();
  for (let lightIndex = 0; lightIndex < directLights.length; lightIndex += 1) {
    if (!Object.prototype.hasOwnProperty.call(directLights, lightIndex)) {
      throw new ViewerPatchGiSceneAdapterError('directLights must be dense');
    }
    const directLight = directLights[lightIndex];
    if (!directLight || typeof directLight !== 'object' ||
        (directLight.kind !== 'point' && directLight.kind !== 'directional' && directLight.kind !== 'spot')) {
      throw new ViewerPatchGiSceneAdapterError('directLights[' + lightIndex + '].kind must be point, directional, or spot');
    }
    kinds.add(directLight.kind);
    if (directLight.kind === 'directional') {
      const radiance = evaluateTerraDirectionalPatchLightCpu(patches, base.blockerTriangles, directLight.light);
      for (let index = 0; index < patches.length; index += 1) {
        const previous = patches[index]!.radiance;
        const next = [0, 1, 2].map(channel => Math.fround(previous[channel]! + radiance[index * 3 + channel]!)) as [number, number, number];
        if (!next.every(value => Number.isFinite(value) && value >= 0 && value <= TERRA_PATCH_GI_MAX_RADIANCE)) {
          throw new ViewerPatchGiSceneAdapterError('summed direct/emissive outgoing radiance exceeds the one-bounce solver limit');
        }
        patches[index] = Object.freeze({ ...patches[index]!, radiance: Object.freeze(next) });
      }
    } else {
      patches.forEach((patch, index) => {
        const directRadiance = directLight.kind === 'point'
          ? evaluateTerraPointLightAtPatch(patch, directLight.light, base.blockerTriangles)
          : evaluateTerraPatchGiSpotLightAtPatch(patch, directLight.light, base.blockerTriangles);
        const next = [0, 1, 2].map(channel => Math.fround(patch.radiance[channel]! + directRadiance[channel]!)) as [number, number, number];
        if (!next.every(value => Number.isFinite(value) && value >= 0 && value <= TERRA_PATCH_GI_MAX_RADIANCE)) {
          throw new ViewerPatchGiSceneAdapterError('summed direct/emissive outgoing radiance exceeds the one-bounce solver limit');
        }
        patches[index] = Object.freeze({ ...patch, radiance: Object.freeze(next) });
      });
    }
  }
  const checked = validateTerraPatchGiInput(patches, base.blockerTriangles);
  // Deep-freeze the public snapshot as well as its containers: controller and
  // cache callers receive these records and must not be able to mutate retained
  // geometry or a direct-radiance cache entry through nested vector arrays.
  const immutablePatches = Object.freeze(checked.patches.map((patch) => Object.freeze({
    ...patch,
    center: Object.freeze([...patch.center]) as TerraDiffusePatch['center'],
    normal: Object.freeze([...patch.normal]) as TerraDiffusePatch['normal'],
    albedo: Object.freeze([...patch.albedo]) as TerraDiffusePatch['albedo'],
    radiance: Object.freeze([...patch.radiance]) as TerraDiffusePatch['radiance'],
  })));
  const immutableTriangles = Object.freeze(checked.triangles.map((triangle) => Object.freeze({
    a: Object.freeze([...triangle.a]) as TerraGiTriangle['a'],
    b: Object.freeze([...triangle.b]) as TerraGiTriangle['b'],
    c: Object.freeze([...triangle.c]) as TerraGiTriangle['c'],
  })));
  const directRadianceSource: ViewerPatchGiSceneAdapterResult['directRadianceSource'] =
    kinds.size > 1 ? 'mixed-lights' : kinds.has('point') ? 'point-light' :
      kinds.has('directional') ? 'directional-light' : kinds.has('spot') ? 'spot-light' : 'none';
  return Object.freeze({
    patches: immutablePatches,
    blockerTriangles: immutableTriangles,
    sourceTriangleCount: base.sourceTriangleCount,
    opaquePrimitiveInstanceCount: base.opaquePrimitiveInstanceCount,
    skippedNonOpaquePrimitiveInstanceCount: base.skippedNonOpaquePrimitiveInstanceCount,
    sampledPatchCount: checked.patches.length,
    patchSampling: 'all-triangles',
    directRadianceSource,
    directLightCount: directLights.length,
    emissivePatchCount: base.emissivePatchCount,
  });
}
