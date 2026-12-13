/**
 * Fail-closed routing for standalone glTF material draw pipelines.
 *
 * This maps parsed source materials to PBR or KHR_materials_unlit variants and
 * carries the per-material alpha/culling state. It does not create GPU objects;
 * callers must provide the exact compatible pipeline variant at draw time.
 */
import { KHR_MATERIALS_UNLIT, type GltfUnlitMaterialDescriptors } from './gltf-unlit-materials.ts';
import type { StaticMeshGLB, StaticPrimitive } from '../gltf-static-mesh.ts';

export type GltfMaterialPipelineKind = 'pbr' | 'unlit';
export type GltfMaterialAlphaMode = 'OPAQUE' | 'MASK' | 'BLEND';

export interface GltfMaterialDrawPlan {
  readonly primitiveIndex: number;
  readonly meshIndex: number;
  readonly materialIndex: number | null;
  readonly pipeline: GltfMaterialPipelineKind;
  readonly alphaMode: GltfMaterialAlphaMode;
  readonly doubleSided: boolean;
  /** Stable key includes shading, alpha coverage and raster culling state. */
  readonly pipelineKey: string;
}

export class GltfMaterialPipelineError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMaterialPipelineError';
  }
}

function objectOrNull(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function pipelineKey(
  pipeline: GltfMaterialPipelineKind,
  alphaMode: GltfMaterialAlphaMode,
  doubleSided: boolean,
): string {
  return pipeline + ':' + alphaMode + ':' + (doubleSided ? 'double' : 'single');
}

/**
 * Build per-primitive draw routes from the same source material order used by
 * parseStaticGLB and resolveGltfUnlitMaterialDescriptors. A recognized unlit
 * material can never silently fall back to PBR if descriptors disagree.
 */
export function prepareGltfMaterialDrawPlan(
  documentValue: unknown,
  scene: Pick<StaticMeshGLB, 'primitives' | 'materials'>,
  unlit: GltfUnlitMaterialDescriptors,
): readonly GltfMaterialDrawPlan[] {
  const document = objectOrNull(documentValue);
  if (!document) throw new GltfMaterialPipelineError('glTF document must be an object');
  if (!scene || !Array.isArray(scene.primitives) || !Array.isArray(scene.materials)) {
    throw new GltfMaterialPipelineError('static scene must contain primitive and material arrays');
  }
  if (!unlit || !Array.isArray(unlit.materials) || unlit.materials.length !== scene.materials.length) {
    throw new GltfMaterialPipelineError('unlit descriptors must preserve the static material array length');
  }
  const sourceMaterials = document.materials === undefined ? [] : document.materials;
  if (!Array.isArray(sourceMaterials) || sourceMaterials.length !== scene.materials.length) {
    throw new GltfMaterialPipelineError('source glTF and static material arrays must have matching lengths');
  }
  const sourceUnlitPresent = sourceMaterials.some((value) => {
    const material = objectOrNull(value);
    const extensions = objectOrNull(material?.extensions);
    return extensions !== null && Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_UNLIT);
  });
  if (sourceUnlitPresent) {
    const used = document.extensionsUsed;
    if (!Array.isArray(used) || !used.includes(KHR_MATERIALS_UNLIT)) {
      throw new GltfMaterialPipelineError('KHR_materials_unlit material is missing from extensionsUsed');
    }
  }

  for (let index = 0; index < sourceMaterials.length; index += 1) {
    const source = objectOrNull(sourceMaterials[index]);
    if (!source) throw new GltfMaterialPipelineError('materials[' + index + '] must be an object');
    const extensions = objectOrNull(source.extensions);
    const sourceIsUnlit = extensions !== null &&
      Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_UNLIT);
    const descriptor = unlit.materials[index];
    if (sourceIsUnlit && (!descriptor || descriptor.sourceIndex !== index)) {
      throw new GltfMaterialPipelineError('materials[' + index + '] has KHR_materials_unlit but no matching unlit descriptor');
    }
    if (descriptor && (!sourceIsUnlit || descriptor.sourceIndex !== index)) {
      throw new GltfMaterialPipelineError('unlit descriptor at index ' + index + ' does not match its source material');
    }
  }

  const draws: GltfMaterialDrawPlan[] = [];
  for (let primitiveIndex = 0; primitiveIndex < scene.primitives.length; primitiveIndex += 1) {
    const primitive = scene.primitives[primitiveIndex] as StaticPrimitive;
    if (!primitive || !Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 ||
        !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) {
      throw new GltfMaterialPipelineError('primitive ' + primitiveIndex + ' has invalid source identity');
    }
    const materialIndex = primitive.materialIndex ?? null;
    let pipeline: GltfMaterialPipelineKind = 'pbr';
    let alphaMode: GltfMaterialAlphaMode = 'OPAQUE';
    let doubleSided = false;
    if (materialIndex !== null) {
      if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= scene.materials.length) {
        throw new GltfMaterialPipelineError('primitive ' + primitiveIndex + ' references a missing material');
      }
      const material = scene.materials[materialIndex];
      const descriptor = unlit.materials[materialIndex];
      if (!material || (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND') ||
          typeof material.doubleSided !== 'boolean') {
        throw new GltfMaterialPipelineError('material ' + materialIndex + ' has invalid alpha/culling state');
      }
      if (descriptor) pipeline = 'unlit';
      alphaMode = material.alphaMode;
      doubleSided = material.doubleSided;
    }
    draws.push(Object.freeze({
      primitiveIndex,
      meshIndex: primitive.meshIndex,
      materialIndex,
      pipeline,
      alphaMode,
      doubleSided,
      pipelineKey: pipelineKey(pipeline, alphaMode, doubleSided),
    }));
  }
  return Object.freeze(draws);
}

/** Select exactly the planned variant; an unavailable unlit variant never falls through to lit PBR. */
export function requireGltfMaterialPipeline<T>(
  draw: GltfMaterialDrawPlan,
  pipelines: ReadonlyMap<string, T>,
): T {
  const pipeline = pipelines.get(draw.pipelineKey);
  if (pipeline === undefined) {
    throw new GltfMaterialPipelineError(
      'required ' + draw.pipelineKey + ' pipeline is unavailable; refusing a different material fallback',
    );
  }
  return pipeline;
}
