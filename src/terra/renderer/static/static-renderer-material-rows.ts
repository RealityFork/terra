import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticMaterial } from '../../gltf/gltf-static-mesh.ts';
import type { GltfPbrMaterialTextureSet } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from './static-renderer-emissive-strength.ts';
import { assertTerraViewerIorClearcoatContext, prepareTerraViewerIorClearcoatMaterial } from '../../viewer/materials/viewer-ior-clearcoat-pbr.ts';
import { prepareTerraViewerIorSpecularMaterial } from '../../viewer/materials/viewer-ior-specular-pbr.ts';
import { prepareTerraViewerIorSpecularClearcoatMaterial } from '../../viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';

import { failStaticRenderer as fail } from './static-renderer-error.ts';
import { packViewerBaseColorUvTransform } from '../../viewer/materials/viewer-base-color-uv.ts';
import { packViewerPbrTextureUvTransforms, type ViewerPbrTextureUvTransforms } from '../../viewer/materials/viewer-pbr-texture-uv.ts';
import type { GltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';

export const MATERIAL_BYTES = 160;

export function defaultMaterial(): StaticMaterial {
  return {
    baseColorFactor: new Float32Array([1, 1, 1, 1]),
    metallicFactor: 1,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode: 'OPAQUE',
    alphaCutoff: 0.5,
    doubleSided: false,
  };
}

export function packMaterial(
  material: StaticMaterial,
  pbrTextures?: GltfPbrMaterialTextureSet,
  baseColorTransform?: GltfTextureTransformGpuInputs,
  pbrTransforms?: ViewerPbrTextureUvTransforms,
  allowBaseColorUv1 = false,
): Float32Array {
  const data = new Float32Array(MATERIAL_BYTES / 4);
  data.set(material.baseColorFactor, 0);
  const emissive = prepareTerraStaticRendererEmissiveMaterial(material, 'material', true);
  data.set(emissive.uniform, 4);
  data[8] = material.metallicFactor;
  data[9] = material.roughnessFactor;
  data[10] = material.doubleSided ? 1 : 0;
  data[11] = pbrTextures?.normal?.scale ?? 1;
  // alpha.x selects OPAQUE, MASK or BLEND; alpha.z carries occlusion texture strength.
  data[12] = material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0;
  data[13] = material.alphaCutoff;
  data[14] = pbrTextures?.occlusion?.strength ?? 1;
  data.set(packViewerBaseColorUvTransform(baseColorTransform, allowBaseColorUv1), 16);
  data.set(packViewerPbrTextureUvTransforms(pbrTransforms), 24);
  return data;
}

export function prepareTerraStaticGlbRendererIorClearcoatMaterialRows(
  scene: StaticSceneGLB,
  documentValue: unknown,
  enabled: boolean,
  preferIorSpecularForIorOnly = false,
  tripleHandled = false,
): Map<number, Float32Array> {
  const document = documentValue as Record<string, unknown>;
  const rawMaterials = Array.isArray(document.materials) ? document.materials : [];
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const selectedMaterials = new Set<number>();
  for (const primitive of scene.primitives) {
    if (selectedMeshes.has(primitive.meshIndex) && primitive.materialIndex !== undefined) selectedMaterials.add(primitive.materialIndex);
  }
  const result = new Map<number, Float32Array>();
  for (const materialIndex of selectedMaterials) {
    const raw = rawMaterials[materialIndex];
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const rawMaterial = raw as Record<string, unknown>;
    const extensions = rawMaterial.extensions;
    if (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions)) continue;
    const extensionRecord = extensions as Record<string, unknown>;
    const hasIor = Object.prototype.hasOwnProperty.call(extensionRecord, 'KHR_materials_ior');
    const hasIorSpecular = Object.prototype.hasOwnProperty.call(extensionRecord, 'KHR_materials_specular');
    const hasClearcoat = Object.prototype.hasOwnProperty.call(extensionRecord, 'KHR_materials_clearcoat');
    if (hasIorSpecular && hasClearcoat) {
      if (tripleHandled) continue;
      fail('same-material IOR+specular+clearcoat requires the explicit 208-byte renderer capability');
    }
    const usesIorClearcoat = hasClearcoat || (hasIor && !hasIorSpecular && !preferIorSpecularForIorOnly);
    if (!usesIorClearcoat || scene.materials[materialIndex]?.transmission) continue;
    if (!enabled) fail('KHR_materials_ior and KHR_materials_clearcoat require the explicit factor-only-direct renderer capability');
    const material = scene.materials[materialIndex];
    if (!material) fail('IOR+clearcoat material is missing from parsed scene');
    if (material.doubleSided) fail('IOR+clearcoat factor-only direct path supports single-sided materials only');
    if (Object.values(material.textureInfos ?? {}).some((value) => value !== null && value !== undefined)) {
      fail('IOR+clearcoat factor-only direct material textures are unsupported');
    }
    const otherExtensions = Object.keys(extensionRecord).some((name) =>
      name !== 'KHR_materials_ior' && name !== 'KHR_materials_clearcoat' && name !== 'KHR_materials_emissive_strength');
    assertTerraViewerIorClearcoatContext({
      alphaMode: material.alphaMode,
      renderPath: 'direct',
      lightingPath: 'single-punctual',
      punctualLightCount: 1,
      shadowPath: 'none',
      deformed: false,
      baseMaterialAbi: 'viewer-pbr-160',
      hasOtherMaterialExtension: otherExtensions,
      texturePath: 'none',
    });
    const packed = prepareTerraViewerIorClearcoatMaterial(document as never, materialIndex, packMaterial(material));
    if (packed.ior.specularGlossinessCompatibility) fail('IOR=0 specular-glossiness compatibility mode is unsupported by the factor-only shader');
    result.set(materialIndex, packed.values);
  }
  return result;
}

export function prepareTerraStaticGlbRendererIorSpecularClearcoatMaterialRows(
  scene: StaticSceneGLB,
  documentValue: unknown,
  enabled: boolean,
): Map<number, Float32Array> {
  const document = documentValue as Record<string, unknown>;
  const rawMaterials = Array.isArray(document.materials) ? document.materials : [];
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const selectedMaterials = new Set<number>();
  for (const primitive of scene.primitives) {
    if (selectedMeshes.has(primitive.meshIndex) && primitive.materialIndex !== undefined) selectedMaterials.add(primitive.materialIndex);
  }
  const result = new Map<number, Float32Array>();
  for (const materialIndex of selectedMaterials) {
    const raw = rawMaterials[materialIndex];
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const rawMaterial = raw as Record<string, unknown>;
    const rawExtensions = rawMaterial.extensions;
    if (rawExtensions === null || typeof rawExtensions !== 'object' || Array.isArray(rawExtensions)) continue;
    const extensions = rawExtensions as Record<string, unknown>;
    const hasSpecular = Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_specular');
    const hasClearcoat = Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_clearcoat');
    if (!hasSpecular || !hasClearcoat) continue;
    if (!enabled) fail('KHR_materials_specular + KHR_materials_clearcoat require the explicit 208-byte factor-only-direct renderer capability');
    const material = scene.materials[materialIndex];
    if (!material) fail('combined IOR/specular/clearcoat material is missing from parsed scene');
    if (material.alphaMode !== 'OPAQUE') fail('combined IOR/specular/clearcoat path supports OPAQUE materials only');
    if (material.doubleSided) fail('combined IOR/specular/clearcoat path supports single-sided materials only');
    if (Object.values(material.textureInfos ?? {}).some((value) => value !== null && value !== undefined)) {
      fail('combined factor-only IOR/specular/clearcoat material textures are unsupported');
    }
    const otherExtensions = Object.keys(extensions).some((name) =>
      name !== 'KHR_materials_ior' && name !== 'KHR_materials_specular' &&
      name !== 'KHR_materials_clearcoat' && name !== 'KHR_materials_emissive_strength');
    if (otherExtensions) fail('combined IOR/specular/clearcoat material has unsupported extensions');
    const packed = prepareTerraViewerIorSpecularClearcoatMaterial(document as never, materialIndex, packMaterial(material));
    if (packed.specular.ior.specularGlossinessCompatibility) fail('IOR=0 specular-glossiness compatibility mode is unsupported by the factor-only shader');
    result.set(materialIndex, packed.values);
  }
  return result;
}

export function prepareTerraStaticGlbRendererIorSpecularMaterialRows(
  scene: StaticSceneGLB,
  documentValue: unknown,
  enabled: boolean,
  preferIorClearcoatForIorOnly = false,
  tripleHandled = false,
): Map<number, Float32Array> {
  const document = documentValue as Record<string, unknown>;
  const rawMaterials = Array.isArray(document.materials) ? document.materials : [];
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const selectedMaterials = new Set<number>();
  for (const primitive of scene.primitives) {
    if (selectedMeshes.has(primitive.meshIndex) && primitive.materialIndex !== undefined) selectedMaterials.add(primitive.materialIndex);
  }
  const result = new Map<number, Float32Array>();
  for (const materialIndex of selectedMaterials) {
    const raw = rawMaterials[materialIndex];
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const extensions = (raw as Record<string, unknown>).extensions;
    if (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions)) continue;
    const extensionRecord = extensions as Record<string, unknown>;
    const hasIor = Object.prototype.hasOwnProperty.call(extensionRecord, 'KHR_materials_ior');
    const hasSpecular = Object.prototype.hasOwnProperty.call(extensionRecord, 'KHR_materials_specular');
    const hasClearcoat = Object.prototype.hasOwnProperty.call(extensionRecord, 'KHR_materials_clearcoat');
    if (hasSpecular && hasClearcoat) {
      if (tripleHandled) continue;
      fail('same-material IOR+specular+clearcoat requires the explicit 208-byte renderer capability');
    }
    const usesIorSpecular = hasSpecular || (hasIor && !hasClearcoat && !preferIorClearcoatForIorOnly);
    if (!usesIorSpecular || scene.materials[materialIndex]?.transmission) continue;
    const material = scene.materials[materialIndex];
    if (!material?.iorSpecular) fail('IOR+specular material descriptor is missing from parsed scene');
    if (!enabled) fail('KHR_materials_ior + KHR_materials_specular require the explicit factor-only-direct renderer capability');
    if (material.alphaMode !== 'OPAQUE') fail('IOR+specular factor-only direct path supports OPAQUE materials only');
    if (material.doubleSided) fail('IOR+specular factor-only direct path supports single-sided materials only');
    if (Object.values(material.textureInfos ?? {}).some((value) => value !== null && value !== undefined)) {
      fail('IOR+specular factor-only direct path rejects material textures');
    }
    const values = prepareTerraViewerIorSpecularMaterial(packMaterial(material), material.iorSpecular);
    result.set(materialIndex, values);
  }
  return result;
}

