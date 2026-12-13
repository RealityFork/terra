import { parseGLB, type GLB } from './glb.ts';
import {
  KHR_MATERIALS_ANISOTROPY,
  KHR_MATERIALS_IRIDESCENCE,
  type GltfIorClearcoatHandling,
  type GltfIorSpecularHandling,
} from './materials/gltf-materials.ts';
import { prepareSceneAnimations } from './animation/gltf-animated-scene.ts';
import type { GltfAnimationClip } from './animation/gltf-animation.ts';
import { importGltfScene, type ImportedGltfScene } from './gltf-scene.ts';
import { decodeStaticMesh, type StaticMaterial, type StaticPrimitive } from './gltf-static-mesh.ts';
import { KHR_LIGHTS_PUNCTUAL, parseGltfPunctualLights, type PunctualLightParseResult } from './lighting/gltf-punctual-lights.ts';
import { KHR_TEXTURE_TRANSFORM } from './materials/gltf-texture-transform.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from './materials/gltf-emissive-strength.ts';
import { KHR_MATERIALS_CLEARCOAT } from './materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from './materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from './materials/gltf-specular-materials.ts';
import { KHR_MATERIALS_SHEEN } from './materials/gltf-sheen-materials.ts';
import { KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME } from './materials/gltf-transmission-materials.ts';

/** A static mesh collection paired with the selected glTF scene and its mesh instances. */
export interface StaticSceneGLB {
  readonly scene: ImportedGltfScene;
  readonly primitives: readonly StaticPrimitive[];
  readonly materials: readonly StaticMaterial[];
}

/** A mesh scene paired with externally controlled animation clips. */
export interface AnimatedSceneGLB extends StaticSceneGLB {
  readonly animations: readonly GltfAnimationClip[];
  /** Present only when punctualLightsHandling is 'external'; node lights remain attached to scene node identities. */
  readonly punctualLights?: PunctualLightParseResult;
}

export interface StaticSceneGLBOptions {
  /** Decode the static POSITION/NORMAL subset of KHR_mesh_quantization. */
  meshQuantizationHandling?: 'reject' | 'decode';
  /** Validate and externally handle KHR_lights_punctual node bindings. */
  punctualLightsHandling?: 'reject' | 'external';
  /** Preserve core material TextureInfo records for an external renderer. Defaults to reject. */
  textureHandling?: 'reject' | 'external';
  /** Delegate KHR_texture_basisu image resolution to the asset consumer. */
  basisTextureHandling?: 'external';
  /** Validate KHR_texture_transform for a separate material shader. Defaults to reject. */
  textureTransformHandling?: 'reject' | 'external';
  /** Preserve validated KHR_materials_emissive_strength for an external CPU/GPU consumer. Defaults to reject. */
  emissiveStrengthHandling?: 'reject' | 'external';
  /** Validate IOR and clearcoat for an external shader. Only textured-external accepts clearcoat UV transforms. */
  iorClearcoatHandling?: GltfIorClearcoatHandling;
  /** Validate IOR and specular for an external shader. The textured mode accepts specular TextureInfo. */
  iorSpecularHandling?: GltfIorSpecularHandling;
  /** Validate factor-only IOR+specular+clearcoat material composition. Defaults to reject. */
  iorSpecularClearcoatHandling?: 'reject' | 'external';
  /** Compose the textured dielectric and sheen extensions in one external material. */
  layeredMaterialsHandling?: 'reject' | 'external';
  /** Preserve validated transmission, volume, and their IOR data. Defaults to reject. */
  transmissionHandling?: 'reject' | 'external';
  /** Validate KHR_materials_sheen for an external static material shader. */
  sheenHandling?: 'external';
  /** Validate KHR_materials_anisotropy for an external static material shader. */
  anisotropyHandling?: 'external';
  /** Validate KHR_materials_iridescence for an external static material shader. */
  iridescenceHandling?: 'external';
}

export interface AnimatedSceneGLBOptions {
  /** Preserve core textureInfo references for an external renderer. Defaults to reject. */
  textureHandling?: 'reject' | 'external';
  /** Delegate KHR_texture_basisu image resolution to the asset consumer. */
  basisTextureHandling?: 'external';
  /** Preserve validated KHR_texture_transform metadata for an external renderer. */
  textureTransformHandling?: 'reject' | 'external';
  /** Validate KHR_materials_emissive_strength for an external shader. Defaults to reject. */
  emissiveStrengthHandling?: 'reject' | 'external';
  /** Parse KHR_lights_punctual descriptors and allow its node extension data to remain external. Defaults to reject when required. */
  punctualLightsHandling?: 'reject' | 'external';
}

/**
 * Decode the supported static subset of a self-contained GLB 2.0, including
 * node hierarchy and per-node mesh references. Geometry remains mesh-local:
 * a renderer must use the node's worldMatrix for each mesh instance.
 *
 * Textures, skinning, animation, morphs, and required extensions are rejected
 * by the underlying mesh importer. This is not a complete glTF scene loader.
 */
export function parseStaticSceneGLB(
  input: ArrayBuffer | Uint8Array,
  requestedSceneIndex?: number,
  options: StaticSceneGLBOptions = {},
): StaticSceneGLB {
  return decodeStaticScene(parseGLB(input), requestedSceneIndex, options);
}

/** Consume an already parsed GLB within this import only. */
export function decodeStaticScene(
  parsed: GLB, requestedSceneIndex: number | undefined, options: StaticSceneGLBOptions,
): StaticSceneGLB {
  const document = parsed.json;
  const meshData = decodeStaticMesh(() => parsed, {
    sceneHandling: 'external',
    meshQuantizationHandling: options.meshQuantizationHandling,
    punctualLightsHandling: options.punctualLightsHandling,
    textureHandling: options.textureHandling,
    basisTextureHandling: options.basisTextureHandling,
    textureTransformHandling: options.textureTransformHandling,
    emissiveStrengthHandling: options.emissiveStrengthHandling,
    iorClearcoatHandling: options.iorClearcoatHandling,
    iorSpecularHandling: options.iorSpecularHandling,
    iorSpecularClearcoatHandling: options.iorSpecularClearcoatHandling,
    layeredMaterialsHandling: options.layeredMaterialsHandling,
    transmissionHandling: options.transmissionHandling,
    sheenHandling: options.sheenHandling,
    anisotropyHandling: options.anisotropyHandling,
    iridescenceHandling: options.iridescenceHandling,
  });
  const externalExtensions = [
    ...(options.meshQuantizationHandling === 'decode' ? ['KHR_mesh_quantization'] : []),
    ...(options.basisTextureHandling === 'external' ? ['KHR_texture_basisu'] : []),
    ...(options.punctualLightsHandling === 'external' ? [KHR_LIGHTS_PUNCTUAL] : []),
    ...(options.textureTransformHandling === 'external' || options.iorClearcoatHandling === 'textured-external' ||
      options.iorSpecularHandling === 'textured-external' || options.anisotropyHandling === 'external' ||
      options.iridescenceHandling === 'external' ? [KHR_TEXTURE_TRANSFORM] : []),
    ...(options.emissiveStrengthHandling === 'external' ? [KHR_MATERIALS_EMISSIVE_STRENGTH] : []),
    ...(options.sheenHandling === 'external' ? [KHR_MATERIALS_SHEEN] : []),
    ...(options.anisotropyHandling === 'external' ? [KHR_MATERIALS_ANISOTROPY] : []),
    ...(options.iridescenceHandling === 'external' ? [KHR_MATERIALS_IRIDESCENCE] : []),
    ...(options.iorClearcoatHandling && options.iorClearcoatHandling !== 'reject' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT] : []),
    ...(options.iorSpecularHandling && options.iorSpecularHandling !== 'reject' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR] : []),
    ...(options.iorSpecularClearcoatHandling === 'external' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT] : []),
    ...(options.transmissionHandling === 'external' ? [KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME, KHR_MATERIALS_IOR] : []),
  ];
  const scene = importGltfScene(document, requestedSceneIndex, { externalExtensions });
  return { scene, primitives: meshData.primitives, materials: meshData.materials };
}

/**
 * Parse mesh, hierarchy, and animation data from one self-contained GLB.
 *
 * Animation is returned as independent clips for the caller to update or reset.
 * This function does not blend clips or choose a playback policy.
 */
export function parseAnimatedSceneGLB(
  input: ArrayBuffer | Uint8Array,
  requestedSceneIndex?: number,
  options: AnimatedSceneGLBOptions = {},
): AnimatedSceneGLB {
  return decodeAnimatedScene(parseGLB(input), requestedSceneIndex, options);
}

/** Meshes, hierarchy and clips read the same document and binary payload. */
export function decodeAnimatedScene(
  parsed: GLB, requestedSceneIndex: number | undefined, options: AnimatedSceneGLBOptions,
): AnimatedSceneGLB {
  const meshData = decodeStaticMesh(() => parsed, {
    sceneHandling: 'external',
    animationHandling: 'external',
    textureHandling: options.textureHandling,
    basisTextureHandling: options.basisTextureHandling,
    textureTransformHandling: options.textureTransformHandling,
    emissiveStrengthHandling: options.emissiveStrengthHandling,
    punctualLightsHandling: options.punctualLightsHandling,
  });
  const punctualLights = options.punctualLightsHandling === 'external'
    ? parseGltfPunctualLights(parsed.json)
    : undefined;
  const externalExtensions = [
    ...(options.punctualLightsHandling === 'external' ? [KHR_LIGHTS_PUNCTUAL] : []),
    ...(options.basisTextureHandling === 'external' ? ['KHR_texture_basisu'] : []),
  ];
  const scene = importGltfScene(parsed.json, requestedSceneIndex, { externalExtensions });
  const buffers = parsed.bin === undefined ? [] : [parsed.bin];
  const animations = prepareSceneAnimations(parsed.json, buffers, scene, { externalExtensions, outsideSceneTargets: 'ignore' });
  return {
    scene,
    primitives: meshData.primitives,
    materials: meshData.materials,
    animations,
    ...(punctualLights === undefined ? {} : { punctualLights }),
  };
}
