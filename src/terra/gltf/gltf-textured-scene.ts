/**
 * Join core glTF mesh-local geometry, scene hierarchy, material descriptors,
 * and decoded image references for a self-contained GLB.
 *
 * This is a CPU-side import result, not a textured renderer. Geometry remains
 * mesh-local and scene nodes retain their transforms for a later renderer.
 */
import { parseGLB } from './glb.ts';
import {
  resolveGltfTextureImages,
  type GltfImageDocument,
  type GltfImageOptions,
  type GltfImageResolution,
} from './gltf-images.ts';
import {
  resolveGltfMaterialDescriptors,
  type GltfMaterialDescriptor,
  type GltfMaterialDescriptors,
} from './materials/gltf-materials.ts';
import { importGltfScene, type ImportedGltfScene } from './gltf-scene.ts';
import { decodeStaticMesh, type StaticPrimitive } from './gltf-static-mesh.ts';
import { prepareSceneAnimations } from './animation/gltf-animated-scene.ts';
import type { GltfAnimationClip } from './animation/gltf-animation.ts';
import { KHR_LIGHTS_PUNCTUAL, parseGltfPunctualLights, type PunctualLightParseResult } from './lighting/gltf-punctual-lights.ts';

export interface TexturedSceneGLBOptions extends GltfImageOptions {
  /** Decode static KHR_mesh_quantization POSITION/NORMAL; extended UV/tangent and animation are rejected. */
  meshQuantizationHandling?: 'reject' | 'decode';
  /** Optional source scenes[] index; defaults follow importGltfScene rules. */
  sceneIndex?: number;
  /** Validate/preserve KHR_texture_transform for an external UV consumer. Defaults to reject. */
  textureTransformHandling?: 'reject' | 'external';
  /** Validate KHR_materials_emissive_strength for an external shader. Defaults to reject. */
  emissiveStrengthHandling?: 'reject' | 'external';
  /** Validate/preserve KHR_materials_unlit for a dedicated external renderer. Defaults to reject. */
  unlitHandling?: 'reject' | 'external';
  /** Parse KHR_lights_punctual descriptors and allow its node extension data to remain external. Defaults to reject when required. */
  punctualLightsHandling?: 'reject' | 'external';
}

export interface TexturedSceneGLB {
  readonly scene: ImportedGltfScene;
  /** Geometry is decoded into mesh-local coordinates. */
  readonly primitives: readonly StaticPrimitive[];
  readonly materialDescriptors: GltfMaterialDescriptors;
  /** Texture image/sampler descriptors remain data-only and are indexed by glTF textures[]. */
  readonly textureImages: GltfImageResolution;
  /** Present only when punctualLightsHandling is 'external'; node lights remain attached to scene node identities. */
  readonly punctualLights?: PunctualLightParseResult;
  /** Closes the ImageBitmaps owned by textureImages. Idempotent. */
  dispose(): void;
}

/** A textured scene with prepared, caller-controlled TRS animation clips. */
export interface AnimatedTexturedSceneGLB extends TexturedSceneGLB {
  readonly animations: readonly GltfAnimationClip[];
}

export class TexturedSceneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TexturedSceneError';
  }
}

function assertTextureCoordinates(
  primitives: readonly StaticPrimitive[],
  materialDescriptors: GltfMaterialDescriptors,
): void {
  for (const primitive of primitives) {
    const material: GltfMaterialDescriptor = primitive.materialIndex === undefined
      ? materialDescriptors.defaultMaterial
      : materialDescriptors.materials[primitive.materialIndex]!;
    const textureInfos = Object.values(material.textures).filter((texture) => texture !== null);
    if (textureInfos.length === 0) continue;

    const label = `meshes[${primitive.meshIndex}].primitives[${primitive.primitiveIndex}]`;
    for (const texture of textureInfos) {
      const semantic = `TEXCOORD_${texture.texCoord}`;
      const uv = primitive.attributes[semantic];
      if (!uv) {
        throw new TexturedSceneError(`${label} uses a textured material but has no ${semantic} attribute`);
      }
      const positionCount = primitive.attributes.POSITION?.count;
      if (positionCount === undefined || uv.count !== positionCount) {
        throw new TexturedSceneError(
          `${label}.${semantic} count must match POSITION count ${String(positionCount)}`,
        );
      }
      if (uv.componentsPerElement !== 2) {
        throw new TexturedSceneError(`${label}.${semantic} must be a VEC2 accessor`);
      }
      const validFloat = uv.componentType === 5126 && !uv.normalized;
      const validNormalizedInteger =
        (uv.componentType === 5121 || uv.componentType === 5123) && uv.normalized;
      if (!validFloat && !validNormalizedInteger) {
        throw new TexturedSceneError(
          `${label}.${semantic} must be FLOAT VEC2 or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC2`,
        );
      }
    }
  }
}

async function parseTexturedSceneCore(
  input: ArrayBuffer | Uint8Array,
  options: TexturedSceneGLBOptions,
  animationHandling: 'reject' | 'external',
): Promise<AnimatedTexturedSceneGLB> {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new TexturedSceneError('options must be an object');
  }
  const {
    sceneIndex,
    createImageBitmap,
    maxImageBytes,
    maxDimension,
    maxPixels,
    textureTransformHandling = 'reject',
    emissiveStrengthHandling = 'reject',
    unlitHandling = 'reject',
    punctualLightsHandling = 'reject',
    meshQuantizationHandling = 'reject',
  } = options;
  const parsed = parseGLB(input);
  const quantized = Array.isArray(parsed.json.extensionsRequired) && parsed.json.extensionsRequired.includes('KHR_mesh_quantization');
  if (quantized && meshQuantizationHandling === 'decode' && animationHandling === 'external' &&
      Array.isArray(parsed.json.animations) && parsed.json.animations.length > 0) {
    throw new TexturedSceneError('Quantized textured animation is not supported');
  }
  const meshData = decodeStaticMesh(() => parsed, {
    sceneHandling: 'external',
    animationHandling,
    meshQuantizationHandling,
    textureHandling: 'external',
    textureTransformHandling,
    emissiveStrengthHandling,
    unlitHandling,
    punctualLightsHandling,
  });
  // Geometry validation above has fully handled this bounded subset. Independent
  // material/image resolvers receive a view without that already-handled extension.
  const document = quantized && meshQuantizationHandling === 'decode' ? (() => {
    const value = { ...parsed.json };
    for (const key of ['extensionsUsed', 'extensionsRequired'] as const) {
      const names = value[key];
      if (!Array.isArray(names)) continue;
      const remaining = names.filter(name => name !== 'KHR_mesh_quantization');
      if (remaining.length) value[key] = remaining;
      else delete value[key];
    }
    return value;
  })() : parsed.json;
  const punctualLights = punctualLightsHandling === 'external'
    ? parseGltfPunctualLights(document)
    : undefined;
  const externalExtensions = [
    ...(punctualLightsHandling === 'external' ? [KHR_LIGHTS_PUNCTUAL] : []),
    ...(textureTransformHandling === 'external' ? ['KHR_texture_transform'] : []),
    ...(emissiveStrengthHandling === 'external' ? ['KHR_materials_emissive_strength'] : []),
    ...(unlitHandling === 'external' ? ['KHR_materials_unlit'] : []),
  ];
  const scene = importGltfScene(document, sceneIndex, { externalExtensions });
  const buffers = parsed.bin === undefined ? [] : [parsed.bin];
  // Prepare clips and validate animation data before decoding images; malformed
  // animation therefore cannot leave ImageBitmaps allocated.
  const animations = animationHandling === 'external'
    ? prepareSceneAnimations(document, buffers, scene, { externalExtensions })
    : [];
  const documentTextures = document.textures;
  if (documentTextures !== undefined && !Array.isArray(documentTextures)) {
    throw new TexturedSceneError('textures must be an array');
  }
  const textureCount = Array.isArray(documentTextures) ? documentTextures.length : 0;
  const materialDescriptors = resolveGltfMaterialDescriptors(document, textureCount, {
    punctualLightsHandling,
    textureTransformHandling,
    emissiveStrengthHandling,
    unlitHandling,
  });
  const imageDocument = document.buffers === undefined
    ? { ...document, buffers: [] }
    : document;
  const textureImages = await resolveGltfTextureImages(imageDocument as unknown as GltfImageDocument, buffers, {
    ...(createImageBitmap === undefined ? {} : { createImageBitmap }),
    ...(maxImageBytes === undefined ? {} : { maxImageBytes }),
    ...(maxDimension === undefined ? {} : { maxDimension }),
    ...(maxPixels === undefined ? {} : { maxPixels }),
  });

  try {
    assertTextureCoordinates(meshData.primitives, materialDescriptors);
    return {
      scene,
      primitives: meshData.primitives,
      materialDescriptors,
      textureImages,
      animations,
      ...(punctualLights === undefined ? {} : { punctualLights }),
      dispose: () => textureImages.dispose(),
    };
  } catch (error) {
    textureImages.dispose();
    throw error;
  }
}

/**
 * Parse a static self-contained GLB's geometry, selected scene, core materials,
 * and embedded PNG/JPEG images. This public entry point continues to reject
 * animations. The caller owns the decoded ImageBitmaps and must call dispose().
 */
export async function parseTexturedSceneGLB(
  input: ArrayBuffer | Uint8Array,
  options: TexturedSceneGLBOptions = {},
): Promise<TexturedSceneGLB> {
  const parsed = await parseTexturedSceneCore(input, options, 'reject');
  return {
    scene: parsed.scene,
    primitives: parsed.primitives,
    materialDescriptors: parsed.materialDescriptors,
    textureImages: parsed.textureImages,
    ...(parsed.punctualLights === undefined ? {} : { punctualLights: parsed.punctualLights }),
    dispose: parsed.dispose,
  };
}

/**
 * Parse embedded texture data and prepare animation clips for a self-contained
 * GLB. Geometry is mesh-local. The result owns decoded ImageBitmaps until its
 * idempotent dispose() is called; clips apply TRS poses through the returned scene.
 */
export function parseAnimatedTexturedSceneGLB(
  input: ArrayBuffer | Uint8Array,
  options: TexturedSceneGLBOptions = {},
): Promise<AnimatedTexturedSceneGLB> {
  return parseTexturedSceneCore(input, options, 'external');
}
