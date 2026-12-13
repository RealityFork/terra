import { parseGLB } from '../gltf/glb.ts';
import { parseAnimatedSceneGLB, parseStaticSceneGLB } from '../gltf/gltf-static-scene.ts';
import { prepareSceneAnimations } from '../gltf/animation/gltf-animated-scene.ts';
import { importGltfScene } from '../gltf/gltf-scene.ts';
import { parseStaticGLB, type StaticMaterial, type StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import { hasGltfMorphTargetsInScene } from '../gltf/animation/gltf-morph-scene-selection.ts';
import { parseSkinnedSceneGLB, type GltfSkinnedPrimitive, type ImportedGltfSkinnedScene } from '../gltf/animation/gltf-skinned-scene.ts';
import { adaptSkinnedPrimitiveForViewerGeometry, staticMaterialFromSkinnedDescriptor } from '../gltf/animation/gltf-skinned-viewer-geometry.ts';
import { prepareViewerSkinnedPntNormalMapPrimitive } from './animation/viewer-skinning-pnt-normal-map-adapter.ts';
import { createViewerSkinningBudgetInput, estimateViewerSkinningSceneBudget } from './animation/viewer-skinning-budget.ts';
import { parseTexturedSceneGLB, parseAnimatedTexturedSceneGLB, type TexturedSceneGLB, type AnimatedTexturedSceneGLB } from '../gltf/gltf-textured-scene.ts';
import { resolveGltfMaterialDescriptors, type GltfMaterialDescriptor, type GltfMaterialDescriptors } from '../gltf/materials/gltf-materials.ts';
import type { GltfImageResolution } from '../gltf/gltf-images.ts';
import { gltfEmissiveStrengthToF32, resolveGltfEmissiveStrengthDescriptors } from '../gltf/materials/gltf-emissive-strength.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../gltf/materials/gltf-unlit-materials.ts';
import type { ViewerSceneData } from './viewer-scene-geometry.ts';

export interface ViewerGlbImportOptions {
  readonly gpuMorphEnabled: boolean;
  readonly gpuSkinningEnabled: boolean;
  readonly textureTransformEnabled: boolean;
  readonly pbrUv1Enabled: boolean;
  readonly normalOcclusionUvEnabled: boolean;
  readonly maxStorageBufferBindingSize: number;
}


export async function importViewerGlb(fileBytes: ArrayBuffer, options: ViewerGlbImportOptions) {
  let textureScene: TexturedSceneGLB | AnimatedTexturedSceneGLB | undefined;
  let skinnedTextureImages: GltfImageResolution | undefined;
  let skinnedScene: ImportedGltfSkinnedScene | undefined;
  let unlitDescriptors: ReturnType<typeof resolveGltfUnlitMaterialDescriptors> | undefined;
  const skinnedPrimitiveByStatic = new Map<StaticPrimitive, GltfSkinnedPrimitive>();
  const skinnedPntPreparedByStatic = new Map<StaticPrimitive, ReturnType<typeof prepareViewerSkinnedPntNormalMapPrimitive>>();
  try {
    const parsedContainer = parseGLB(fileBytes);
    const sourceDocument = parsedContainer.json;
    const quantized = Array.isArray(sourceDocument.extensionsRequired) &&
      sourceDocument.extensionsRequired.includes('KHR_mesh_quantization');
    // Validate and decode the supported subset before other independent resolvers
    // see a document with this already-handled extension removed.
    const quantizedScene = quantized ? parseStaticSceneGLB(fileBytes, undefined, {
      meshQuantizationHandling: 'decode', emissiveStrengthHandling: 'external',
      textureHandling: 'external', punctualLightsHandling: 'external',
      ...(options.textureTransformEnabled || options.pbrUv1Enabled || options.normalOcclusionUvEnabled
        ? { textureTransformHandling: 'external' as const } : {}),
    }) : undefined;
    const gltfDocument = quantizedScene ? (() => {
      const document = { ...sourceDocument };
      for (const key of ['extensionsUsed', 'extensionsRequired'] as const) {
        const value = document[key];
        if (!Array.isArray(value)) continue;
        const remaining = value.filter(name => name !== 'KHR_mesh_quantization');
        if (remaining.length) document[key] = remaining;
        else delete document[key];
      }
      return document;
    })() : sourceDocument;
    // The quantized scene parser already validated every required extension.
    // The narrow emissive resolver must only see the extension it owns.
    const emissiveDocument = quantizedScene ? (() => {
      const document = { ...gltfDocument };
      for (const key of ['extensionsUsed', 'extensionsRequired'] as const) {
        const names = document[key];
        if (!Array.isArray(names)) continue;
        const remaining = names.filter(name => name === 'KHR_materials_emissive_strength');
        if (remaining.length) document[key] = remaining;
        else delete document[key];
      }
      return document;
    })() : gltfDocument;
    const emissiveStrengthDescriptors = resolveGltfEmissiveStrengthDescriptors(emissiveDocument);
    const emissiveStrengthF32 = emissiveStrengthDescriptors.materials.map((descriptor) =>
      gltfEmissiveStrengthToF32(descriptor.emissiveStrength));
    const sourceMaterials = Array.isArray(gltfDocument.materials) ? gltfDocument.materials : [];
    const hasEmissiveStrength = sourceMaterials.some((value) => {
      if (!value || typeof value !== 'object') return false;
      const extensions = (value as Record<string, unknown>).extensions;
      return Boolean(extensions && typeof extensions === 'object' &&
        Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_emissive_strength'));
    });
    const hasTextureInfo = sourceMaterials.some((value) => {
      if (!value || typeof value !== 'object') return false;
      const material = value as Record<string, unknown>;
      const pbr = material.pbrMetallicRoughness && typeof material.pbrMetallicRoughness === 'object'
        ? material.pbrMetallicRoughness as Record<string, unknown>
        : {};
      return pbr.baseColorTexture !== undefined || pbr.metallicRoughnessTexture !== undefined ||
        material.normalTexture !== undefined || material.occlusionTexture !== undefined ||
        material.emissiveTexture !== undefined;
    });
    const hasUnlitMaterials = sourceMaterials.some((value) => {
      if (!value || typeof value !== 'object') return false;
      const extensions = (value as Record<string, unknown>).extensions;
      return Boolean(extensions && typeof extensions === 'object' &&
        Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_unlit'));
    });
    if (hasUnlitMaterials) unlitDescriptors = resolveGltfUnlitMaterialDescriptors(gltfDocument);
    const hasAnimations = Array.isArray(gltfDocument.animations) && gltfDocument.animations.length > 0;
    let textureDescriptors: readonly GltfMaterialDescriptor[] = [];
    let lodDescriptors: GltfMaterialDescriptors;
    const sceneHasSkins = Array.isArray(gltfDocument.skins) && gltfDocument.skins.length > 0;
    const punctualExternalExtensions = ['KHR_lights_punctual'] as const;
    const documentMeshes = Array.isArray(gltfDocument.meshes)
      ? gltfDocument.meshes as Array<{ primitives?: Array<{ targets?: unknown[] }> }>
      : [];
    const documentHasMorphTargets = documentMeshes.some((meshValue) =>
      Array.isArray(meshValue?.primitives) && meshValue.primitives.some((primitive) =>
        Array.isArray(primitive.targets) && primitive.targets.length > 0));
    // Skin metadata is omitted only while selecting nodes for morph detection.
    // parseSkinnedSceneGLB below remains responsible for validating the original skins.
    const morphSelectionDocument = sceneHasSkins ? (() => {
      const { skins: _skins, ...document } = gltfDocument;
      const nodes = Array.isArray(document.nodes) ? document.nodes.map((value) => {
        if (!value || typeof value !== 'object' || Array.isArray(value)) return value;
        const { skin: _skin, ...node } = value as Record<string, unknown>;
        return node;
      }) : document.nodes;
      return { ...document, nodes };
    })() : gltfDocument;
    const morphScene = documentHasMorphTargets
      ? importGltfScene(morphSelectionDocument, undefined, {
        morphHandling: 'external',
        externalExtensions: punctualExternalExtensions,
      })
      : undefined;
    const sceneHasMorphTargets = morphScene !== undefined &&
      hasGltfMorphTargetsInScene(gltfDocument, morphScene.meshInstances);
    if (hasEmissiveStrength && (sceneHasSkins || sceneHasMorphTargets)) {
      throw new Error('KHR_materials_emissive_strength is currently supported only for non-skinned, non-morph static materials.');
    }
    let parsed: ViewerSceneData;
    let skinBudget: ReturnType<typeof estimateViewerSkinningSceneBudget> | undefined;
    if (hasUnlitMaterials && (sceneHasSkins || sceneHasMorphTargets)) {
      throw new Error('KHR_materials_unlit is supported only for non-skinned, non-morph geometry in this viewer subset.');
    }
    const sceneHasMorphSkin = sceneHasMorphTargets && sceneHasSkins;
    if (sceneHasMorphSkin && (!options.gpuMorphEnabled || !options.gpuSkinningEnabled)) {
      throw new Error('This GLB combines morph targets and skins. Enable both experimental GPU morphing and GPU skinning; rigid or bind-pose fallback is disabled.');
    }
    if (sceneHasMorphTargets && !options.gpuMorphEnabled) {
      throw new Error('This GLB contains morph targets. Enable experimental GPU morphing before loading; rigid base-geometry fallback is disabled.');
    }
    if (sceneHasMorphTargets && !sceneHasMorphSkin && hasTextureInfo) {
      throw new Error('Experimental GPU morphing rejects material textures; only untextured OPAQUE materials are supported.');
    }
    if (quantizedScene && !hasTextureInfo) {
      parsed = { ...quantizedScene, animations: [] };
      lodDescriptors = resolveGltfMaterialDescriptors(gltfDocument, 0, { emissiveStrengthHandling: 'external' });
    } else if (sceneHasSkins) {
      if (!options.gpuSkinningEnabled) {
        throw new Error('This GLB contains skins. Enable experimental GPU skinning before loading; rigid bind-pose fallback is disabled.');
      }
      skinnedScene = parseSkinnedSceneGLB(fileBytes, {
        maxDecodedBytes: 64 * 1024 * 1024,
        maxOutputBytes: 32 * 1024 * 1024,
        ...(sceneHasMorphSkin ? { morphHandling: 'external' as const } : {}),
      });
      const budgetInput = createViewerSkinningBudgetInput(skinnedScene);
      skinBudget = estimateViewerSkinningSceneBudget(budgetInput.primitives, budgetInput.skins, budgetInput.instances);
      const maxSkinBytes = Math.max(...skinnedScene.skins.skins.map((skin) => skin.joints.length * 64));
      if (maxSkinBytes > options.maxStorageBufferBindingSize) {
        throw new Error(`Skin matrix palette (${maxSkinBytes} B) exceeds maxStorageBufferBindingSize (${options.maxStorageBufferBindingSize} B).`);
      }
      textureDescriptors = skinnedScene.materials;
      if (hasTextureInfo) skinnedTextureImages = await skinnedScene.resolveTextureImages();
      lodDescriptors = { materials: skinnedScene.materials, defaultMaterial: skinnedScene.defaultMaterial };
      const primitives = skinnedScene.primitives.map((primitive) => {
        const firstMeshInstance = skinnedScene!.meshInstances.find((instance) => instance.meshIndex === primitive.meshIndex);
        const pntPrepared = primitive.material.textures.normal
          ? prepareViewerSkinnedPntNormalMapPrimitive(primitive, firstMeshInstance?.skin.joints.length ?? 1)
          : undefined;
        const converted = pntPrepared?.geometry ?? adaptSkinnedPrimitiveForViewerGeometry(
          primitive.tangents === null ? primitive : { ...primitive, tangents: null },
        );
        if (pntPrepared) skinnedPntPreparedByStatic.set(converted, pntPrepared);
        skinnedPrimitiveByStatic.set(converted, primitive);
        return converted;
      });
      parsed = {
        scene: skinnedScene.scene,
        primitives,
        materials: [...skinnedScene.materials.map(material => staticMaterialFromSkinnedDescriptor(material)), staticMaterialFromSkinnedDescriptor(skinnedScene.defaultMaterial)],
        animations: [...skinnedScene.animations],
      };
      const nonOpaque = [...parsed.materials].find((material) => material.alphaMode !== 'OPAQUE');
      if (nonOpaque) throw new Error('Experimental GPU skinning supports OPAQUE materials only; MASK and BLEND are rejected.');
    } else if (hasTextureInfo || hasUnlitMaterials) {
      const texturedSceneOptions = {
        ...(quantized ? { meshQuantizationHandling: 'decode' as const } : {}),
        emissiveStrengthHandling: 'external' as const,
        punctualLightsHandling: 'external' as const,
        ...(hasUnlitMaterials ? { unlitHandling: 'external' as const } : {}),
        ...(options.textureTransformEnabled || options.pbrUv1Enabled || options.normalOcclusionUvEnabled ? { textureTransformHandling: 'external' as const } : {}),
      };
      textureScene = hasAnimations
        ? await parseAnimatedTexturedSceneGLB(fileBytes, texturedSceneOptions)
        : await parseTexturedSceneGLB(fileBytes, texturedSceneOptions);
      textureDescriptors = textureScene.materialDescriptors.materials;
      lodDescriptors = textureScene.materialDescriptors;
      parsed = {
        scene: textureScene.scene,
        primitives: [...textureScene.primitives],
        materials: textureDescriptors.map(material => staticMaterialFromSkinnedDescriptor(material)),
        animations: hasAnimations
          ? [...(textureScene as AnimatedTexturedSceneGLB).animations]
          : [],
      };
    } else if (sceneHasMorphTargets && !sceneHasSkins) {
      const meshData = parseStaticGLB(fileBytes, {
        sceneHandling: 'external',
        animationHandling: 'external',
        morphHandling: 'external',
        emissiveStrengthHandling: 'external',
        punctualLightsHandling: 'external',
      });
      parsed = {
        scene: morphScene!,
        primitives: meshData.primitives,
        materials: meshData.materials,
        // Morph weights are sampled through the narrow dedicated channel below.
        animations: [],
      };
      lodDescriptors = resolveGltfMaterialDescriptors(gltfDocument, 0, { emissiveStrengthHandling: 'external' });
    } else if (documentHasMorphTargets) {
      const meshData = parseStaticGLB(fileBytes, {
        sceneHandling: 'external',
        animationHandling: 'external',
        morphHandling: 'external',
        emissiveStrengthHandling: 'external',
        punctualLightsHandling: 'external',
      });
      const buffers = parsedContainer.bin === undefined ? [] : [parsedContainer.bin];
      parsed = {
        scene: morphScene!,
        primitives: meshData.primitives,
        materials: meshData.materials,
        animations: prepareSceneAnimations(gltfDocument, buffers, morphScene!, {
          externalExtensions: punctualExternalExtensions,
        }),
      };
      lodDescriptors = resolveGltfMaterialDescriptors(gltfDocument, 0, { emissiveStrengthHandling: 'external' });
    } else {
      parsed = parseAnimatedSceneGLB(fileBytes, undefined, {
        emissiveStrengthHandling: 'external',
        punctualLightsHandling: 'external',
      });
      lodDescriptors = resolveGltfMaterialDescriptors(gltfDocument, 0, { emissiveStrengthHandling: 'external' });
    }
    return { parsedContainer, gltfDocument, documentMeshes, emissiveStrengthDescriptors, emissiveStrengthF32, hasAnimations, hasUnlitMaterials,
      textureDescriptors, lodDescriptors, sceneHasSkins, sceneHasMorphTargets, sceneHasMorphSkin,
      parsed, skinBudget, textureScene, skinnedScene, skinnedTextureImages, unlitDescriptors,
      skinnedPrimitiveByStatic, skinnedPntPreparedByStatic };
  } catch (error) {
    textureScene?.dispose();
    skinnedTextureImages?.dispose();
    throw error;
  }
}
