import { createViewerMorphAutoFitSceneAdapter } from './animation/viewer-deformation-auto-fit-adapter.ts';
import { findGltfMorphSkinPntCrossfadeCompatibleClips } from '../gltf/animation/gltf-morph-skin-pnt-crossfade-eligibility.ts';
import { ViewerAlphaAwareScenePicker } from './picking/viewer-alpha-aware-scene-picker.ts';
import { viewerPickObjectId } from './picking/viewer-picking-controller.ts';
import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { Bounds } from './viewer-scene-geometry.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../gltf/animation/gltf-morph-gltf-adapter.ts';
import type { GltfMorphSkinPntCrossfadeController } from '../gltf/animation/gltf-morph-skin-pnt-crossfade.ts';
import type { GltfMaterialDescriptors, GltfMaterialDocument } from '../gltf/materials/gltf-materials.ts';
import type { GltfImageDocument } from '../gltf/gltf-images.ts';

export function prepareViewerSceneMorphAutoFit(input: {
  readonly drawItems: readonly ViewerPreparedDrawItem[];
  readonly morphPlanEntries: ReadonlyMap<string, PreparedGltfGpuMorphPrimitive>;
  readonly bounds: Bounds;
  readonly sceneHasMorphTargets: boolean;
  readonly sceneHasSkins: boolean;
}): { readonly adapter?: ReturnType<typeof createViewerMorphAutoFitSceneAdapter>; readonly warning?: string } {
  if (!input.sceneHasMorphTargets || input.sceneHasSkins) return {};
  try {
    const entries = input.drawItems.flatMap(item => {
      if (!item.morphDeformer || !item.morphInitialWeights) return [];
      const key = `${item.primitive.meshIndex}/${item.primitive.primitiveIndex}/${item.instance.nodeIndex}`;
      const prepared = input.morphPlanEntries.get(key);
      if (!prepared) return [];
      return [{ id: key, node: item.instance.node, prepared, initialWeights: item.morphInitialWeights,
        ...(item.morphWeightChannel ? { weightsChannel: item.morphWeightChannel } : {}) }];
    });
    if (!entries.length) throw new Error('No prepared morph draw items are available for camera fitting.');
    return { adapter: createViewerMorphAutoFitSceneAdapter(entries, {
      min: new Float64Array(input.bounds.min), max: new Float64Array(input.bounds.max),
    }) };
  } catch (error) { return { warning: error instanceof Error ? error.message : String(error) }; }
}

export function prepareViewerSceneMorphCrossfade(input: {
  readonly fileBytes: ArrayBuffer;
  readonly drawItems: readonly ViewerPreparedDrawItem[];
  readonly controllers: readonly GltfMorphSkinPntCrossfadeController[];
}): { readonly clipIndices: readonly number[]; readonly disabled: boolean; readonly status: string } {
  try {
    const prepared = input.drawItems.filter(item => item.morphSkinPntPlan).map(item => item.morphSkinPntPlan!.prepared);
    const result = findGltfMorphSkinPntCrossfadeCompatibleClips(new Uint8Array(input.fileBytes), prepared, input.controllers);
    const indices = result.compatibleClipIndices;
    return { clipIndices: indices, disabled: indices.length < 2 || !indices.includes(0),
      status: indices.length >= 2
        ? `Available for clips ${indices.map(index => index + 1).join(', ')} · 0.5 s fade · joints and weights only.` +
          (result.rejected.length ? ` Excluded clips: ${result.rejected.map(item => item.animationIndex + 1).join(', ')}.` : '')
        : 'Unavailable · fewer than two clips pass the morph+skin compatibility and pose checks.' };
  } catch (error) {
    return { clipIndices: [], disabled: true, status: 'Unavailable · ' + (error instanceof Error ? error.message : String(error)) };
  }
}

export type ViewerSceneAlphaPickerResult =
  | Readonly<{ state: 'ready'; picker: ViewerAlphaAwareScenePicker }>
  | Readonly<{ state: 'unsupported'; reason: string }>
  | Readonly<{ state: 'disabled' }>;

/** Snapshot only static, undeformed scenes. On failure no geometric fallback is installed. */
export function prepareViewerSceneAlphaPicker(input: {
  readonly drawItems: readonly ViewerPreparedDrawItem[];
  readonly materials: GltfMaterialDescriptors;
  readonly document: GltfImageDocument & GltfMaterialDocument;
  readonly binary?: Uint8Array;
  readonly sceneHasSkins: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly sceneHasAnimation: boolean;
}): ViewerSceneAlphaPickerResult {
  if (input.sceneHasSkins || input.sceneHasMorphTargets || input.sceneHasAnimation) return { state: 'disabled' };
  let picker: ViewerAlphaAwareScenePicker | undefined;
  try {
    const objects = input.drawItems.map(item => {
      const material = item.primitive.materialIndex === undefined ? input.materials.defaultMaterial :
        input.materials.materials[item.primitive.materialIndex];
      if (!material) throw new Error('No glTF material descriptor exists for a picked primitive.');
      return { id: viewerPickObjectId(item), geometryKey: item.primitive, primitive: item.primitive, material,
        positions: item.primitive.positions, indices: item.primitive.indices, worldMatrix: item.instance.node.worldMatrix,
        doubleSided: item.material.doubleSided, frontFace: item.instance.mirrored ? 'cw' as const : 'ccw' as const };
    });
    picker = new ViewerAlphaAwareScenePicker();
    picker.replaceScene({ document: input.document, buffers: input.binary ? [input.binary] : [], objects });
    return { state: 'ready', picker };
  } catch (error) {
    picker?.dispose();
    return { state: 'unsupported', reason: error instanceof Error ? error.message : String(error) };
  }
}
