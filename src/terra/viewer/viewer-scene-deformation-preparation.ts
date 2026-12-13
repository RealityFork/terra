import type { importViewerGlb } from './viewer-glb-import.ts';
import type { prepareViewerSceneLoad } from './viewer-scene-load-preparation.ts';
import { materialFor } from './materials/viewer-scene-material-stage.ts';
import { validateGltfColor0 } from './materials/viewer-vertex-color.ts';
import { prepareGltfGpuMorphPrimitive, type PreparedGltfGpuMorphPrimitive } from '../gltf/animation/gltf-morph-gltf-adapter.ts';
import { prepareGltfMorphWeightsChannel, type PreparedGltfMorphWeightsChannel } from '../gltf/animation/gltf-morph-weights-animation.ts';
import { planGltfMorphViewerInstances } from '../gltf/animation/gltf-morph-viewer-plan.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { planGltfMorphSkinPntViewerScene, type GltfMorphSkinPntViewerPlanEntry } from '../gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import { planGltfMorphSkinDirectionalShadow } from '../gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import { prepareGltfMaterialCsmPlan } from '../gltf/lighting/gltf-material-csm-plan.ts';
import type { GltfMaterialDrawPlan } from '../gltf/materials/gltf-material-pipeline.ts';

export interface ViewerSceneDeformationInput {
  readonly fileBytes: ArrayBuffer;
  readonly imported: Awaited<ReturnType<typeof importViewerGlb>>;
  readonly sceneLoad: ReturnType<typeof prepareViewerSceneLoad>;
  readonly pntPipelinesReady: boolean;
}

/** Validate and prepare supported scene deformation plans before GPU allocation. */
export function prepareViewerSceneDeformation(input: ViewerSceneDeformationInput) {
  const { fileBytes, imported, sceneLoad, pntPipelinesReady } = input;
  const { parsedContainer, gltfDocument, documentMeshes, sceneHasSkins, sceneHasMorphTargets,
    sceneHasMorphSkin, parsed, skinnedScene, skinnedPntPreparedByStatic } = imported;
  const { prepared, primitivesByMesh, usedPrimitives } = sceneLoad;
  let { skinBudget } = imported;
  const morphPlanEntries = new Map<string, PreparedGltfGpuMorphPrimitive>();
  const morphWeightChannels = new Map<number, PreparedGltfMorphWeightsChannel>();
  let morphSkinPlanEntry: GltfMorphSkinPntViewerPlanEntry | undefined;
  let morphAnimationDuration: number | undefined;
  let morphSkinCsmScenePlan: ReturnType<typeof planGltfMorphSkinPntViewerScene> | undefined;
  let morphSkinCsmDirectionalPlan: ReturnType<typeof planGltfMorphSkinDirectionalShadow> | undefined;
  let morphSkinCsmMaterialPlan: ReturnType<typeof prepareGltfMaterialCsmPlan> | undefined;
    if (sceneHasSkins && skinBudget && skinnedScene) {
      let cpuDelta = 0;
      let gpuDelta = 0;
      for (const transform of prepared.transforms) {
        const skinInstance = skinnedScene.meshInstances.find((instance) => instance.nodeIndex === transform.nodeIndex);
        if (!skinInstance) throw new Error(`Skinned node ${transform.nodeIndex} has no imported skin instance.`);
        for (const primitive of primitivesByMesh.get(transform.meshIndex) ?? []) {
          const pnt = skinnedPntPreparedByStatic.get(primitive);
          if (!pnt) continue;
          if (!pntPipelinesReady) {
            throw new Error('GPU PNT normal-map pipelines are unavailable; the normal-mapped skinned scene was not drawn.');
          }
          const vertices = pnt.plan.vertexCount;
          const indices = pnt.plan.indexCount;
          const joints = skinInstance.skin.joints.length;
          const pntCpuBytes = 128 * vertices;
          const pntGpuBytes = 160 * vertices + 128 * joints + 84;
          if (pntCpuBytes > 16 * 1024 * 1024 || pntGpuBytes > 64 * 1024 * 1024) {
            throw new Error('A PNT primitive exceeds the 16 MiB CPU snapshot / 64 MiB GPU buffer instance cap.');
          }
          cpuDelta += pntCpuBytes - (60 * vertices + 4 * indices);
          gpuDelta += pntGpuBytes - (96 * vertices + 64 * joints + 4 * indices + 60);
        }
      }
      const cpuBytes = skinBudget.cpuBytes + cpuDelta;
      const deformerSnapshotCpuBytes = skinBudget.deformerSnapshotCpuBytes + cpuDelta;
      const deformerGpuBytes = skinBudget.deformerGpuBytes + gpuDelta;
      const gpuBytes = skinBudget.sourceGeometryGpuBytes + deformerGpuBytes;
      if (![cpuBytes, deformerSnapshotCpuBytes, deformerGpuBytes, gpuBytes].every(Number.isSafeInteger) ||
          cpuBytes < 0 || gpuBytes < 0 || cpuBytes > 64 * 1024 * 1024 || gpuBytes > 128 * 1024 * 1024) {
        throw new Error('Skinned PNT scene buffers exceed the 64 MiB CPU / 128 MiB GPU scene budget.');
      }
      skinBudget = { ...skinBudget, cpuBytes, deformerSnapshotCpuBytes, deformerGpuBytes, gpuBytes };
    }
    if (sceneHasMorphTargets && !sceneHasMorphSkin) {
      if (prepared.transforms.length !== 1 || usedPrimitives.size !== 1) {
        throw new Error('Experimental GPU morphing currently requires exactly one selected mesh instance and one used primitive.');
      }
      const transform = prepared.transforms[0]!;
      const primitive = [...usedPrimitives][0]!;
      if (materialFor(primitive, parsed.materials).alphaMode !== 'OPAQUE') {
        throw new Error('Experimental GPU morphing supports OPAQUE materials only; MASK and BLEND are rejected.');
      }
      const unsupportedAttributes = Object.keys(primitive.attributes)
        .filter((semantic) => semantic !== 'POSITION' && semantic !== 'NORMAL' && semantic !== 'COLOR_0');
      if (unsupportedAttributes.length > 0) {
        throw new Error(`Experimental GPU morphing rejects unsupported base attributes: ${unsupportedAttributes.join(', ')}.`);
      }
      validateGltfColor0(primitive.attributes.COLOR_0, primitive.positions.length / 3,
        `mesh ${primitive.meshIndex} / primitive ${primitive.primitiveIndex}`);
      const targetCount = documentMeshes[primitive.meshIndex]?.primitives?.[primitive.primitiveIndex]?.targets?.length ?? 0;
      if (!Number.isSafeInteger(targetCount) || targetCount < 1) {
        throw new Error('Selected morph primitive has no valid target list.');
      }
      const buffers = parsedContainer.bin === undefined ? [] : [parsedContainer.bin];
      const preparedMorph = prepareGltfGpuMorphPrimitive(gltfDocument, buffers, {
        meshIndex: primitive.meshIndex, primitiveIndex: primitive.primitiveIndex, nodeIndex: transform.nodeIndex,
      }, { maxDecodedBytes: 16 * 1024 * 1024, maxPreparedBytes: 16 * 1024 * 1024 });
      const plan = planGltfMorphViewerInstances([{
        meshIndex: primitive.meshIndex, primitiveIndex: primitive.primitiveIndex,
        nodeIndex: transform.nodeIndex, vertexCount: primitive.positions.length / 3, targetCount,
        skinned: false,
      }], [preparedMorph]);
      if (plan.totalGpuBufferBytes + plan.entries.length * 40 > 128 * 1024 * 1024) {
        throw new Error('Morph scene buffers exceed the 128 MiB aggregate viewer cap.');
      }
      const key = `${primitive.meshIndex}/${primitive.primitiveIndex}/${transform.nodeIndex}`;
      morphPlanEntries.set(key, preparedMorph);
      const animations = Array.isArray(gltfDocument.animations) ? gltfDocument.animations as Array<{ channels?: Array<{ target?: { node?: number; path?: string } }> }> : [];
      if (animations.length > 0) {
        const channels = animations[0]?.channels ?? [];
        if (channels.length !== 1 || channels[0]?.target?.path !== 'weights' || channels[0]?.target?.node !== transform.nodeIndex) {
          throw new Error('Experimental GPU morphing supports one weights-only channel targeting the selected mesh node.');
        }
        const channel = prepareGltfMorphWeightsChannel(gltfDocument, buffers, {
          animationIndex: 0, nodeIndex: transform.nodeIndex, meshIndex: transform.meshIndex,
        });
        if (channel.targetCount !== targetCount) throw new Error('Morph weights animation target count does not match the primitive.');
        morphWeightChannels.set(transform.nodeIndex, channel);
        morphAnimationDuration = channel.duration - channel.startTime;
      }
    }
    if (sceneHasMorphSkin) {
      if (!skinnedScene || !skinBudget || prepared.transforms.length !== 1 || usedPrimitives.size !== 1) {
        throw new Error('Morph+skin viewer support currently requires one selected skinned mesh instance and one used primitive.');
      }
      if (parsed.animations.length < 1) {
        throw new Error('Morph+skin viewer support requires an animated core GLB clip with TRS and weights channels.');
      }
      if (!pntPipelinesReady) {
        throw new Error('GPU PNT normal-map pipelines are unavailable; morph+skin geometry was not drawn.');
      }
      const transform = prepared.transforms[0]!;
      const primitive = [...usedPrimitives][0]!;
      const pntPrepared = skinnedPntPreparedByStatic.get(primitive);
      if (!pntPrepared) {
        throw new Error('Morph+skin viewer path requires an OPAQUE P/N/T primitive with a supported normal texture.');
      }
      const adapter = prepareGltfGpuMorphSkinPntGlb(fileBytes, {
        meshIndex: primitive.meshIndex,
        primitiveIndex: primitive.primitiveIndex,
        nodeIndex: transform.nodeIndex,
      }, { maxDecodedBytes: 16 * 1024 * 1024, maxPreparedBytes: 16 * 1024 * 1024 });
      const plan = planGltfMorphSkinPntViewerScene(
        skinnedScene,
        [adapter],
        [{ meshIndex: primitive.meshIndex, primitiveIndex: primitive.primitiveIndex, nodeIndex: transform.nodeIndex, renderPath: 'direct-pnt-normal-map' }],
        { maxPrimitiveGpuBufferBytes: 64 * 1024 * 1024, maxSceneGpuBufferBytes: 64 * 1024 * 1024, maxDraws: 1 },
      );
      morphSkinPlanEntry = plan.entries[0]!;
      morphSkinCsmScenePlan = plan;
      const morphSkinCsmMaterialDraws: GltfMaterialDrawPlan[] = plan.entries.map((entry) => {
        const alphaMode = entry.primitive.material.parameters.alphaMode;
        const doubleSided = entry.primitive.material.parameters.doubleSided;
        return {
          meshIndex: entry.key.meshIndex,
          primitiveIndex: entry.key.primitiveIndex,
          materialIndex: entry.primitive.materialIndex,
          pipeline: 'pbr',
          alphaMode,
          doubleSided,
          pipelineKey: 'pbr:' + alphaMode + ':' + (doubleSided ? 'double' : 'single'),
        };
      });
      morphSkinCsmDirectionalPlan = planGltfMorphSkinDirectionalShadow(true, plan.entries.map((entry) => ({
        key: entry.key.meshIndex + '/' + entry.key.primitiveIndex + '/' + entry.key.nodeIndex,
        kind: 'morph-skin-pnt-opaque',
        alphaMode: entry.primitive.material.parameters.alphaMode,
      })));
      morphSkinCsmMaterialPlan = prepareGltfMaterialCsmPlan(morphSkinCsmMaterialDraws, { maskCasterReady: false });
      const combinedGpuBytes = plan.fixedGpuBufferBytes;
      const combinedCpuBytes = adapter.preparedBytes * 2 + 16 * 1024 * 1024;
      if (skinBudget.gpuBytes + combinedGpuBytes > 128 * 1024 * 1024 ||
          skinBudget.cpuBytes + combinedCpuBytes > 64 * 1024 * 1024) {
        throw new Error('Combined morph+skin buffers exceed the viewer 64 MiB CPU / 128 MiB GPU scene caps.');
      }
      skinBudget = {
        ...skinBudget,
        cpuBytes: skinBudget.cpuBytes + combinedCpuBytes,
        gpuBytes: skinBudget.gpuBytes + combinedGpuBytes,
        deformerGpuBytes: skinBudget.deformerGpuBytes + combinedGpuBytes,
      };
    }
  return { skinBudget, morphPlanEntries, morphWeightChannels, morphAnimationDuration,
    morphSkinPlanEntry, morphSkinCsmScenePlan, morphSkinCsmDirectionalPlan, morphSkinCsmMaterialPlan };
}
