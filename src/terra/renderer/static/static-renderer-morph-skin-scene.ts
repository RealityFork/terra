import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { completeSkinnedGlbTangents } from '../../gltf/animation/gltf-skinned-tangent-import.ts';
import { parseSkinnedSceneGLB } from '../../gltf/animation/gltf-skinned-scene.ts';
import { prepareViewerSkinnedPntNormalMapPrimitive } from '../../viewer/animation/viewer-skinning-pnt-normal-map-adapter.ts';
import { staticMaterialFromSkinnedDescriptor } from '../../gltf/animation/gltf-skinned-viewer-geometry.ts';
import { createViewerSkinningBudgetInput, estimateViewerSkinningSceneBudget } from '../../viewer/animation/viewer-skinning-budget.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../../gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { planGltfMorphSkinPntViewerScene, beginGltfMorphSkinPntViewerSceneFrame } from '../../gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import type { AnimationMixerLayer } from '../../animation/animation-mixer.ts';
import { createGltfMorphSkinPntSceneController } from '../../gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { createGltfGpuMorphSkinPntInstance, estimateGltfGpuMorphSkinPntPoseValidatorWorkingBytes,
  type GltfGpuMorphSkinPntDrawBuffers } from '../../gltf/animation/gltf-morph-skin-pnt.ts';
import type { GltfGpuMorphPntPassSetup } from '../../gltf/animation/gltf-morph-pnt-fail-closed.ts';

type SetSkinDrawState = (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers, modelMatrix: Float32Array,
  drawKey: { meshIndex: number; primitiveIndex: number; nodeIndex: number }) => void;
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { parseGLB } from '../../gltf/glb.ts';
import { estimateTerraTrsAnimationBytes } from './static-renderer-animation-budget.ts';
import { mapLoopedGltfAnimationTime } from '../../gltf/animation/gltf-animation.ts';

export interface TerraStaticMorphSkinPreparationOptions {
  readonly sceneIndex?: number;
  /** Conservative logical CPU payload cap, excluding JS object and driver overhead. */
  readonly maxCpuBytes: number;
  /** Hard-bounded selected draw count; omitted means the original single-draw subset. */
  readonly maxDraws?: number;
}

function limit(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) throw new RangeError(label + ' must be a positive safe integer');
  return value;
}
function modelSnapshot(values: ArrayLike<number>): Float32Array {
  if (!values || values.length !== 16) throw new Error('morph+skin model matrix must contain 16 values');
  const copy = new Float32Array(16);
  for (let i = 0; i < 16; i++) {
    copy[i] = values[i]!;
    if (!Number.isFinite(copy[i])) throw new Error('morph+skin model matrix must be finite');
  }
  if (copy[3] !== 0 || copy[7] !== 0 || copy[11] !== 0 || copy[15] !== 1 ||
      !(determinant3x3(copy) > 1e-12)) {
    throw new Error('morph+skin model transform must be affine and positive nonsingular');
  }
  return copy;
}

/** Bound inverse-bind and per-channel decoding before the skinned importer allocates. */
function preflightPoseBytes(json: Record<string, unknown>, cap: number): number {
  const animationBytes = estimateTerraTrsAnimationBytes(json);
  const skins = Array.isArray(json.skins) ? json.skins : [];
  const accessors = Array.isArray(json.accessors) ? json.accessors : [];
  if (skins.length < 1 || skins.length > 256) throw new Error('morph+skin skin count exceeds CPU budget');
  let skinBytes = 0;
  for (const value of skins) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('invalid morph+skin skin');
    const skin = value as Record<string, unknown>;
    if (!Array.isArray(skin.joints) || skin.joints.length < 1 || skin.joints.length > 256) {
      throw new Error('morph+skin joint count exceeds supported limit');
    }
    skinBytes += skin.joints.length * 256;
    if (skin.inverseBindMatrices !== undefined) {
      const index = skin.inverseBindMatrices;
      if (!Number.isSafeInteger(index) || (index as number) < 0) throw new Error('invalid inverse bind accessor');
      const accessor = accessors[index as number] as Record<string, unknown> | undefined;
      if (!accessor || accessor.type !== 'MAT4' || !Number.isSafeInteger(accessor.count) || (accessor.count as number) < skin.joints.length) {
        throw new Error('invalid inverse bind accessor count');
      }
      skinBytes += (accessor.count as number) * 16 * 32;
    }
    if (!Number.isSafeInteger(skinBytes) || skinBytes > cap) throw new Error('morph+skin inverse bind estimate exceeds CPU budget');
  }
  // Both the skinned importer and the pose controller decode these records.
  const total = (animationBytes + skinBytes) * 2;
  if (!Number.isSafeInteger(total) || total > cap) throw new Error('morph+skin animation/skin estimate exceeds CPU budget');
  return total;
}

/** CPU-only admission; no GPU allocation, no borrowed renderer resources. */
export function prepareTerraStaticMorphSkinScene(bytes: Uint8Array | ArrayBuffer, options: TerraStaticMorphSkinPreparationOptions) {
  const maxCpuBytes = limit(options.maxCpuBytes, 'maxCpuBytes');
  const maxDraws = options.maxDraws ?? 1;
  if (!Number.isSafeInteger(maxDraws) || maxDraws < 1 || maxDraws > 16) throw new RangeError('maxDraws must be in [1, 16]');
  if (!bytes || bytes.byteLength < 1 || bytes.byteLength > Math.floor(maxCpuBytes / 4)) {
    throw new Error('morph+skin input exceeds CPU budget');
  }
  const source = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (typeof SharedArrayBuffer !== 'undefined' && source.buffer instanceof SharedArrayBuffer) {
    throw new Error('morph+skin input cannot use shared memory');
  }
  let ownedBytes = new Uint8Array(source);
  const part = Math.max(1, Math.floor(maxCpuBytes / (8 + 4 * (maxDraws - 1))));
  const { json } = parseGLB(ownedBytes);
  const poseBytes = preflightPoseBytes(json, part);
  const animationNames = (Array.isArray(json.animations) ? json.animations : []).map(animation =>
    typeof animation?.name === 'string' ? animation.name as string : undefined);
  const parse = () => parseSkinnedSceneGLB(ownedBytes, {
    ...(options.sceneIndex === undefined ? {} : { sceneIndex: options.sceneIndex }),
    morphHandling: 'external', maxDecodedBytes: part, maxOutputBytes: part,
  });
  let scene = parse();
  const completed = completeSkinnedGlbTangents(ownedBytes, scene.meshInstances.flatMap(item => item.primitives),
    Math.floor(maxCpuBytes / 4));
  if (completed !== ownedBytes) {
    ownedBytes = completed;
    scene = parse();
  }
  const selected = scene.scene.meshInstances;
  if (!selected.length || scene.meshInstances.length !== selected.length) {
    throw new Error('morph+skin requires every selected instance to be skinned');
  }
  // Each selected instance needs at least one draw. Reject large scenes before
  // constructing per-instance maps or expanding their primitives.
  if (selected.length > maxDraws) throw new Error('morph+skin selected draw count exceeds configured limit');
  const skinnedMeshes = new Map<(typeof selected)[number]['node'], Set<number>>();
  for (const skinned of scene.meshInstances) {
    let meshes = skinnedMeshes.get(skinned.node);
    if (!meshes) { meshes = new Set<number>(); skinnedMeshes.set(skinned.node, meshes); }
    meshes.add(skinned.meshIndex);
  }
  if (selected.some(item => !skinnedMeshes.get(item.node)?.has(item.meshIndex))) {
    throw new Error('morph+skin requires every selected instance to be skinned');
  }
  let drawCount = 0;
  for (const item of scene.meshInstances) {
    drawCount += item.primitives.length;
    if (drawCount > maxDraws) throw new Error('morph+skin selected draw count exceeds configured limit');
  }
  if (!drawCount) throw new Error('morph+skin selected draw count exceeds configured limit');
  const draws = scene.meshInstances.flatMap(instance => instance.primitives.map(primitive => ({ instance, primitive })));
  const { instance, primitive } = draws[0]!;
  const budget = createViewerSkinningBudgetInput(scene);
  const skin = estimateViewerSkinningSceneBudget(budget.primitives, budget.skins, budget.instances,
    { maxCpuBytes, maxGpuBytes: Number.MAX_SAFE_INTEGER, maxDeformerSnapshotBytes: maxCpuBytes });
  const validatorBytes = draws.reduce((sum, draw) => sum + estimateGltfGpuMorphSkinPntPoseValidatorWorkingBytes(draw.primitive.vertexCount), 0);
  const preflightCpu = ownedBytes.byteLength * (1 + draws.length) + part * (2 + 2 * draws.length) + poseBytes * draws.length + skin.cpuBytes + validatorBytes;
  if (!Number.isSafeInteger(preflightCpu) || preflightCpu > maxCpuBytes) throw new Error('morph+skin CPU preflight exceeds budget');
  const geometries = new Map<string, ReturnType<typeof prepareViewerSkinnedPntNormalMapPrimitive>['geometry']>();
  const keys = draws.map(({ instance: drawInstance, primitive: drawPrimitive }) => ({
    meshIndex: drawPrimitive.meshIndex, primitiveIndex: drawPrimitive.primitiveIndex, nodeIndex: drawInstance.nodeIndex,
  }));
  const prepared = draws.map(({ instance: drawInstance, primitive: drawPrimitive }) => {
    const geometryKey = drawPrimitive.meshIndex + '/' + drawPrimitive.primitiveIndex;
    if (!geometries.has(geometryKey)) geometries.set(geometryKey, prepareViewerSkinnedPntNormalMapPrimitive(drawPrimitive, drawInstance.skin.joints.length, true).geometry);
    return prepareGltfGpuMorphSkinPntGlb(ownedBytes, {
      meshIndex: drawPrimitive.meshIndex, primitiveIndex: drawPrimitive.primitiveIndex, nodeIndex: drawInstance.nodeIndex,
    }, { maxGlbBytes: maxCpuBytes, maxDecodedBytes: part, maxPreparedBytes: part });
  });
  const key = keys[0]!;
  const plan = planGltfMorphSkinPntViewerScene(scene, prepared,
    keys.map(item => ({ ...item, renderPath: 'direct-pnt-normal-map' as const })),
    { maxDraws, maxSceneGpuBufferBytes: Number.MAX_SAFE_INTEGER, maxPrimitiveGpuBufferBytes: Number.MAX_SAFE_INTEGER }, true);
  const actualCpu = ownedBytes.byteLength * (1 + draws.length) + part * 2 + poseBytes * draws.length + skin.cpuBytes +
    prepared.reduce((sum, item) => sum + item.preparedBytes * 2, 0) + validatorBytes;
  const cpuBytes = Math.max(preflightCpu, actualCpu);
  if (!Number.isSafeInteger(cpuBytes) || cpuBytes > maxCpuBytes) throw new Error('morph+skin CPU estimate exceeds budget');
  const materials = [...scene.materials.map(material => staticMaterialFromSkinnedDescriptor(material, true)),
    staticMaterialFromSkinnedDescriptor(scene.defaultMaterial, true)];
  const staticScene = { scene: scene.scene, primitives: [...geometries.values()], materials };
  const materialDescriptors = { materials: scene.materials, defaultMaterial: scene.defaultMaterial };
  let consumed = false;
  return {
    staticScene, materialDescriptors, importedScene: scene, instance, primitive, key, keys: Object.freeze(keys.map(item => Object.freeze(item))),
    cpuBytes, gpuBytes: plan.fixedGpuBufferBytes,
    async createGpu(device: GPUDevice, options: { maxGpuBytes: number; isCurrent(): boolean; gpuLifetime?: StaticRendererGpuLifetime },
      factory: typeof createGltfGpuMorphSkinPntInstance = createGltfGpuMorphSkinPntInstance) {
      if (consumed) throw new Error('morph+skin candidate has already been consumed');
      const gpuLifetime = options.gpuLifetime ?? createStaticRendererGpuLifetime(device);
      consumed = true;
      const gpuCap = limit(options.maxGpuBytes, 'maxGpuBytes');
      if (plan.fixedGpuBufferBytes > gpuCap) throw new Error('morph+skin GPU estimate exceeds budget');
      if (!options.isCurrent()) throw new Error('morph+skin candidate is stale');
      const controllers: ReturnType<typeof createGltfMorphSkinPntSceneController>[] = [];
      const gpuInstances: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>>[] = [];
      try {
        const allowedWeightNodeIndices = [...new Set(keys.map(item => item.nodeIndex))];
        const nodes = prepared.map((item, index) => {
          const controller = createGltfMorphSkinPntSceneController(ownedBytes, item, {
            maxGlbBytes: maxCpuBytes, maxAnimationDecodedBytes: part, allowedWeightNodeIndices,
          });
          controllers.push(controller);
          controller.selectClip(0);
          const node = controller.getNode(keys[index]!.nodeIndex);
          if (!node) throw new Error('morph+skin animated mesh node is unavailable');
          modelSnapshot(node.worldMatrix);
          return node;
        });
        const clipCount = controllers[0]!.clipCount;
        if (controllers.some(controller => controller.clipCount !== clipCount)) {
          throw new Error('morph+skin controllers disagree on clip count');
        }
        const clips = Object.freeze(Array.from({ length: clipCount }, (_, index) => {
          const ranges = controllers.map(controller => controller.getClipRange(index));
          const startTime = Math.min(...ranges.map(range => range.startTime));
          const endTime = Math.max(...ranges.map(range => range.endTime));
          return Object.freeze({ index, startTime, duration: endTime - startTime });
        }));
        let activeClip = clips[0]!;
        let currentSourceTime = activeClip.startTime;
        for (const item of prepared) {
          gpuInstances.push(await factory(device, item, { maxInstanceGpuBytes: gpuCap }));
          if (!options.isCurrent()) throw new Error('morph+skin candidate is stale');
        }
        let closing = false;
        let active: { done: Promise<void>; finish(): void } | undefined;
        let disposal: Promise<void> | undefined;
        return {
          key, keys: Object.freeze(keys.map(item => Object.freeze({ ...item }))), gpuBytes: plan.fixedGpuBufferBytes,
          clips,
          clipName(index: number) { return animationNames[index]; },
          /** Borrowed buffers for a same-queue snapshot; caller must not write or destroy them. */
          getBoundsSources() {
            if (closing || active || !options.isCurrent()) throw new Error('morph+skin scene is busy or stale');
            return keys.map((drawKey, index) => Object.freeze({
              key: Object.freeze({ ...drawKey }), positions: gpuInstances[index]!.drawBuffers.positions,
              vertexCount: gpuInstances[index]!.vertexCount, gateBuffer: gpuInstances[index]!.indirectArgsBuffer,
              indexCount: prepared[index]!.morph.indexCount,
            }));
          },
          get clip() { return activeClip; },
          selectClip(index: number) {
            if (closing || active || !options.isCurrent()) throw new Error('morph+skin scene is busy or stale');
            if (!Number.isSafeInteger(index) || index < 0 || index >= clips.length) throw new Error('morph+skin clip index is out of range');
            const next = clips[index]!;
            const previous = activeClip;
            const previousTime = currentSourceTime;
            try {
              for (let i = 0; i < controllers.length; i += 1) {
                controllers[i]!.selectClip(index);
                controllers[i]!.sample(next.startTime);
                modelSnapshot(nodes[i]!.worldMatrix);
              }
            } catch (error) {
              let rollbackFailed = false;
              for (const controller of controllers) {
                try { controller.selectClip(previous.index); controller.sample(previousTime); }
                catch { rollbackFailed = true; }
              }
              if (rollbackFailed) {
                closing = true;
                throw new Error('morph+skin clip selection failed and rollback was unavailable', { cause: error });
              }
              throw error;
            }
            activeClip = next;
            currentSourceTime = next.startTime;
          },
          beginFrame(elapsedSeconds: number, loop: boolean,
            setup: SetSkinDrawState, setupShadow?: SetSkinDrawState, layers?: readonly AnimationMixerLayer[]) {
            if (closing || active || !options.isCurrent()) throw new Error('morph+skin scene is busy or stale');
            if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 0 || typeof loop !== 'boolean') throw new Error('morph+skin frame time is invalid');
            const clipStart = activeClip.startTime, clipEnd = clipStart + activeClip.duration;
            const time = loop ? mapLoopedGltfAnimationTime(elapsedSeconds, clipStart, clipEnd) : Math.min(clipStart + elapsedSeconds, clipEnd);
            const models: Array<Float32Array | undefined> = new Array(keys.length);
            const items = keys.map((drawKey, index) => ({
              plan: plan.entries[index]!, instance: gpuInstances[index]!,
              controller: { sample(value: number) {
                const controller = controllers[index]!;
                if (layers === undefined) {
                  const pose = controller.sample(value);
                  models[index] = modelSnapshot(nodes[index]!.worldMatrix);
                  return pose;
                }
                const pose = controller.sampleLayers(layers);
                models[index] = modelSnapshot(nodes[index]!.worldMatrix);
                return { ...pose, animationIndex: null, timeSeconds: value, targetCount: pose.weights.length };
              } },
              setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) =>
                setup(pass, buffers, models[index]!.slice(), drawKey),
              ...(setupShadow ? { setupShadowDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) =>
                setupShadow(pass, buffers, models[index]!.slice(), drawKey) } : {}),
            }));
            const frame = beginGltfMorphSkinPntViewerSceneFrame(items, time);
            if (layers === undefined) currentSourceTime = time;
            const frameModels = models.map((model, index) => Object.freeze({ key: keys[index]!, modelMatrix: model!.slice() }));
            let resolve!: () => void;
            const record = { done: new Promise<void>(done => { resolve = done; }), finish: () => resolve() };
            active = record;
            let finished = false;
            const finish = (commit: boolean) => {
              if (finished) throw new Error('morph+skin frame is already finished');
              try {
                if (commit) {
                  try { frame.commit(); }
                  catch (error) { try { frame.cancel(); } catch {} throw error; }
                } else frame.cancel();
              } finally { finished = true; if (active === record) active = undefined; record.finish(); }
            };
            return Object.freeze({
              modelMatrix: frameModels[0]!.modelMatrix.slice(),
              modelMatrices: Object.freeze(frameModels),
              encode: (encoder: GPUCommandEncoder) => frame.encode(encoder),
              draw: (pass: GPURenderPassEncoder) => frame.draw(pass),
              drawShadow: frame.drawShadow,
              commit: () => finish(true),
              cancel: () => finish(false),
            });
          },
          dispose() {
            if (disposal) return disposal;
            closing = true;
            const pending = active?.done;
            disposal = (async () => {
              if (pending) await pending;
              await gpuLifetime.waitForSafeGpuRetirement();
              for (const gpu of gpuInstances) { try { gpu.dispose(); } catch { /* Continue independent cleanup. */ } }
              for (const controller of controllers) { try { controller.dispose(); } catch { /* Continue independent cleanup. */ } }
            })();
            return disposal;
          },
        };
      } catch (error) {
        if (gpuInstances.length) {
          await gpuLifetime.waitForSafeGpuRetirement();
          for (const gpu of gpuInstances) { try { gpu.dispose(); } catch { /* Continue independent cleanup. */ } }
        }
        for (const controller of controllers) { try { controller.dispose(); } catch { /* Preserve original failure. */ } }
        throw error;
      }
    },
  };
}
