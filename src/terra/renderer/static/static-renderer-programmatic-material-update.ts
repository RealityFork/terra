import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import {
  applyProgrammaticMaterialFactors, createProgrammaticMaterialGroup, describeProgrammaticMaterial,
  disposeProgrammaticTextures, packProgrammaticMaterial, programmaticTextureSlots,
  snapshotProgrammaticMaterialUpdate, stageProgrammaticTextures, validateProgrammaticMaterialGeometry,
  type TerraProgrammaticMaterialUpdate, type ProgrammaticBoundTexture, type ProgrammaticGpuMaterial,
} from './static-renderer-programmatic-materials.ts';
import {
  createPatchGiDraws, prepareCanonicalProgrammaticPatchGi, rebindProgrammaticGiCandidate,
} from './static-renderer-scene-preparation.ts';
import type { createStaticRendererSceneOwner } from './static-renderer-scene-owner.ts';
import type { ActiveScene, DrawPrimitive, PatchGiDraw, PatchGiInputData, RendererLayouts } from './static-renderer-state.ts';

interface MaterialUpdateOptions {
  readonly device: GPUDevice;
  readonly layouts: RendererLayouts;
  readonly lifetime: StaticRendererGpuLifetime;
  readonly sceneOwner: ReturnType<typeof createStaticRendererSceneOwner>;
  readonly normalOcclusion: boolean;
  readonly patchGiAvailable: boolean;
  readonly maxPendingInputBytes: number;
  readonly maxSceneCpuBytes: number;
  readonly maxSceneGpuBytes: number;
  readonly maxSceneTextureBytes: number;
  assertReady(): void;
  invalidate(scene: ActiveScene, retireLod: boolean): void;
}

function materialIndex(draw: DrawPrimitive): number {
  const index = draw.programmaticMaterialIndex ?? draw.primitive.materialIndex;
  if (index === undefined) throw new TerraStaticGlbRendererError('Programmatic draw has no material slot');
  return index;
}

function disposeBuffers(buffers: Iterable<GPUBuffer>): void {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* Device loss can invalidate allocations. */ }
  }
}

/** Publish a validated batch on the live scene. Bind groups and texture references move together. */
export function createStaticRendererProgrammaticMaterialUpdater(options: MaterialUpdateOptions) {
  const { device, layouts, lifetime, sceneOwner, assertReady } = options;

  return async function updateProgrammaticMaterials(update: TerraProgrammaticMaterialUpdate): Promise<void> {
    assertReady();
    if (sceneOwner.pendingCount >= 16) throw new TerraStaticGlbRendererError('Too many queued scene operations');
    const input = snapshotProgrammaticMaterialUpdate(update,
      Math.min(options.maxPendingInputBytes - sceneOwner.pendingInputBytes, options.maxSceneCpuBytes));
    return sceneOwner.enqueue(async () => {
      assertReady();
      const scene = sceneOwner.current;
      if (!scene || scene.source.kind !== 'programmatic' || scene.source.generation !== input.sceneGeneration) {
        throw new TerraStaticGlbRendererError('Programmatic scene generation is stale');
      }
      if (!input.materials.length) return;
      const source = scene.source;
      const cpuPeak = source.cpuReservation + input.inputBytes;
      const texturePeak = source.textureBytes + input.uploadBytes;
      const gpuBasePeak = source.gpuBaseBytes + texturePeak;
      const priorGiBytes = scene.patchGiInput?.raster.packedGpuBytes ?? 0;
      if (cpuPeak > options.maxSceneCpuBytes || texturePeak > options.maxSceneTextureBytes ||
          gpuBasePeak + priorGiBytes > options.maxSceneGpuBytes) {
        throw new TerraStaticGlbRendererError('Programmatic material update exceeds configured GPU, texture or CPU budget');
      }
      const geometryByMaterial = new Map<number, DrawPrimitive['primitive'][]>();
      for (const draw of scene.draws) {
        const index = materialIndex(draw);
        const primitives = geometryByMaterial.get(index);
        if (primitives) primitives.push(draw.primitive);
        else geometryByMaterial.set(index, [draw.primitive]);
      }
      const entries = input.materials.map(patch => {
        const prior = source.materialSlots.get(patch.materialIndex);
        if (!prior) throw new TerraStaticGlbRendererError('Programmatic material index is outside the scene');
        const presence = { ...prior.textures, ...patch.textures };
        for (const geometry of geometryByMaterial.get(patch.materialIndex) ?? []) {
          validateProgrammaticMaterialGeometry(geometry, presence);
        }
        return { patch, prior, factors: applyProgrammaticMaterialFactors(prior, patch) };
      });
      const isCurrent = () => sceneOwner.current === scene && scene.source === source && source.generation === input.sceneGeneration;
      const ensureCurrent = () => {
        assertReady();
        if (!isCurrent()) throw new TerraStaticGlbRendererError('Programmatic scene changed during material update');
      };
      const nextMaterials = [...scene.parsed.materials];
      const nextDescriptors = [...scene.materialDescriptors.materials];
      const staged = new Map<number, { slot: ProgrammaticGpuMaterial; uniform: Float32Array }>();
      const allocatedTextures: GPUTexture[] = [], allocatedGi: GPUBuffer[] = [];
      const oldTextures = new Set<ProgrammaticBoundTexture>();
      const scopes: ErrorScopeStack = { count: 0 };
      let bindingChanged = false, committed = false;
      try {
        device.pushErrorScope('out-of-memory'); scopes.count++;
        device.pushErrorScope('validation'); scopes.count++;
        for (const { patch, prior, factors } of entries) {
          const index = patch.materialIndex;
          const textures = stageProgrammaticTextures(device, prior.textures, patch.textures, allocatedTextures);
          const description = describeProgrammaticMaterial(factors, textures, index);
          nextMaterials[index] = description.materialInfo;
          nextDescriptors[index] = description.descriptor;
          const uniform = packProgrammaticMaterial(factors, description.materialInfo, options.normalOcclusion);
          let changed = false;
          for (const slot of programmaticTextureSlots) {
            if (prior.textures[slot] === textures[slot]) continue;
            changed = true;
            const old = prior.textures[slot];
            if (old) oldTextures.add(old);
          }
          bindingChanged ||= changed;
          const group = changed ? createProgrammaticMaterialGroup(device, layouts, prior.buffer, uniform.byteLength, textures, index)
            : prior.group;
          staged.set(index, { slot: { ...factors, textures, buffer: prior.buffer, group }, uniform });
        }
        const errors = await lifetime.raceDeviceLoss(popErrorScopes(device, scopes));
        const error = errors.find(value => value !== null);
        if (error) throw new TerraStaticGlbRendererError('Programmatic material GPU setup failed: ' + error.message, { cause: error });
        ensureCurrent();

        const nextParsed = { ...scene.parsed, materials: nextMaterials };
        let nextGi: PatchGiInputData | undefined;
        let nextGiDraws: readonly PatchGiDraw[] | undefined;
        let nextGiReason = scene.patchGiReason;
        if (options.patchGiAvailable) {
          const textured = [...geometryByMaterial.keys()].some(index => nextMaterials[index]?.textureInfos);
          if (textured) nextGiReason = 'Patch GI is unavailable for textured programmatic materials';
          else {
            try {
              const candidate = prepareCanonicalProgrammaticPatchGi(scene, cpuPeak, gpuBasePeak,
                options.maxSceneCpuBytes, options.maxSceneGpuBytes, nextParsed);
              if (scene.patchGiInput && scene.patchGiDraws) {
                const rebound = rebindProgrammaticGiCandidate(scene, candidate, nextParsed);
                nextGi = rebound.input;
                nextGiDraws = rebound.draws;
              } else {
                nextGiDraws = await createPatchGiDraws(device, scene, candidate, options.maxSceneGpuBytes, lifetime,
                  { buffers: allocatedGi, isCurrent, raceDeviceLoss: lifetime.raceDeviceLoss });
                nextGi = candidate;
              }
              nextGiReason = undefined;
            } catch (error) {
              ensureCurrent();
              if (scene.patchGiInput) throw error;
              nextGiReason = error instanceof Error ? error.message : String(error);
            }
          }
        }
        ensureCurrent();
        const retireLod = bindingChanged || scene.gpuLodGi !== undefined;
        const lod = retireLod ? scene.gpuLod : undefined;
        const readback = retireLod ? scene.gpuLodReadbackTask : undefined;
        const retiredGi = new Set<GPUBuffer>();
        if (!nextGiDraws) {
          for (const draw of scene.patchGiDraws ?? []) {
            retiredGi.add(draw.vertex);
            retiredGi.add(draw.index);
            retiredGi.add(draw.patchIds);
          }
        }

        // Every binding is validated. Queue order keeps previous draws on their old uniform values.
        for (const { slot, uniform } of staged.values()) {
          device.queue.writeBuffer(slot.buffer, 0, uniform.buffer, uniform.byteOffset, uniform.byteLength);
        }
        for (const [index, { slot }] of staged) {
          source.materialSlots.set(index, slot);
          scene.instancePool?.materials.set(index, slot.group);
        }
        if (bindingChanged) for (const draw of scene.draws) {
          const replacement = staged.get(materialIndex(draw));
          if (replacement) draw.materialGroup = replacement.slot.group;
        }
        scene.parsed = nextParsed;
        scene.materialDescriptors = { ...scene.materialDescriptors, materials: nextDescriptors };
        source.textureBytes = texturePeak - [...oldTextures].reduce((bytes, texture) => bytes + texture.bytes, 0);
        source.cpuReservation += (nextGi?.cpuBytesEstimate ?? 0) - (scene.patchGiInput?.cpuBytesEstimate ?? 0);
        scene.patchGiInput = nextGi;
        scene.patchGiDraws = nextGiDraws;
        scene.patchGiReason = nextGiReason;
        if (retireLod) {
          scene.gpuLod = undefined;
          scene.gpuLodGi = undefined;
          scene.gpuLodViewport = undefined;
        }
        for (let i = scene.buffers.length - 1; i >= 0 && retiredGi.size; i--) {
          if (retiredGi.has(scene.buffers[i]!)) scene.buffers.splice(i, 1);
        }
        scene.buffers.push(...allocatedGi);
        committed = true;
        options.invalidate(scene, retireLod);

        if (oldTextures.size || retiredGi.size || lod) {
          await lifetime.waitForSafeGpuRetirement();
          try {
            await readback?.catch(() => undefined);
            await lod?.dispose();
          } finally {
            disposeProgrammaticTextures([...oldTextures].map(value => value.texture));
            disposeBuffers(retiredGi);
          }
        }
      } finally {
        if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => undefined);
        if (!committed) {
          if (allocatedTextures.length) await lifetime.waitForSafeGpuRetirement();
          disposeProgrammaticTextures(allocatedTextures);
          disposeBuffers(allocatedGi);
        }
      }
    }, input.inputBytes);
  };
}
