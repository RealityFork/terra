import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { ActiveScene } from './static-renderer-state.ts';
import { disposeProgrammaticTextures } from './static-renderer-programmatic-materials.ts';
import type { TerraStaticGlbRendererWorldBounds } from './static-renderer-world-bounds.ts';

export interface WorldTile {
  readonly scene: ActiveScene;
  readonly shadowBounds?: TerraStaticGlbRendererWorldBounds;
  readonly origin: readonly [number, number, number];
  readonly cpuBytes: number;
  readonly gpuBytes: number;
  readonly textureBytes: number;
  retirement?: Promise<void>;
}

interface SceneLimits {
  readonly maxSceneCpuBytes: number;
  readonly maxSceneGpuBytes: number;
  readonly maxSceneTextureBytes: number;
  readonly maxDrawCount: number;
}

type SceneAdmission = NonNullable<ActiveScene['giAdmission']>;
type OwnCandidate = (scene: ActiveScene) => ActiveScene;

const MAX_PENDING_SCENE_OPERATIONS = 16;

async function destroyScene(scene: ActiveScene): Promise<void> {
  scene.alphaPicker?.dispose();
  try { await scene.shadowClusters?.dispose(); } catch { /* Continue releasing scene resources. */ }
  try { await scene.morphSkin?.dispose(); } catch { /* Continue releasing scene resources. */ }
  scene.morphSkin = undefined;
  try { await scene.shadowMaskCasters?.dispose(); } catch { /* Continue releasing scene resources. */ }
  scene.shadowMaskCasters = undefined;
  try { await scene.shadowCasters?.dispose(); } catch { /* Continue releasing scene resources. */ }
  scene.shadowCasters = undefined;
  try { await scene.gpuLodReadbackTask; } catch { /* Diagnostics may fail after loss. */ }
  try { await scene.gpuLod?.dispose(); } catch { /* Continue releasing scene resources after a failed retirement. */ }
  scene.gpuLod = undefined;
  scene.gpuLodGi = undefined;
  scene.releaseMixedGeometry?.();
  scene.releaseMixedGeometry = undefined;
  if (scene.source.kind === 'programmatic') {
    for (const { textures } of scene.source.materialSlots.values()) {
      disposeProgrammaticTextures(Object.values(textures).map(value => value.texture));
    }
    scene.source.materialSlots.clear();
  }
  await destroyUploads(scene.buffers, scene.textures, scene.pbrTextureSets);
}

async function destroyUploads(
  buffers: readonly GPUBuffer[], textures: ActiveScene['textures'], textureSets: ActiveScene['pbrTextureSets'],
): Promise<void> {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* Device may already be lost. */ }
  }
  for (const texture of textures) {
    try { texture.destroy(); } catch { /* Device may already be lost. */ }
  }
  await Promise.allSettled(textureSets.map(set => set.dispose()));
}

export function createStaticRendererSceneOwner(
  maxPendingInputBytes: number, waitForSafeGpuRetirement: () => Promise<void>,
) {
  let current: ActiveScene | undefined;
  let lost: ActiveScene | undefined;
  const tiles = new Map<string, WorldTile>();
  let pendingCount = 0;
  let pendingInputBytes = 0;
  let tail: Promise<void> = Promise.resolve();

  function reserve(inputBytes: number, cleanup = false): void {
    if (!cleanup && (pendingCount >= MAX_PENDING_SCENE_OPERATIONS || pendingInputBytes + inputBytes > maxPendingInputBytes)) {
      throw new TerraStaticGlbRendererError('Too many queued scene operations or retained GLB snapshots');
    }
    pendingCount += 1;
    pendingInputBytes += inputBytes;
  }

  function release(inputBytes: number): void {
    pendingCount -= 1;
    pendingInputBytes -= inputBytes;
  }

  function schedule<T>(operation: () => Promise<T>, inputBytes: number): Promise<T> {
    const task = tail.then(operation);
    const settled = task.finally(() => release(inputBytes));
    tail = settled.then(() => undefined, () => undefined);
    return settled;
  }

  async function retire(scene: ActiveScene | undefined): Promise<void> {
    if (!scene) return;
    if (scene.giAdmission && !scene.giAdmissionRetired) {
      scene.giAdmission.retire();
      scene.giAdmissionRetired = true;
    }
    // A rejected queue fence does not prove borrowed draw buffers are idle.
    await waitForSafeGpuRetirement();
    await destroyScene(scene);
    scene.giAdmission?.releaseSceneAfterRetirement();
  }

  function enqueueCleanup<T>(operation: () => Promise<T>): Promise<T> {
    reserve(0, true);
    return schedule(operation, 0);
  }

  return {
    get current() { return current; },
    get tiles(): ReadonlyMap<string, WorldTile> { return tiles; },
    get pendingCount() { return pendingCount; },
    get pendingInputBytes() { return pendingInputBytes; },

    publish(scene: ActiveScene | undefined, admission?: SceneAdmission): ActiveScene | undefined {
      const previous = current;
      previous?.alphaPicker?.dispose();
      if (scene && admission) {
        admission.releaseTemporary();
        admission.activate();
        scene.giAdmission = admission;
      }
      current = scene;
      return previous;
    },

    publishTile(id: string, tile: WorldTile): void {
      tiles.set(id, tile);
    },

    remainingTileLimits(limits: SceneLimits): SceneLimits {
      const remaining = { ...limits };
      // Retiring tiles stay in this map until their GPU resources are gone.
      for (const tile of tiles.values()) {
        remaining.maxSceneCpuBytes -= tile.cpuBytes;
        remaining.maxSceneGpuBytes -= tile.gpuBytes;
        remaining.maxSceneTextureBytes -= tile.textureBytes;
        remaining.maxDrawCount -= tile.scene.draws.length;
      }
      return remaining;
    },

    releaseTile(id: string, tile: WorldTile): Promise<void> {
      tile.retirement ??= enqueueCleanup(async () => {
        await retire(tile.scene);
        tiles.delete(id);
      });
      return tile.retirement;
    },

    detachOnDeviceLoss(): void {
      lost = current;
      current?.alphaPicker?.dispose();
      current = undefined;
    },

    cancelPicking(): void {
      current?.alphaPicker?.dispose();
      lost?.alphaPicker?.dispose();
    },

    async retireActive(): Promise<void> {
      const scene = current ?? lost;
      current = undefined;
      lost = undefined;
      await retire(scene);
    },

    async retireTiles(): Promise<void> {
      if (!tiles.size) return;
      await waitForSafeGpuRetirement();
      await Promise.all([...tiles.values()].map(tile => destroyScene(tile.scene)));
      tiles.clear();
    },

    enqueue<T>(operation: () => Promise<T>, inputBytes = 0): Promise<T> {
      reserve(inputBytes);
      return schedule(operation, inputBytes);
    },

    enqueueCleanup,

    enqueueSnapshot<T, R>(
      inputBytes: number, snapshot: () => T, operation: (captured: T) => Promise<R>,
    ): Promise<R> {
      reserve(inputBytes);
      let captured: T;
      try { captured = snapshot(); }
      catch (error) { release(inputBytes); throw error; }
      return schedule(() => operation(captured), inputBytes);
    },

    async install<T>(
      prepare: (ownCandidate: OwnCandidate) => Promise<T>,
      publish: (prepared: T) => ActiveScene | undefined,
      admission?: SceneAdmission,
    ): Promise<void> {
      let candidate: ActiveScene | undefined;
      let previous: ActiveScene | undefined;
      try {
        const prepared = await prepare(scene => (candidate = scene));
        // The caller validates device and cancellation state just before this synchronous commit.
        previous = publish(prepared);
      } catch (error) {
        if (candidate && (candidate === current || candidate === lost)) {
          admission?.releaseSource();
        } else {
          if (candidate) await retire(candidate);
          else if (admission) await waitForSafeGpuRetirement();
          admission?.rollbackAfterRetirement();
        }
        throw error;
      }
      try { await retire(previous); }
      finally { admission?.releaseSource(); }
    },

    async discardUploads(
      buffers: readonly GPUBuffer[], textures: ActiveScene['textures'], textureSets: ActiveScene['pbrTextureSets'],
    ): Promise<void> {
      if (!buffers.length && !textures.length && !textureSets.length) return;
      await waitForSafeGpuRetirement();
      await destroyUploads(buffers, textures, textureSets);
    },

    retire,
  };
}
