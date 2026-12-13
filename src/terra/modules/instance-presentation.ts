import type { TerraProgrammaticInstanceCreate, TerraProgrammaticInstanceHandle } from '../scene/programmatic-instances.ts';
import type { TerraStaticGlbRenderer } from '../renderer/static/static-glb-renderer.ts';
import type { TerraSceneAssetHandle, TerraSceneInstanceAnimation, TerraSceneInstanceHandle } from '../renderer/static/static-renderer-mixed-scene.ts';
import { createPresentationBuffer, type RenderHandle } from './presentation.ts';

export type TerraInstancePresentation = Omit<TerraProgrammaticInstanceCreate, 'id'>;

export interface TerraSceneInstancePresentation {
  readonly asset: TerraSceneAssetHandle;
  readonly worldMatrix: ArrayLike<number>;
  readonly animation?: TerraSceneInstanceAnimation;
}

/** Borrows the renderer and the assets. Publish in extract, before the render system. */
export function createTerraSceneInstancePresentation(renderer: Pick<TerraStaticGlbRenderer, 'applySceneInstanceChanges'>) {
  const bindings = new Map<RenderHandle, { handle: TerraSceneInstanceHandle; asset: TerraSceneAssetHandle }>();
  return createPresentationBuffer<TerraSceneInstancePresentation>({
    validate(batch) {
      for (const { handle, data } of batch.updates) {
        const binding = bindings.get(handle);
        if (!binding) throw new Error('Missing scene instance presentation binding');
        if (data.asset !== undefined && data.asset !== binding.asset) {
          throw new Error('Replace the presentation instance when changing its asset');
        }
      }
      for (const { handle } of batch.removes) {
        if (!bindings.has(handle)) throw new Error('Missing scene instance presentation binding');
      }
      return undefined;
    },
    publish(batch) {
      const handles = renderer.applySceneInstanceChanges({
        creates: batch.creates.map(({ handle, data }) => ({ id: handle.id, ...data })),
        updates: batch.updates.flatMap(({ handle, data }) => {
          const { worldMatrix, animation } = data;
          return worldMatrix === undefined && animation === undefined ? [] : [{
            handle: bindings.get(handle)!.handle,
            ...(worldMatrix === undefined ? {} : { worldMatrix }),
            ...(animation === undefined ? {} : { animation }),
          }];
        }),
        removes: batch.removes.map(({ handle }) => bindings.get(handle)!.handle),
      });
      for (const { handle } of batch.removes) bindings.delete(handle);
      for (const [index, { handle, data }] of batch.creates.entries()) {
        bindings.set(handle, { handle: handles[index]!, asset: data.asset });
      }
      return undefined;
    },
  });
}

/** Convert presentation batches into a single atomic instance change on a borrowed renderer. */
export function createTerraInstancePresentation(
  renderer: Pick<TerraStaticGlbRenderer, 'applyProgrammaticInstanceChanges'>,
) {
  const bindings = new Map<RenderHandle, { handle: TerraProgrammaticInstanceHandle; meshIndex: number }>();
  return createPresentationBuffer<TerraInstancePresentation>({
    validate(batch) {
      for (const { handle } of batch.removes) {
        if (!bindings.has(handle)) throw new Error('Missing instance presentation binding');
      }
      for (const { handle, data } of batch.updates) {
        const binding = bindings.get(handle);
        if (!binding) throw new Error('Missing instance presentation binding');
        if (data.meshIndex !== undefined && data.meshIndex !== binding.meshIndex) {
          throw new Error('Replace the instance presentation when changing its mesh');
        }
      }
      return undefined;
    },
    publish(batch) {
      const handles = renderer.applyProgrammaticInstanceChanges({
        creates: batch.creates.map(({ handle, data }) => ({ ...data, id: handle.id })),
        updates: batch.updates.map(({ handle, data }) => ({
          handle: bindings.get(handle)!.handle, materialIndex: data.materialIndex, worldMatrix: data.worldMatrix,
        })),
        removes: batch.removes.map(({ handle }) => bindings.get(handle)!.handle),
      });
      for (const { handle } of batch.removes) bindings.delete(handle);
      for (const [index, { handle, data }] of batch.creates.entries()) {
        bindings.set(handle, { handle: handles[index]!, meshIndex: data.meshIndex });
      }
      return undefined;
    },
  });
}
