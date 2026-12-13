import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { ViewerSceneInstanceResource } from './viewer-scene-gpu-stage.ts';
import type { TerraTexture } from '../materials/texture.ts';
import { captureViewerSceneResources } from './viewer-scene-retirement.ts';

export interface ViewerDrawSceneSnapshot {
  readonly drawItems: ViewerPreparedDrawItem[];
  readonly textures: TerraTexture[];
  readonly instances: ViewerSceneInstanceResource[];
}

/** Owns the currently committed draws; detached retirement never reads a newer scene. */
export function createViewerDrawSceneOwner() {
  let current: ViewerDrawSceneSnapshot = { drawItems: [], textures: [], instances: [] };
  const detach = () => {
    const captured = captureViewerSceneResources(current.drawItems, current.textures);
    current = { drawItems: [], textures: [], instances: [] };
    return captured;
  };
  return {
    get drawItems() { return current.drawItems; },
    get textures() { return current.textures; },
    get instances() { return current.instances; },

    /** Called immediately after the build transaction transfers draw ownership. */
    install(drawItems: ViewerPreparedDrawItem[], textures: readonly TerraTexture[], instances: ViewerSceneInstanceResource[]): void {
      current = { drawItems, textures: [...textures], instances };
    },

    /** Detach synchronously and return an idempotent release for the captured scene. */
    detach,

    /** Detach now; borrowed geometry and textures wait for their respective fences. */
    retire(maskFence?: Promise<unknown>, geometryFence?: Promise<unknown>): Promise<void> {
      return detach().release(maskFence, geometryFence);
    },
  };
}
