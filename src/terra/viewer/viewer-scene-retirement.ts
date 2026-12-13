import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { TerraTexture } from '../materials/texture.ts';
import type { TerraViewerNormalOcclusionMaterialOwner } from './materials/viewer-material-uniform-owner.ts';

/** Captures one scene's resources immediately, independent of later viewer scene swaps. */
export function captureViewerSceneResources(
  items: readonly ViewerPreparedDrawItem[],
  textures: readonly TerraTexture[] = [],
) {
  const buffers = new Set<GPUBuffer>();
  const materials = new Set<TerraViewerNormalOcclusionMaterialOwner>();
  const ownedTextures = new Set<TerraTexture>(textures);
  for (const item of items) {
    buffers.add(item.geometry.vertexBuffer);
    buffers.add(item.geometry.indexBuffer);
    if (item.geometry.uv1VertexBuffer) buffers.add(item.geometry.uv1VertexBuffer);
    if (item.material.normalOcclusionOwner) materials.add(item.material.normalOcclusionOwner);
    else buffers.add(item.material.materialBuffer);
    buffers.add(item.instance.modelBuffer);
    for (const texture of item.material.textures) ownedTextures.add(texture);
  }
  let completion: Promise<void> | undefined;
  const releaseBuffers = () => {
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* Continue independent cleanup. */ } }
    for (const material of materials) { try { material.dispose(); } catch { /* Continue independent cleanup. */ } }
  };
  const releaseTextures = () => {
    for (const texture of ownedTextures) { try { texture.destroy(); } catch { /* Continue independent cleanup. */ } }
  };
  const releaseAfterGeometry = (maskRetirement?: Promise<unknown>): Promise<void> => {
    releaseBuffers();
    if (maskRetirement) return maskRetirement.then(releaseTextures, releaseTextures);
    releaseTextures();
    return Promise.resolve();
  };
  return {
    /** Both success and failure of a retirement fence allow best-effort cleanup. */
    release(maskRetirement?: Promise<unknown>, geometryRetirement?: Promise<unknown>): Promise<void> {
      if (completion) return completion;
      let resolveCompletion!: () => void;
      completion = new Promise<void>(resolve => { resolveCompletion = resolve; });
      // Observe MASK rejection immediately even when the geometry fence is still pending.
      const safeMask = maskRetirement?.then(() => undefined, () => undefined);
      const task = geometryRetirement
        ? geometryRetirement.then(() => releaseAfterGeometry(safeMask), () => releaseAfterGeometry(safeMask))
        : releaseAfterGeometry(safeMask);
      void task.then(resolveCompletion, resolveCompletion);
      return completion;
    },
  };
}

/** Drop-in asynchronous retirement for an already captured viewer scene. */
export function releaseViewerSceneResources(
  items: readonly ViewerPreparedDrawItem[],
  textures: readonly TerraTexture[] = [],
  maskRetirement?: Promise<unknown>,
  geometryRetirement?: Promise<unknown>,
): void {
  void captureViewerSceneResources(items, textures).release(maskRetirement, geometryRetirement).catch(() => undefined);
}
