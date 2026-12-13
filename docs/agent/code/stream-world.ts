import {
  createTerraWorldRenderModule, createWorldStreamingModule,
  type App, type Scope, type TerraWorldCamera, type WorldTileProvider,
  type TerraStaticGlbRenderer,
} from '@realityfork/terra';

export function attachStreamedWorld(
  app: App, session: Scope, provider: WorldTileProvider, renderer: TerraStaticGlbRenderer,
  selectionCamera: () => TerraWorldCamera,
  drawCamera: () => Parameters<TerraStaticGlbRenderer['renderWorldWithGpuLod']>[0],
) {
  // Create the supplied renderer with worldStreaming: true and gpuLod: true.
  const world = createWorldStreamingModule({
    provider, renderer, camera: selectionCamera,
    quality: { mergePx: 2, splitPx: 4 },
    residency: { maxCpuBytes: 64 * 1024 ** 2, maxGpuBytes: 192 * 1024 ** 2, maxConcurrentLoads: 4 },
    budget: { uploadBytes: 12 * 1024 ** 2, integrations: 2, loadStarts: 2 },
    onTileError(id, error) { console.error('Tile load failed', id, error); },
  });
  const worldHandle = app.use(world.module, { scope: session });
  try {
    app.use(createTerraWorldRenderModule({ renderer, requires: [worldHandle], cameraFrame: drawCamera }), {
      scope: session,
    });
  } catch (error) {
    app.remove(worldHandle);
    throw error;
  }
  return world;
}
