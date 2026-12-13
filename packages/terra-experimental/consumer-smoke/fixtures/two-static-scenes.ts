/**
 * Browser example using the Terra package's public API.
 *
 * It loads and draws two different self-contained static OPAQUE GLBs in
 * sequence. Embedded PBR textures on TEXCOORD_0 are supported. The returned
 * renderer owns GPU resources; call dispose() when done.
 */
import {
  createTerraStaticGlbRenderer,
  type TerraStaticGlbRenderer,
  type TerraStaticGlbRendererFrame,
  type TerraStaticGlbRendererOptions,
  type GltfLocalResourceFile,
} from '@realityfork/terra';

/** Load an explicitly supplied local glTF package and render it with an existing renderer. */
export async function renderLocalGltf(
  renderer: TerraStaticGlbRenderer,
  gltf: Blob,
  gltfPath: string,
  resources: readonly GltfLocalResourceFile[],
  frame: TerraStaticGlbRendererFrame,
): Promise<void> {
  await renderer.setSceneFromGltf(gltf, resources, { gltfPath });
  renderer.render(frame);
}

export async function renderTwoStaticGlbs(
  canvas: HTMLCanvasElement,
  firstUrl: string | URL,
  secondUrl: string | URL,
  frame: TerraStaticGlbRendererFrame,
  options: TerraStaticGlbRendererOptions = {},
  fetcher: typeof fetch = fetch,
): Promise<TerraStaticGlbRenderer> {
  const renderer = await createTerraStaticGlbRenderer(canvas, options);
  try {
    for (const url of [firstUrl, secondUrl]) {
      const response = await fetcher(url);
      if (!response.ok) {
        throw new Error('GLB request failed (' + response.status + '): ' + String(url));
      }
      const bytes = new Uint8Array(await response.arrayBuffer());
      await renderer.setScene(bytes);
      renderer.render(frame);
    }
    return renderer;
  } catch (error) {
    await renderer.dispose();
    throw error;
  }
}

/*
Browser usage after building the local package:

const renderer = await renderTwoStaticGlbs(
  document.querySelector('canvas')!,
  '/models/scene-a.glb',
  '/models/scene-b.glb',
  {
    viewProjectionMatrix: cameraViewProjection,
    cameraPosition: [0, 0, 5],
  },
  { canvasSizing: 'css-pixels' }, // Constrain both CSS dimensions externally.
);
// To move one mesh instance, copy its world matrix, edit the copy, then call
// await renderer.setInstanceWorldTransform(instance.instanceIndex, matrix).
// Pass undefined to restore the imported transform. Call renderer.render(frame)
// for each frame; this example uses the fixed direct PBR light.
*/

/**
 * Loads a static OPAQUE PBR GLB, renders its direct-light baseline, and reports
 * whether the optional one-bounce patch-GI path supports the selected scene.
 *
 * Textured GLBs remain renderable in the baseline path. The current patch-GI
 * subset is untextured, so a textured scene reports an unsupported status and
 * keeps using the regular renderer instead of silently dropping its textures.
 */
export async function renderPbrGlbWithGiStatus(
  canvas: HTMLCanvasElement,
  glb: ArrayBuffer | Uint8Array,
  frame: TerraStaticGlbRendererFrame,
  options: TerraStaticGlbRendererOptions = {},
): Promise<{
  readonly renderer: TerraStaticGlbRenderer;
  readonly patchGiStatus: TerraStaticGlbRenderer['patchGiStatus'];
}> {
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    ...options,
    patchGi: options.patchGi ?? { radius: 1 },
  });
  try {
    await renderer.setScene(glb);
    const patchGiStatus = renderer.patchGiStatus;
    if (patchGiStatus.state === 'ready') {
      await renderer.renderWithPatchGi(frame);
    } else {
      renderer.render(frame);
    }
    return Object.freeze({ renderer, patchGiStatus });
  } catch (error) {
    await renderer.dispose();
    throw error;
  }
}

/*
Browser usage after building the local package:

const result = await renderPbrGlbWithGiStatus(
  canvas,
  await (await fetch('/models/static-pbr-textures.glb')).arrayBuffer(),
  frame,
  { patchGi: { radius: 1.5 }, canvasSizing: 'css-pixels' }, // Constrain both CSS dimensions externally.
);
console.log(result.patchGiStatus.state, result.patchGiStatus.reason);
// Keep the returned renderer for later frames; call dispose() when finished.
*/
