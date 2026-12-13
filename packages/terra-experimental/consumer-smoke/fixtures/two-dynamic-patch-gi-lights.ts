/**
 * Minimal package-only example of two moving punctual sources driving the
 * static renderer's direct PBR and experimental one-bounce patch-GI path.
 *
 * The selected GLB must be within the renderer's patch-GI subset: static,
 * single-sided, untextured OPAQUE triangles. COLOR_0 remains per-vertex in
 * direct PBR; GI uses the linear RGB triangle mean. Unsupported scenes fail
 * with the renderer's status reason. This is not ambient lighting,
 * recursive GI, or a full glTF light-node renderer.
 */
import {
  createTerraStaticGlbRenderer,
  type TerraStaticGlbRenderer,
  type TerraStaticGlbRendererFrame,
  type TerraStaticGlbRendererOptions,
} from '@realityfork/terra';

export interface TerraTwoDynamicPatchGiLightPositions {
  readonly point: readonly [number, number, number];
  readonly spot: readonly [number, number, number];
}

export interface TerraTwoDynamicPatchGiExample {
  readonly renderer: TerraStaticGlbRenderer;
  readonly patchGiStatus: TerraStaticGlbRenderer['patchGiStatus'];
  /** Snapshot and render the two current positions in one GI/PBR frame request. */
  renderFrame(frame: TerraStaticGlbRendererFrame, positions: TerraTwoDynamicPatchGiLightPositions): Promise<void>;
  /** Releases the renderer and its GPU resources. Safe to call more than once. */
  dispose(): Promise<void>;
}

export type TerraTwoDynamicPatchGiExampleOptions =
  Omit<TerraStaticGlbRendererOptions, 'patchGi'> & {
    readonly patchGi?: NonNullable<TerraStaticGlbRendererOptions['patchGi']>;
  };

/**
 * Loads one GLB and returns a small handle for moving a point and spot source.
 * Call renderFrame with the new positions each animation frame; both direct
 * PBR and one-bounce patch GI receive that same source list. The caller owns
 * the handle and must call dispose() when finished.
 */
export async function createTwoDynamicPatchGiLightExample(
  canvas: HTMLCanvasElement,
  glb: ArrayBuffer | Uint8Array,
  options: TerraTwoDynamicPatchGiExampleOptions = {},
): Promise<TerraTwoDynamicPatchGiExample> {
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    ...options,
    patchGi: options.patchGi ?? { radius: 2 },
  });
  try {
    await renderer.setScene(glb);
    const patchGiStatus = renderer.patchGiStatus;
    if (patchGiStatus.state !== 'ready') {
      throw new Error(
        'The selected GLB is unsupported by patch GI: ' +
        (patchGiStatus.reason ?? patchGiStatus.state),
      );
    }

    return Object.freeze({
      renderer,
      patchGiStatus,
      async renderFrame(frame: TerraStaticGlbRendererFrame, positions: TerraTwoDynamicPatchGiLightPositions): Promise<void> {
        await renderer.renderWithPatchGi(frame, {
          directLights: [
            {
              kind: 'point',
              light: {
                position: positions.point,
                intensity: [18, 15, 12],
              },
            },
            {
              kind: 'spot',
              light: {
                type: 'spot',
                position: positions.spot,
                emissionDirection: [0, -1, 0],
                color: [1, 0.65, 0.35],
                intensity: 24,
                range: 12,
                innerConeAngle: 0.18,
                outerConeAngle: 0.45,
              },
            },
          ],
        });
      },
      dispose: () => renderer.dispose(),
    });
  } catch (error) {
    await renderer.dispose();
    throw error;
  }
}

/*
Browser usage after building the local package:

// Constrain canvas CSS width and height independently of its intrinsic dimensions.
const example = await createTwoDynamicPatchGiLightExample(canvas, glbBytes, { canvasSizing: 'css-pixels' });
try {
  await example.renderFrame(frame, {
    point: [2, 3, 2],
    spot: [-2, 4, 1],
  });
  // Later frames can move either source without rebuilding the static scene.
  await example.renderFrame(frame, {
    point: [1, 3, 2],
    spot: [0, 4, 1],
  });
} finally {
  await example.dispose();
}
*/
