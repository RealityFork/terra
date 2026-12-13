/**
 * Browser example using the local package's public GPU LOD API.
 *
 * Pass a self-contained static OPAQUE GLB centered around the origin. The
 * base-color and metallic-roughness textures may use KHR_texture_transform
 * with effective TEXCOORD_0. Other transformed slots and UV sets are rejected.
 * Move the camera with setDistance(), observe the returned mode and asynchronously
 * sampled diagnostics, then call dispose(). Hi-Z occlusion is currently disabled.
 * LOD error bounds geometry, not texture appearance; neither
 * performance nor real-GPU validation is assumed.
 */
import {
  createTerraStaticGlbRenderer,
  type TerraStaticGlbRenderer,
} from '@realityfork/terra';

export interface GpuLodExample {
  setDistance(distance: number): void;
  dispose(): Promise<void>;
}

export async function startGpuLodExample(
  canvas: HTMLCanvasElement,
  glb: ArrayBuffer | Uint8Array,
  onFrame: (result: {
    readonly mode: 'gpu-indirect' | 'direct-fallback';
    readonly reason: string | null;
    readonly diagnostics: TerraStaticGlbRenderer['gpuLodDiagnostics'];
    readonly lastFrame: TerraStaticGlbRenderer['lastFrameDiagnostics'];
  }) => void,
  onError: (error: unknown) => void,
): Promise<GpuLodExample> {
  // The host must constrain both CSS dimensions independently of canvas.width/height.
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    canvasSizing: 'css-pixels',
    gpuLod: true,
    textureTransform: 'base-mr-uv0',
    maxGpuLodBytes: 128 * 1024 * 1024,
  });
  try {
    await renderer.setScene(glb);
  } catch (error) {
    await renderer.dispose();
    throw error;
  }

  const fov = Math.PI / 3;
  const near = 0.1;
  const far = 1000;
  let distance = 5;
  let stopped = false;
  let animationFrame = 0;
  let inFlight: Promise<void> = Promise.resolve();

  const render = (milliseconds: number): void => {
    if (stopped) return;
    // Match the renderer's physical canvas dimensions on every frame.
    const pixelRatio = typeof devicePixelRatio === 'number' ? devicePixelRatio : 1;
    const width = Math.max(1, Math.floor(canvas.clientWidth * pixelRatio));
    const height = Math.max(1, Math.floor(canvas.clientHeight * pixelRatio));
    const focal = 1 / Math.tan(fov / 2);
    // Column-major, right-handed, WebGPU depth range [0, 1].
    const projectionFromView = new Float32Array([
      focal * height / width, 0, 0, 0,
      0, focal, 0, 0,
      0, 0, far / (near - far), -1,
      0, 0, near * far / (near - far), 0,
    ]);
    const viewFromWorld = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -distance, 1,
    ]);
    inFlight = (async () => {
      try {
        const result = await renderer.renderWithGpuLod({
          viewFromWorld, projectionFromView, cameraPosition: [0, 0, distance],
          timestampSeconds: milliseconds / 1000, verticalFovRadians: fov,
          nearPlane: near, pixelTolerance: 2,
        });
        if (!stopped) onFrame({ ...result, diagnostics: renderer.gpuLodDiagnostics, lastFrame: renderer.lastFrameDiagnostics });
      } catch (error) {
        if (!stopped) { stopped = true; onError(error); }
      }
      if (!stopped) animationFrame = requestAnimationFrame(render);
    })();
  };

  animationFrame = requestAnimationFrame(render);
  let disposal: Promise<void> | undefined;
  return Object.freeze({
    setDistance(value: number) {
      if (!Number.isFinite(value) || value <= near || value >= far) {
        throw new RangeError('distance must be finite and inside the camera near/far range');
      }
      distance = value;
    },
    dispose() {
      if (!disposal) {
        stopped = true;
        cancelAnimationFrame(animationFrame);
        disposal = inFlight.finally(() => renderer.dispose());
      }
      return disposal;
    },
  });
}

/*
const example = await startGpuLodExample(
  document.querySelector('canvas')!,
  await (await fetch('/models/static-opaque.glb')).arrayBuffer(),
  ({ mode, reason, diagnostics, lastFrame }) => console.log(mode, reason, diagnostics, lastFrame),
  console.error,
);
example.setDistance(30);
// On teardown: await example.dispose();
*/
