import {
  createCursorWorldRay, createTerraStaticGlbRenderer, invertWebGpuViewProjection, TerraOrbitCamera, terraFitCameraBounds,
  terraOrbitPerspectiveFrame, type TerraStaticGlbRenderer, type TerraStaticGlbRendererPickHit,
} from '@realityfork/terra/render';

/** One static OPAQUE scene. The host owns the populated renderer and calls draw each frame. */
export function attachModelInspector(
  canvas: HTMLCanvasElement,
  renderer: Pick<TerraStaticGlbRenderer, 'getSceneWorldBounds' | 'render' | 'pickRay'>,
  select: (hit: TerraStaticGlbRendererPickHit | null) => void,
  onPickError: (error: unknown) => void,
) {
  const fit = terraFitCameraBounds(renderer.getSceneWorldBounds());
  if (!fit) throw new Error('No drawable geometry to inspect');
  const { center, radius } = fit;
  const orbit = new TerraOrbitCamera();
  const events = new AbortController();
  const { signal } = events;
  let clip: Float32Array | undefined;
  let press: { id: number; x: number; y: number; dragging: boolean } | undefined;

  function draw() {
    const { clientWidth, clientHeight } = canvas;
    if (signal.aborted || !clientWidth || !clientHeight) { clip = undefined; return; }
    const aspect = clientWidth / clientHeight;
    const { azimuth, elevation } = orbit.angles;
    const distance = Math.max(1.1, 2.4 * orbit.zoom / Math.min(1, aspect)) * radius;
    const camera = terraOrbitPerspectiveFrame(center, radius, azimuth, elevation, distance, aspect);
    renderer.render({ viewProjectionMatrix: camera.clip, cameraPosition: camera.eye }, {
      directLights: [{ kind: 'directional', light: { directionToLight: [0.5, 1, 0.4], irradiance: [3, 2.8, 2.5] } }],
    });
    clip = camera.clip;
  }

  canvas.addEventListener('pointerdown', event => {
    if (press || !event.isPrimary || event.button !== 0 || !clip) return;
    canvas.setPointerCapture(event.pointerId);
    press = { id: event.pointerId, x: event.clientX, y: event.clientY, dragging: false };
  }, { signal });
  canvas.addEventListener('pointermove', ({ pointerId, clientX, clientY }) => {
    if (!press || press.id !== pointerId) return;
    const dx = clientX - press.x, dy = clientY - press.y;
    if (!press.dragging && Math.hypot(dx, dy) <= 5) return;
    press = { id: pointerId, x: clientX, y: clientY, dragging: true };
    const { width, height } = canvas.getBoundingClientRect();
    if (width && height) orbit.orbit(dx, dy, width, height);
  }, { signal });
  canvas.addEventListener('pointerup', ({ pointerId, clientX, clientY }) => {
    if (!press || press.id !== pointerId) return;
    const { x, y, dragging } = press;
    press = undefined;
    if (!clip || dragging || Math.hypot(clientX - x, clientY - y) > 5) return;
    const viewport = canvas.getBoundingClientRect();
    if (clientX < viewport.left || clientX >= viewport.right || clientY < viewport.top || clientY >= viewport.bottom) return;
    let hit;
    try {
      // Input can change the camera between frames. Unproject with the last submitted matrix.
      const ray = createCursorWorldRay({
        cursor: [clientX, clientY], viewport, inverseViewProjection: invertWebGpuViewProjection(clip),
      });
      hit = renderer.pickRay(ray.origin, ray.direction);
    } catch (error) {
      onPickError(error);
      return;
    }
    select(hit);
  }, { signal });
  function cancel(event: PointerEvent) {
    if (event.pointerId === press?.id) press = undefined;
  }
  canvas.addEventListener('pointercancel', cancel, { signal });
  canvas.addEventListener('lostpointercapture', cancel, { signal });
  canvas.addEventListener('wheel', event => {
    if (event.ctrlKey) return;
    event.preventDefault();
    const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
    orbit.zoomByWheel(event.deltaY * scale);
  }, { signal, passive: false });

  return {
    draw,
    reset() { orbit.reset(); },
    dispose() {
      events.abort();
      if (press && canvas.hasPointerCapture(press.id)) canvas.releasePointerCapture(press.id);
      press = undefined;
      clip = undefined;
    },
  };
}

/** Standalone setup for a self-contained GLB. The host still owns the frame loop. */
export async function openModel(
  canvas: HTMLCanvasElement, file: File,
  select: (hit: TerraStaticGlbRendererPickHit | null) => void, onPickError: (error: unknown) => void,
) {
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    canvasSizing: 'css-pixels', directLighting: 'bounded',
  });
  try {
    await renderer.setScene(await file.arrayBuffer());
    const view = attachModelInspector(canvas, renderer, select, onPickError);
    return {
      draw: view.draw, reset: view.reset,
      async dispose() { view.dispose(); await renderer.dispose(); },
    };
  } catch (error) {
    await renderer.dispose();
    throw error;
  }
}
