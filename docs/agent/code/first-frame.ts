import {
  Node, createTerraBox, createTerraPlane, createTerraPbrMaterial,
  createTerraStaticGlbRenderer, terraFitCameraBounds, terraOrbitPerspectiveFrame,
} from '@realityfork/terra/render';

export async function startFirstFrame(
  canvas: HTMLCanvasElement,
  options: { asset?: string | URL; shadows?: boolean; onError?: (error: unknown) => void } = {},
) {
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    canvasSizing: 'css-pixels',
    directLighting: 'bounded',
    directionalShadow: options.shadows ? { mapSize: 1024 } : undefined,
  });

  try {
    if (options.asset) {
      const response = await fetch(options.asset);
      if (!response.ok) throw new Error(`GLB request failed: ${response.status}`);
      await renderer.setScene(await response.arrayBuffer());
    } else {
      const floor = new Node('floor');
      const box = new Node('box', [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0.5, 0, 1]);
      await renderer.setProgrammaticScene({
        roots: [floor, box],
        meshes: [createTerraPlane({ width: 5, depth: 5 }), createTerraBox()],
        materials: [
          createTerraPbrMaterial({ baseColorFactor: [0.24, 0.28, 0.32, 1], roughnessFactor: 0.8 }),
          createTerraPbrMaterial({ baseColorFactor: [0.83, 0.43, 0.17, 1], roughnessFactor: 0.45 }),
        ],
        meshBindings: [
          { node: floor, meshIndex: 0, materialIndex: 0 },
          { node: box, meshIndex: 1, materialIndex: 1 },
        ],
        lights: [],
      });
    }

    const bounds = terraFitCameraBounds(renderer.getSceneWorldBounds());
    if (!bounds) throw new Error('The scene contains no drawable geometry');
    const light = { direction: [0.5, 1, 0.4], radiance: [3, 2.8, 2.5] } as const;
    let azimuth = 0.6;
    let distance = bounds.radius * 2.4;
    let frameId = 0;
    let stopped = false;
    let submitted: Promise<unknown> = Promise.resolve();

    function draw() {
      const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
      const fitDistance = distance / Math.min(1, aspect);
      const camera = terraOrbitPerspectiveFrame(bounds!.center, bounds!.radius, azimuth, 0.52, fitDistance, aspect);
      const frame = { viewProjectionMatrix: camera.clip, cameraPosition: camera.eye };
      if (options.shadows) return renderer.renderWithDirectionalShadow(frame, light);
      renderer.render(frame, {
        directLights: [{ kind: 'directional', light: { directionToLight: light.direction, irradiance: light.radiance } }],
      });
    }

    const firstResult = await draw();
    function schedule() {
      if (stopped) return;
      frameId = requestAnimationFrame(() => {
        submitted = Promise.resolve().then(draw).then(schedule, error => {
          stopped = true;
          options.onError?.(error);
        });
      });
    }
    schedule();

    return {
      renderer,
      firstResult,
      orbit(deltaRadians: number) { azimuth += deltaRadians; },
      zoom(scale: number) {
        if (Number.isFinite(scale) && scale > 0) {
          distance = Math.min(bounds.radius * 20, Math.max(bounds.radius * 1.1, distance * scale));
        }
      },
      async dispose() {
        stopped = true;
        cancelAnimationFrame(frameId);
        try { await submitted; } finally { await renderer.dispose(); }
      },
    };
  } catch (error) {
    await renderer.dispose();
    throw error;
  }
}
