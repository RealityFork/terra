import {
  createTerraStaticGlbRenderer, terraFitCameraBounds, terraOrbitPerspectiveFrame,
} from '@realityfork/terra/render';

/** Load a supported TRS GLB and expose a deterministic scrub control. */
export async function loadAnimatedGlb(
  canvas: HTMLCanvasElement, url: string | URL, clipIndex = 0,
) {
  const renderer = await createTerraStaticGlbRenderer(canvas, { animation: 'trs', canvasSizing: 'css-pixels' });
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`GLB request failed: ${response.status}`);
    await renderer.setScene(await response.arrayBuffer());
    const clip = renderer.animations.find(item => item.index === clipIndex);
    if (!clip) throw new Error(`Missing animation clip: ${clipIndex}`);
    await renderer.selectAnimation(clip.index, { loop: false });
    const bounds = terraFitCameraBounds(renderer.getSceneWorldBounds());
    if (!bounds) throw new Error('The animated scene contains no drawable geometry');

    async function scrub(elapsedSeconds: number) {
      await renderer.sampleAnimation(elapsedSeconds);
      const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
      const distance = bounds!.radius * 2.8 / Math.min(1, aspect);
      const camera = terraOrbitPerspectiveFrame(bounds!.center, bounds!.radius, 0, 0.12, distance, aspect);
      renderer.render({ viewProjectionMatrix: camera.clip, cameraPosition: camera.eye });
    }
    await scrub(0);
    return {
      duration: clip.duration,
      scrub,
      dispose: () => renderer.dispose(),
    };
  } catch (error) {
    await renderer.dispose();
    throw error;
  }
}
