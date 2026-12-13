import type { View } from '../ui';
import { TOTAL, FAR, NEAR, CHUNKS_PER_AXIS, cameraAt, makeChunk, makeMesh, viewProjection, visibleChunks } from './scene';
import { makeOrbGeometry, projectilesAt } from './projectiles';
import { createPublicTerra } from './public-terra';

export async function mountMillion(view: View) {
  const { canvas } = view;
  view.progress('Building one million relic transforms…');
  const chunks: ReturnType<typeof makeChunk>[] = [];
  for (let id = 0; id < CHUNKS_PER_AXIS ** 3; id++) {
    chunks.push(makeChunk(id));
    if (id % 100 === 99) {
      view.progress('Building one million relic transforms…', (id + 1) / CHUNKS_PER_AXIS ** 3);
      await new Promise(resolve => requestAnimationFrame(resolve));
    }
  }
  const mesh = makeMesh();
  view.progress('Preparing full geometry and GPU levels of detail…');
  const renderer = await createPublicTerra(canvas, mesh, chunks, { NEAR, FAR, viewProjection, makeOrbGeometry });
  let time = 0;
  let paused = false;
  let lights = true;
  const speed = view.range('Flight speed', 0.25, 2, 1, 0.25);
  const position = view.range('Route (seconds)', 0, 30, 0, 0.1);
  position.addEventListener('input', () => { time = position.valueAsNumber; });
  view.button('Pause flight', button => {
    paused = !paused;
    button.textContent = paused ? 'Resume flight' : 'Pause flight';
  });
  view.button('Light trails', button => {
    lights = !lights;
    button.setAttribute('aria-pressed', String(lights));
  }).setAttribute('aria-pressed', 'true');
  view.button('Restart flight', () => { time = 0; });
  const readout = view.output();
  view.hint(TOTAL.toLocaleString('en-US') + ' relics · ' + mesh.triangles.toLocaleString('en-US') +
    ' triangles per source mesh. Scrub the route, pause or toggle the moving lights.');
  let last = 0, frames = 0;
  view.run(async (_, dt) => {
    if (!paused) time = (time + dt * speed.valueAsNumber) % 30;
    if (!paused || position.valueAsNumber !== Number(time.toFixed(1))) {
      position.value = time.toFixed(1);
      position.parentElement!.querySelector('output')!.value = position.value;
    }
    const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
    const camera = cameraAt(time);
    const visible = visibleChunks(chunks, camera.eye, camera.target, width / height);
    const orbs = lights ? projectilesAt(time) : [];
    await renderer.render(camera, visible, width, height, orbs);
    const now = performance.now();
    if (!last) last = now;
    else frames++;
    if (now - last >= 500) {
      const ms = (now - last) / frames;
      readout.value = (1000 / ms).toFixed(1) + ' FPS · ' + ms.toFixed(2) + ' ms/frame · ' +
        visible.length + ' chunks · ' + (orbs.length + 1) + ' lights';
      last = now;
      frames = 0;
    }
  }, () => { void renderer.dispose(); });
}
