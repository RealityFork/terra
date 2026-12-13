import { createTerraGpuCrowd, type TerraCrowdDraw }
  from '@realityfork/terra/render';
import { addAssets, camera as fixedCamera, frame, orbit, renderer, size, transform } from './common.ts';
import { arena, arenaLights, background } from './crowd-arena.ts';
import { exhibitBytes } from './exhibit.ts';
import { createCrowdSkirmish } from './crowd-skirmish.ts';
import { createCrowdFragments } from './crowd-fragments.ts';
import { bindRunPreset, createRunHistory } from './run-history.ts';
import type { View } from './ui.ts';

const maxUnits = 6000;
const models = ['runner', 'infantry', 'shieldbearer'];

export async function mountCrowdClash(view: View) {  const loadStarted = performance.now();
  const { canvas } = view;
  view.progress('Loading IdleTowerD characters');
  const assets = await Promise.all(models.map(async model => {
    const [glb, distant] = await Promise.all([exhibitBytes('crowd/' + model + '.glb'), exhibitBytes('crowd/' + model + '.indices')]);
    return { glb, distantIndices: new Uint32Array(distant), capacity: Math.ceil(maxUnits / models.length) };
  }));
  const render = await renderer(canvas, { mixedScene: { drawCapacity: 32 } });
  let crowd: TerraCrowdDraw | undefined;
  let fragments: Awaited<ReturnType<typeof createCrowdFragments>> | undefined;
  try {
    view.progress('Preparing GPU skeletons and instancing');
    crowd = await createTerraGpuCrowd(render.device, assets);
    fragments = await createCrowdFragments(render.device);
    const [surface] = await addAssets(render, [arena()]);
    render.applySceneInstanceChanges({ creates: [{ id: 'arena', asset: surface!, worldMatrix: transform([0, 0, 0]) }] });
  } catch (error) {
    await fragments?.dispose();
    await crowd?.dispose();
    await render.dispose();
    throw error;
  }

  const draw = crowd;
  const debris = fragments;
  const presentation: TerraCrowdDraw = {
    ...draw,
    get stats() { return draw.stats; },
    draw(pass, frame) {
      draw.draw(pass, frame);
      debris.draw(pass, frame);
    },
  };
  let skirmish = createCrowdSkirmish(maxUnits, debris.emit);
  const population = view.range('Population', 1000, maxUnits, 3000, 1000);
  bindRunPreset(population,'units',['1000','2000','3000','4000','5000','6000']);
  const readout = view.output();
  let paused = false;
  const pause = view.button('Pause', button => {
    paused = !paused;
    button.textContent = paused ? 'Resume' : 'Pause';
    button.setAttribute('aria-pressed', String(paused));
  });
  pause.setAttribute('aria-pressed', 'false');
  view.hint('Drag to orbit. Scroll to inspect the fighting up close. Runner, Infantry and Shieldbearer by IdleTowerD.');
  const camera = orbit(canvas, [0, 0.2, 0], 85, 0.41, 0.91, [0.16, 1.8]);
  const step = 1 / 45;
  let accumulated = 0, simulationTime = 0;
  let previousWallTime = 0, wallFrameSeconds = 1 / 60;
  let nextUpdate = 0;
  const loadTime = view.output();
  const result = view.output();
  const flightFrames = 240;
  const warmup = 30;
  let flight = -1, lastSample = 0;
  let intervals: number[] = [];
  let dimensions = '';
  const history = createRunHistory(result,canvas,'crowd-clash','frame-interval');
  function finishFlight() {
    flight = -1;
    population.disabled = pause.disabled = false;
    fly.textContent = 'Run camera flight';
  }
  const interruptHidden = () => {
    if (document.hidden && flight >= 0) {
      finishFlight();
      result.value = 'Flight interrupted when the tab became hidden.';
    }
  };
  document.addEventListener('visibilitychange', interruptHidden);
  const fly = view.button('Run camera flight', () => {
    if (flight >= 0) {
      finishFlight();
      result.value = ['Flight cancelled',history.summary()].filter(Boolean).join(' | ');
      return;
    }
    skirmish = createCrowdSkirmish(maxUnits, debris.emit);
    debris.reset();
    simulationTime = accumulated = 0;
    flight = 0;
    intervals = [];
    dimensions = canvas.width + '×' + canvas.height;
    population.disabled = pause.disabled = true;
    fly.textContent = 'Cancel flight';
    result.value = 'Warming up…';
  });
  view.run(async (time, dt) => {
    const resize = size(canvas, render, 1);
    if (resize) await resize;
    skirmish.setPopulation(population.valueAsNumber);
    if (flight >= 0) dt = step;
    if (!paused || flight >= 0) {
      simulationTime += dt;
      accumulated += dt;
      while (accumulated >= step) {
        debris.advance(step);
        skirmish.step(step);
        accumulated -= step;
      }
    }
    const now = performance.now();
    if (previousWallTime) wallFrameSeconds += ((now - previousWallTime) / 1000 - wallFrameSeconds) * 0.09;
    previousWallTime = now;
    let pose;
    if (flight >= 0) {
      if (document.hidden || dimensions !== canvas.width + '×' + canvas.height) {
        finishFlight();
        result.value = 'Flight interrupted. Keep the window size and tab visible, then run again.';
      } else if (flight >= warmup) {
        if (flight > warmup) intervals.push(now - lastSample);
        lastSample = now;
        if (intervals.length === flightFrames) {
          history.record(intervals,warmup,{population:population.valueAsNumber,simulationStepSeconds:step},
            population.value + ' units at ' + dimensions);
          finishFlight();
        } else if (flight === warmup) result.value = 'Measuring 240 frame intervals…';
      }
    }
    if (flight >= 0) {
      const t = Math.max(0,flight-warmup)/flightFrames;
      const radius = t < .8 ? 80-67*t/.8 : 13+67*(t-.8)/.2;
      const angle = .41 + Math.PI*1.6*t;
      pose = fixedCamera([Math.sin(angle)*radius, radius*.78, Math.cos(angle)*radius],
        [0,.2,0],canvas.width/canvas.height,.86);
      flight++;
    } else pose = camera(undefined, false, 0.86);
    const focal = pose.projection[5]! * canvas.height / 2;
    skirmish.pack(pose.eye, focal).forEach((rows, index) => draw.updateGroup(index, rows.near, rows.nearCount, rows.farCount));
    draw.setTime(simulationTime);
    render.render(frame(pose, background), { directLights: arenaLights, crowd: presentation });
    if (!loadTime.value) loadTime.value = 'Scene ready in ' + ((performance.now()-loadStarted)/1000).toFixed(2) + ' s';
    if (time >= nextUpdate) {
      const stats = draw.stats;
      readout.value = Math.round(1 / wallFrameSeconds) + ' FPS · ' + stats.instances.toLocaleString('en') +
        ' units · ' + skirmish.defeated.toLocaleString('en') + ' knockouts · ' + stats.poseCount +
        ' GPU poses · ' + stats.meshDraws + ' instanced mesh draws';
      canvas.dataset.instances = String(stats.instances);
      canvas.dataset.poseCount = String(stats.poseCount);
      canvas.dataset.meshDraws = String(stats.meshDraws);
      canvas.dataset.triangles = String(stats.triangles);
      canvas.dataset.knockouts = String(skirmish.defeated);
      canvas.dataset.fragmentBursts = String(debris.activeBursts);
      nextUpdate = time + 0.25;
    }
  }, () => { history.dispose(); document.removeEventListener('visibilitychange', interruptHidden); void debris.dispose(); void draw.dispose(); void render.dispose(); });
}
