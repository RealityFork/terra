import { box, frame, orbit, part, program, ray, renderer, size, surface, type V3 } from '../common.ts';
import type { View } from '../ui.ts';
import { createChamber } from './chamber.ts';
import { createSimulation } from './compute.ts';

export async function mountTidalCell(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { hdrBloom: { threshold: 0.72, knee: 0.28, intensity: 0.34, radius: 3 } });
  let simulation: Awaited<ReturnType<typeof createSimulation>> | undefined;
  let chamber: Awaited<ReturnType<typeof createChamber>> | undefined;
  const controller = new AbortController();
  async function dispose() {
    controller.abort();
    await Promise.all([chamber?.draw.dispose(), simulation?.dispose()]);
    await render.dispose();
  }
  try {
    const porcelain = surface([.77,.86,.89],.24,.05);
    const alloy = surface([.24,.37,.45],.31,.45);
    const ink = surface([.007,.014,.028],.39);
    const brass = surface([.94,.39,.072],.32,.42,[.18,.042,.006]);
    const edge = 2.5;
    await render.setProgrammaticScene(program([
      part(box,porcelain,[0,.02,-edge],[9.95,.19,.23]),
      part(box,alloy,[0,.14,-edge],[9.95,.048,.22]),
      part(box,porcelain,[0,.014,edge],[9.95,.15,.23]),
      ...[-4.85,4.85].flatMap(x=>[
        part(box,porcelain,[x,.04,0],[.21,.2,2*edge]),
        part(box,brass,[x,.15,0],[.04,.024,2*edge]),
      ]),
      ...[-3.63,3.63].flatMap(x=>[
        part(box,porcelain,[x,1.52,-2.53],[.22,3.04,.16]),
        part(box,brass,[x,3.04,-2.53],[.22,.065,.17]),
        ...Array.from({length:29},(_,i)=>part(box,i%10===9?brass:ink,
          [x+(i%5===4 ? 0 : .045),.1*(i+1),-2.441],[i%5===4 ? .19 : .096,i%5===4 ? .024 : .012,.013])),
      ]),
    ]));
    const sim = simulation = await createSimulation(render.device);
    const presentation = chamber = await createChamber(render.device, sim.sources, sim.tracers);
    const counts = [2320, 4640, 6144];
    const population = view.choice('Tracers', counts.map(value => value.toLocaleString('en-US')));
    population.selectedIndex = 1;
    const width = view.range('Chamber width', 5.4, 9.4, 9.4, 0.1);
    const gravity = view.range('Gravity', 1, 18, 9.8, 0.1);
    const display = view.choice('Display', ['Liquid surface', 'Flow tracers']);
    const readout = view.output();
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let paused = reduced, reset = true, push = 0, elapsed = 0;
    let preview = false, intro = true;
    let cursor: { x: number; y: number } | undefined;
    let origin: {x: number; y: number} | undefined;
    const pose = orbit(canvas, [0, .74, 0], 9.74, .34, .391, [.72, 1.8]);
    const signal = controller.signal;
    const pause = view.button(paused ? 'Resume' : 'Pause', button => {
      paused = !paused;
      button.textContent = paused ? 'Resume' : 'Pause';
      button.setAttribute('aria-pressed', String(paused));
    });
    pause.setAttribute('aria-pressed', String(paused));
    const peek = view.button('Hold to reveal flow', () => {});
    display.addEventListener('change', () => {
      peek.textContent = display.selectedIndex === 0 ? 'Hold to reveal flow' : 'Hold to reveal surface';
    }, {signal});
    peek.style.touchAction = 'none';
    peek.setAttribute('aria-pressed','false');
    const reveal = (value: boolean) => {
      preview = value;
      peek.setAttribute('aria-pressed',String(value));
    };
    peek.addEventListener('pointerdown', e => {
      if (!e.isPrimary || e.button !== 0) return;
      peek.setPointerCapture(e.pointerId); reveal(true);
    }, {signal});
    for (const event of ['pointerup','lostpointercapture','pointercancel','blur']) {
      peek.addEventListener(event,() => reveal(false),{signal});
    }
    peek.addEventListener('keydown',e => {
      if (e.key===' ' || e.key==='Enter') { e.preventDefault(); reveal(true); }
    },{signal});
    peek.addEventListener('keyup',e => {
      if (e.key===' ' || e.key==='Enter') reveal(false);
    },{signal});
    window.addEventListener('blur',() => reveal(false),{signal});
    view.button('Send a wave', () => { intro = false; push = .48; if (paused) pause.click(); });
    view.button('Release the water', () => { reset = true; if (paused) pause.click(); });
    canvas.addEventListener('pointerdown', event => {
      if (event.isPrimary && event.button === 0) origin = { x: event.clientX, y: event.clientY };
    }, { signal });
    canvas.addEventListener('pointerup', event => {
      if (origin && Math.hypot(event.clientX - origin.x, event.clientY - origin.y) < 6) {
        cursor = { x: event.clientX, y: event.clientY };
      }
      origin = undefined;
    }, { signal });
    canvas.addEventListener('pointercancel', () => { origin = undefined; }, { signal });
    view.hint('Tap the water or send two waves toward each other. Drag to orbit. Hold Reveal to follow the current. Fast tracers turn amber.', {
      text: 'Inspiration idea · matsuoka-601, Splash', href: 'https://splash-fluid.netlify.app/',
    });

    let stirAt: V3 = [0, 0.25, 0], stirTime = 0;
    view.run(async (_time, dt) => {
      const resize = size(canvas, render, 1);
      if (resize) await resize;
      if (reset) {
        sim.reset();
        elapsed = 0;
        push = 0;
        intro = !reduced;
        stirTime = 0;
        reset = false;
      }
      const aspect = canvas.width / canvas.height;
      const fit = Math.max(1,1.36/Math.max(.97,aspect));
      const camera = pose(aspect, false, 2 * Math.atan(Math.tan(.415)*fit));
      const halfWidth = width.valueAsNumber * .5;
      if (cursor) {
        const { origin, direction } = ray(canvas, camera, cursor.x, cursor.y);
        const distance = (.94 - origin[1]) / direction[1];
        if (Number.isFinite(distance) && distance > 0) {
          stirAt = [origin[0] + direction[0] * distance, .94, origin[2] + direction[2] * distance];
          if (Math.abs(stirAt[0]) <= halfWidth && Math.abs(stirAt[2]) <= 2.36) {
            if (paused) pause.click();
            stirTime = .44;
            intro = false;
          }
        }
        cursor = undefined;
      }
      if (!paused) {
        // Use the time actually simulated for paddle and tap durations.
        const tilt = Math.sin(elapsed * 1.91) * 1.62;
        const advanced = sim.advance(dt, halfWidth, gravity.valueAsNumber, 29 * push,
          tilt, [...stirAt, stirTime * 92]);
        elapsed += advanced;
        push = Math.max(0, push - advanced);
        stirTime = Math.max(0, stirTime - advanced);
        if (intro && elapsed > 1.65) { push = .48; intro = false; }
      }
      const smooth = (display.selectedIndex === 0) !== preview;
      const count = counts[population.selectedIndex]!;
      presentation.update(camera, halfWidth, elapsed, sim.index, count, smooth);
      render.render(frame(camera, [.003,.009,.023]), { terrain: presentation.draw, directLights: [
        { kind: 'directional', light: { directionToLight: [-.49, .78, .39], irradiance: [2.6, 2.4, 2.1] } },
      ] });
      readout.value = `${count.toLocaleString('en-US')} tracers · ${smooth ? "Surface" : "Flow"}`;
    }, () => { void dispose(); });
  } catch (error) {
    await dispose();
    throw error;
  }
}
