import { exhibitFor } from './collection';
import type { View } from './ui.ts';

const query = new URLSearchParams(location.search);
const demo = query.get('demo');
const entry = exhibitFor(demo === 'kinetic-foundry' && query.get('render') === 'meteorites'
  ? 'meteorites' : demo ?? '');
const title = document.querySelector('#title')!;
const summary = document.querySelector('#summary')!;
const canvas = document.querySelector('canvas')!;
const overlay = document.querySelector<HTMLElement>('#overlay')!;
const status = document.querySelector<HTMLOutputElement>('#status')!;
const loading = document.querySelector<HTMLElement>('#stage-progress')!;
const progress = loading.querySelector('progress')!;
const poster=document.querySelector<HTMLImageElement>('#stage-poster')!;
let posterTimer=0;
function showPoster(){
  if(!entry || status.dataset.state==='ready')return;
  if(!poster.hasAttribute('src'))poster.src=entry.poster;
  poster.alt=entry.title+' scene preview';
  poster.hidden=false;
}
const desk = document.querySelector('#desk')!;
const hint = document.querySelector('#hint')!;
let stopped = false;
let request = 0;
let cleanup: (() => void) | undefined;
const stop = () => { stopped = true; cancelAnimationFrame(request); cleanup?.(); cleanup = undefined; };
window.addEventListener('pagehide', event => { if (!event.persisted) stop(); });
function error(reason: unknown) {
  stop();
  clearTimeout(posterTimer);
  loading.hidden = true;
  status.hidden = false;
  status.dataset.state = 'error';
  showPoster();
  desk.querySelectorAll<HTMLButtonElement|HTMLInputElement|HTMLSelectElement>('button,input,select').forEach(control=>control.disabled=true);
  status.value = reason instanceof Error ? reason.message : String(reason);
  console.error(reason);
}
function label(text: string, input: HTMLInputElement | HTMLSelectElement) {
  const wrapper = document.createElement('label');
  wrapper.className = 'control';
  const caption = document.createElement('span');
  caption.textContent = text;
  wrapper.append(caption, input);
  desk.append(wrapper);
  return wrapper;
}
const view: View = {
  canvas, overlay,
  range(text, min, max, initial, step = 0.01) {
    const input = document.createElement('input');
    input.type = 'range';
    input.setAttribute('aria-label', text);
    input.min = String(min); input.max = String(max); input.step = String(step); input.value = String(initial);
    const output = document.createElement('output');
    const update = () => { output.value = input.value; };
    input.addEventListener('input', update);
    label(text, input).append(output);
    update();
    return input;
  },
  choice(text, options) {
    const select = document.createElement('select');
    select.setAttribute('aria-label', text);
    for (const option of options) select.add(new Option(option));
    label(text, select);
    return select;
  },
  button(text, click) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = text;
    button.addEventListener('click', () => click(button));
    desk.append(button);
    return button;
  },
  output() {
    const output = document.createElement('output');
    output.className = 'readout';
    desk.append(output);
    return output;
  },
  hint(message, credit) {
    hint.textContent = message;
    if (credit) {
      const link = document.createElement('a');
      link.href = credit.href;
      link.textContent = credit.text;
      hint.append(' ', link);
    }
  },
  status(message) { status.value = message; },
  progress(label, fraction) {
    loading.hidden = false;
    status.hidden = true;
    loading.querySelector('label')!.textContent = label;
    if (fraction === undefined) progress.removeAttribute('value');
    else progress.value = Math.max(0, Math.min(1, fraction));
  },
  run(draw, dispose) {
    cleanup = dispose;
    if (stopped) { stop(); return; }
    let previous = 0, time = 0;
    const tick = async (now: number) => {
      if (stopped) return;
      try {
        const dt = previous ? Math.min(0.066, (now - previous) * 0.001) : 0;
        time += dt;
        previous = now;
        const ready = await draw(time, dt);
        if (ready !== false) {
          if(status.dataset.state!=='ready'){
            clearTimeout(posterTimer);
            poster.hidden=true;
          }
          loading.hidden = true;
          status.hidden = true;
          status.dataset.state = 'ready';
        }
        if (!stopped) request = requestAnimationFrame(tick);
      } catch (reason) { if (!stopped) error(reason); }
    };
    request = requestAnimationFrame(tick);
  },
};

async function start() {
  if (!entry || (entry.online && import.meta.env.MODE !== 'collection')) {
    title.textContent='Example unavailable';
    throw new Error('Open All examples to choose a scene from the current gallery.');
  }
  document.body.dataset.demo = entry.id;
  title.textContent = entry.title;
  summary.textContent = entry.text;
  document.title = entry.title + ' · Terra';
  const lessons: Record<string,string> = {'parcel-switch':'parcel-lesson','fox-crossing':'fox-lesson'};
  const lesson = lessons[entry.id];
  if (lesson) document.getElementById(lesson)!.hidden = false;
  const source = document.querySelector<HTMLAnchorElement>('#read-source')!;
  source.href = './?source=' + entry.id;
  source.hidden = false;
  const back = document.querySelector<HTMLAnchorElement>('#back-collection')!;
  back.href = './#card-' + entry.id;
  const expand = document.querySelector<HTMLButtonElement>('#expand')!;
  function fullscreen(value: boolean) {
    document.body.classList.toggle('immersive', value);
    expand.textContent = value ? 'Restore' : 'Expand';
    expand.setAttribute('aria-pressed', String(value));
  }
  expand.onclick = () => fullscreen(!document.body.classList.contains('immersive'));
  window.addEventListener('keydown', event => {
    if (event.repeat || event.altKey || event.metaKey || event.ctrlKey) return;
    if (event.key === 'Escape') fullscreen(false);
    else if (event.code === 'KeyF' && !document.body.classList.contains('foundry-benchmark')) expand.click();
  });
  document.querySelector('#category')!.textContent = entry.category;
  posterTimer=window.setTimeout(showPoster,400);
  if (!navigator.gpu) throw new Error('This scene needs WebGPU. Open it in a WebGPU-capable browser with hardware acceleration enabled, or return to the collection above.');
  switch (demo) {
    case 'crowd-clash': return (await import('./crowd-clash.ts')).mountCrowdClash(view);
    case 'lookout': return (await import('./arcade/lookout.ts')).mountLookout(view);
    case 'gi': return (await import('./sponza.ts')).mountSponza(view);
    case 'city':
      if (import.meta.env.MODE === 'collection') return (await import('./city.ts')).mountCity(view);
      throw new Error('City Streaming needs the online collection.');
    case 'fox-crossing': return (await import('./arcade/fox-crossing.ts')).mountFoxCrossing(view);
    case 'parcel-switch': return (await import('./parcel-switch.ts')).mountParcelSwitch(view);
    case 'camera':
    case 'camera-array': return (await import('./cameras.ts')).mountCameras(view, demo === 'camera-array');
    case 'terrain': return (await import('./alpine-inversion.ts')).mountAlpineInversion(view);
    case 'terrain-raycast': return (await import('./terrain.ts')).mountTerrainRaycast(view);
    case 'herd': return (await import('./instances.ts')).mountHerd(view);
    case 'instancing':
    case 'instance-picking': return (await import('./instances.ts')).mountInstances(view, demo === 'instance-picking');
    case 'physical-lights':
    case 'spotlight':
    case 'lens-flare':
    case 'reflections': return (await import('./lighting.ts')).mountLighting(view, demo);
    case 'cloudlift': return (await import('./codevember/cloud-flight.ts')).mountCloudFlight(view);
    case 'frostgarden': return (await import('./codevember/winter-maze.ts')).mountWinterMaze(view);
    case 'canopy-atlas': return (await import('./codevember/canopy-atlas.ts')).mountCanopyAtlas(view);
    case 'million': return (await import('./million/flight.ts')).mountMillion(view);
    case 'kinetic-foundry': return (await import('./simulation-lab/foundry.ts')).mountFoundry(view);
    case 'tidal-cell': return (await import('./simulation-lab/chambers.ts')).mountTidalCell(view);
    case 'chromatic-ribbons': return (await import('./simulation-lab/ribbons.ts')).mountRibbons(view);
    default: throw new Error('Choose a scene from the examples catalog.');
  }
}
void start().catch(error);
