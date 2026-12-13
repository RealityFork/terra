import type { play } from '../gallery/player';
import type { GalleryEntry } from '../gallery/catalog';
import { enableCopy } from './copy';
import spiral from '../gallery/previews/spiral.jpg';
import caldera from '../gallery/previews/caldera.jpg';

const el = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const cover = el<HTMLImageElement>('#cover');
const art = el<HTMLAnchorElement>('#play');
const scene = el<HTMLAnchorElement>('#scene');
const source = el<HTMLAnchorElement>('#source');
const picker = el<HTMLSelectElement>('#example');
const prompt = el('#prompt');
const figure = el('figure');
const surface = el('#surface');
const toggle = el<HTMLButtonElement>('#toggle');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
type Slide = Pick<GalleryEntry, 'id' | 'load'> & { name: string; alt: string; image: string; task: string };
const slides: Slide[] = [
  { id: 'solar', name: 'Solar Knot', alt: cover.alt, image: cover.src, task: prompt.textContent!,
    load: () => import('../gallery/solar') },
  { id: 'spiral', name: 'Spiral Atlas', alt: 'Spiral arms of a galaxy with a golden core', image: spiral,
    task: 'Read AGENTS.md. Add a top-down camera preset to Spiral Atlas. Pause the flight, switch views and verify that the stars stay aligned with the dust.',
    load: () => import('../gallery/spiral') },
  { id: 'caldera', name: 'Caldera', alt: 'A glowing volcanic crater at dusk', image: caldera,
    task: 'Read AGENTS.md. Give Caldera a night mode. Keep the lava bright and the ridges visible. Compare both modes from the same camera position.',
    load: () => import('../gallery/caldera') },
];

let index = 0;
let visible = false;
let paused = motion.matches;
let active: Awaited<ReturnType<typeof play>> | undefined;
let pending: AbortController | undefined;
let transition = Promise.resolve();

function sync() {
  const running = !!active && visible && !paused;
  active?.pause(!running);
  figure.classList.toggle('ready', !!active);
  figure.classList.toggle('running', running);
  toggle.hidden = el('#hint').hidden = !active;
  toggle.setAttribute('aria-label', paused ? 'Play animation' : 'Pause animation');
  toggle.querySelector('use')!.setAttribute('href', paused ? '#run' : '#pause');
  el('#state').textContent = active ? (running ? 'Live' : 'Paused') : 'Preview';
}

// A fresh canvas for each device prevents a retiring scene from clearing the next one.
function retire() {
  pending?.abort();
  pending = undefined;
  const previous = active;
  active = undefined;
  sync();
  if (previous) transition = transition.then(() => previous.dispose()).catch(() => {});
  surface.replaceChildren();
}

function mount() {
  if (!visible || !navigator.gpu || pending || active) return;
  const slide = slides[index];
  pending = new AbortController();
  const { signal } = pending;
  const failed = () => {
    if (!signal.aborted) retire();
  };
  transition = transition.then(async () => {
    if (signal.aborted) return;
    const [{ play }, module] = await Promise.all([import('../gallery/player'), slide.load()]);
    if (signal.aborted) return;
    const model = await module.createScene(signal);
    if (signal.aborted) {
      model.dispose?.();
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', slide.name + '. Drag or use arrow keys to orbit.');
    // Allow normal page scrolling until the user focuses the interactive scene.
    canvas.addEventListener('wheel', event => {
      if (document.activeElement !== canvas) event.stopImmediatePropagation();
    }, { passive: true, signal });
    surface.append(canvas);
    const player = await play(canvas, model, {
      paused: paused || !visible, onError: failed,
      onAction() {}, onAim() {}, onAudioError() {}, onStats() {},
    });
    if (signal.aborted) return player.dispose();
    active = player;
    sync();
  }).catch(failed);
}

function show(next: number) {
  retire();
  index = (next + slides.length) % slides.length;
  const slide = slides[index];
  figure.dataset.scene = slide.id;
  cover.src = slide.image;
  cover.alt = slide.alt;
  scene.href = art.href = './gallery/#' + slide.id;
  el('#name').textContent = slide.name;
  el('#counter').textContent = '0' + (index + 1) + ' / 0' + slides.length;
  picker.value = slide.id;
  prompt.textContent = slide.task;
  source.href = './gallery/?source=' + slide.id;
  mount();
}

el('#prev').onclick = () => show(index - 1);
el('#next').onclick = () => show(index + 1);
picker.onchange = () => show(picker.selectedIndex);
toggle.onclick = () => { paused = !paused; sync(); };
motion.onchange = () => { paused = motion.matches; sync(); };
const observer = new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  sync();
  mount();
});
observer.observe(figure);
window.addEventListener('pagehide', () => { observer.disconnect(); retire(); });
window.addEventListener('pageshow', event => { if (event.persisted) observer.observe(figure); });
enableCopy();
