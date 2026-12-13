import { camera, canvasPixels, frame, renderer } from '../common.ts';
import { count, createField } from './field.ts';
import { burstAt, forms, gardenTime, readSpectrum, shapeAt, unit, type Weights } from './score.ts';
import trackUrl from '../../assets/light/neuroglitch-protocol.mp3?url&no-inline';
import fftUrl from '../../assets/light/neuroglitch-fft.bin?url&no-inline';

const scene = document.querySelector<HTMLElement>('#scene')!;
const canvas = document.querySelector<HTMLCanvasElement>('#field')!;
const status = document.querySelector<HTMLElement>('#status')!;
const audio = document.querySelector<HTMLAudioElement>('#audio')!;
const play = document.querySelector<HTMLButtonElement>('#play')!;
const volume = document.querySelector<HTMLButtonElement>('#volume')!;
const seek = document.querySelector<HTMLInputElement>('#seek')!;
const clock = document.querySelector<HTMLElement>('#clock')!;
const notice = document.querySelector<HTMLElement>('#notice')!;
const clean = document.querySelector<HTMLButtonElement>('#clean')!;
const restore = document.querySelector<HTMLButtonElement>('#restore')!;
const choices = [...document.querySelectorAll<HTMLButtonElement>('[data-form]')];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let activeChoice = -1;
const controller = new AbortController();
const { signal } = controller;

function format(t: number) {
  return Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
}

function failure(error: unknown) {
  if (signal.aborted) return;
  status.hidden = false;
  status.dataset.state = 'error';
  status.querySelector('p')!.textContent = error instanceof Error ? error.message : String(error);
  console.error(error);
}

async function start() {
  const render = await renderer(canvas, {
    hdrBloom: { threshold: .42, knee: .26, intensity: .58, radius: 4 },
  });
  let field: Awaited<ReturnType<typeof createField>> | undefined;
  let handle = 0;
  let dirty = true;
  let initialized = false;

  async function close() {
    if (signal.aborted) return;
    controller.abort();
    cancelAnimationFrame(handle);
    audio.pause();
    audio.removeAttribute('src');
    audio.load();
    await field?.draw.dispose();
    await render.dispose();
  }
  window.addEventListener('pagehide', event => {
    if (!event.persisted) void close();
    else audio.pause();
  }, { signal });
  try {
    const response = await fetch(fftUrl, { signal });
    if (!response.ok) throw Error('Could not load the frequency data.');
    const bytes = new Uint8Array(await response.arrayBuffer());
    const score = readSpectrum(bytes);
    const grains = await createField(render.device, score.strands);
    const still = new Float32Array(16);
    if (signal.aborted) { await grains.draw.dispose(); return; }
    field = grains;
    scene.dataset.particles = String(count);
    seek.max = String(score.duration);
    document.querySelector('#duration')!.textContent = format(score.duration);
    const stops = document.querySelectorAll('#progress stop');
    const path = Array.from({ length: 225 }, (_, index) => {
      const [low, mid, air] = score.at(index * score.duration / 225);
      const h = Math.round(2 + 20 * (.36 * low + .41 * mid + .23 * air));
      return 'M' + (2 + 4 * index) + ' ' + (24 - h) + 'v' + (2 * h);
    });
    document.querySelector('#wave path')!.setAttribute('d', path.join(''));

    let selected = -1;
    let weights: Weights = shapeAt(0, selected);
    let from = weights;
    let transition = -Infinity;
    let yaw = 0, tilt = 0, distance = 10.1;
    let drag: { id: number; x: number; y: number } | undefined;
    // A shared cue opens on its exact frame. Keep audio unloaded until Play.
    const cue = Number(new URLSearchParams(location.search).get('t'));
    let offset = cue > 0 && cue < score.duration ? cue : 0;
    audio.volume = .65;
    const invalidate = () => { dirty = true; };
    const position = () => audio.readyState >= 1 ? audio.currentTime : offset;
    const setClean = (on: boolean) => {
      scene.classList.toggle('clean', on);
      restore.hidden = !on;
      (on ? restore : clean).focus({ preventScroll: true });
    };
    function playerState() {
      const active = !audio.paused && !audio.ended;
      play.setAttribute('aria-label', active ? 'Pause' : audio.ended ? 'Replay' : 'Play');
      play.classList.toggle('playing', active);
      invalidate();
    }
    function playbackError() {
      notice.textContent = 'Track unavailable. Press play to retry or scrub the silent spectrum.';
      notice.hidden = false;
      offset = position();
      audio.removeAttribute('src');
      playerState();
    }
    function toggle() {
      if (!audio.paused) { audio.pause(); return; }
      if (audio.ended || position() >= score.duration - .01) {
        offset = 0;
        if (audio.readyState) audio.currentTime = 0;
      }
      if (!audio.hasAttribute('src')) audio.src = trackUrl;
      notice.hidden = true;
      void audio.play().catch(error => {
        if (!signal.aborted && error.name !== 'AbortError') playbackError();
      });
      invalidate();
    }
    audio.addEventListener('loadedmetadata', () => {
      if (offset > 0) audio.currentTime = offset;
      invalidate();
    }, { signal });
    for (const type of ['play', 'pause', 'seeked', 'ended']) audio.addEventListener(type, playerState, { signal });
    audio.addEventListener('error', () => { if (audio.hasAttribute('src')) playbackError(); }, { signal });
    play.addEventListener('click', toggle, { signal });
    volume.addEventListener('click', () => {
      audio.muted = !audio.muted;
      volume.classList.toggle('muted', audio.muted);
      volume.setAttribute('aria-label', audio.muted ? 'Unmute' : 'Mute');
    }, { signal });
    seek.addEventListener('input', () => {
      offset = seek.valueAsNumber;
      if (audio.readyState >= 1) audio.currentTime = offset;
      invalidate();
    }, { signal });
    clean.addEventListener('click', () => setClean(true), { signal });
    restore.addEventListener('click', () => setClean(false), { signal });
    for (const button of choices) button.addEventListener('click', () => {
      selected = Number(button.dataset.form);
      from = weights;
      transition = performance.now();
      for (const option of choices) option.setAttribute('aria-pressed', String(option === button));
      invalidate();
    }, { signal });
    canvas.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0) return;
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    }, { signal });
    canvas.addEventListener('lostpointercapture', () => { drag = undefined; }, { signal });
    canvas.addEventListener('pointermove', event => {
      if (drag?.id !== event.pointerId) return;
      yaw -= (event.clientX - drag.x) * .006;
      tilt = Math.max(-1.3, Math.min(1.3, tilt + (event.clientY - drag.y) * .006));
      drag.x = event.clientX;
      drag.y = event.clientY;
      invalidate();
    }, { signal });
    canvas.addEventListener('wheel', event => {
      event.preventDefault();
      distance = Math.max(6, Math.min(19, distance * Math.exp(Math.sign(event.deltaY) * .08)));
      invalidate();
    }, { signal, passive: false });
    canvas.addEventListener('dblclick', () => { yaw = tilt = 0; distance = 10.1; invalidate(); }, { signal });
    window.addEventListener('keydown', event => {
      if (event.defaultPrevented || event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.code === 'Space' && !(event.target instanceof HTMLButtonElement)) {
        event.preventDefault();
        toggle();
      }
      if (event.code === 'KeyH') setClean(restore.hidden);
      if (event.key === 'Escape' && !restore.hidden) setClean(false);
    }, { signal });
    window.addEventListener('resize', invalidate, { signal });
    reduced.addEventListener('change', invalidate, { signal });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) audio.pause();
      invalidate();
    }, { signal });

    async function tick(now: number) {
      if (signal.aborted) return;
      try {
        if (dirty || !audio.paused) {
          dirty = false;
          const [width, height] = canvasPixels(canvas, 1);
          if (!initialized || width !== canvas.width || height !== canvas.height) {
            canvas.width = width;
            canvas.height = height;
            await render.prepareHdrTarget();
            if (signal.aborted) return;
          }
          const seconds = position();
          const levels = score.at(seconds);
          const target = shapeAt(seconds, selected);
          const t = reduced.matches ? 1 : unit((now - transition) / 1750);
          const ease = t * t * (3 - 2 * t);
          weights = target.map((v, i) => from[i]! + (v - from[i]!) * ease) as Weights;
          if (t < 1) invalidate();
          const motion = reduced.matches ? 0 : seconds * .71;
          const heading = yaw + .23 * Math.sin(motion * .24);
          const pitch = tilt + .11 * Math.sin(motion * .29);
          const aspect = width / height;
          const range = distance * Math.max(1, (1.13 + .24 * weights[1] + .10 * weights[3] + .19 * weights[4] + .23 * weights[5] + .06 * weights[6]) / aspect);
          const horizontal = range * Math.cos(pitch);
          const pose = camera([horizontal * Math.sin(heading), range * Math.sin(pitch),
            horizontal * Math.cos(heading)], [0, 0, 0], aspect, .84);
          grains.synthesize(pose.clip, width, height, seconds, levels, weights, motion,
            reduced.matches ? still : score.fronts(seconds),
            reduced.matches || selected >= 0 ? -1 : burstAt(seconds), gardenTime(seconds, selected));
          render.render(frame(pose, [0, 0, 0]), { terrain: grains.draw });
          const elapsed = position();
          clock.textContent = format(elapsed);
          seek.value = String(elapsed);
          const fraction = String(unit(elapsed / score.duration));
          for (const stop of stops) stop.setAttribute('offset', fraction);
          seek.setAttribute('aria-valuetext', format(elapsed) + ' of ' + format(score.duration));
          scene.dataset.time = elapsed.toFixed(3);
          const current = weights.indexOf(Math.max(...weights));
          scene.dataset.shape = forms[current]!;
          const chapter = selected < 0 ? current : -1;
          if (chapter !== activeChoice) {
            activeChoice = chapter;
            for (const button of choices) {
              const active = chapter >= 0 && Number(button.dataset.form) === chapter;
              button.setAttribute('aria-current', String(active));
            }
          }
          scene.dataset.levels = levels.map(x => x.toFixed(3)).join(',');
          if (!initialized) {
            initialized = true;
            status.hidden = true;
            status.dataset.state = 'ready';
            play.disabled = false;
          }
        }
        handle = requestAnimationFrame(tick);
      } catch (error) { failure(error); await close(); }
    }
    handle = requestAnimationFrame(tick);
  } catch (error) { failure(error); await close(); }
}
void start().catch(failure);
