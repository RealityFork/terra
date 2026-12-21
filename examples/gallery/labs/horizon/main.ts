import { camera, frame, renderer } from '../common.ts';
import { createLens } from './lens.ts';

const scene = document.querySelector<HTMLElement>('#scene')!;
const canvas = document.querySelector('canvas')!;
const status = document.querySelector<HTMLElement>('#status')!;
const play = document.querySelector<HTMLButtonElement>('#play')!;
const seek = document.querySelector<HTMLInputElement>('#seek')!;
const clock = document.querySelector<HTMLOutputElement>('#clock')!;
const fullscreen = document.querySelector<HTMLButtonElement>('#full')!;
const controls = document.querySelector<HTMLElement>('#controls')!;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const controller = new AbortController();
const { signal } = controller;
const params = new URLSearchParams(location.search);
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(x, lo));
const duration = 12;

function fail(error: unknown) {
  if (signal.aborted) return;
  const poster = document.querySelector<HTMLImageElement>('#stage-poster')!;
  poster.src = './previews/horizon.webp';
  poster.hidden = false;
  status.hidden = false;
  status.dataset.state = 'error';
  status.querySelector('p')!.textContent = 'Could not render the WebGPU scene. ' + (error instanceof Error ? error.message : String(error));
  console.error(error);
}

async function start() {
  // Resolve the glow analytically so the HDR path can use a full UHD canvas.
  const render = await renderer(canvas);
  let lens: Awaited<ReturnType<typeof createLens>> | undefined;
  let handle = 0, timer = 0, previous = -1;
  let dirty = true, initialized = false;
  let elapsed = clamp(Number(params.get('t')) || 0, 0, duration);
  let playing = !reduced.matches && !params.has('t');
  let locked = params.has('clean');
  let roll = 0, tilt = 0, zoom = 1;
  let drag: { id: number; x: number; y: number } | undefined;

  async function close() {
    if (signal.aborted) return;
    controller.abort();
    cancelAnimationFrame(handle);
    clearTimeout(timer);
    await lens?.draw.dispose();
    await render.dispose();
  }
  window.addEventListener('pagehide', e => {
    if (!e.persisted) void close();
    else previous = -1;
  }, { signal });

  function show() {
    clearTimeout(timer);
    scene.classList.toggle('clean', locked);
    if (!locked && playing) timer = window.setTimeout(() => {
      if (!controls.matches(':hover') && !drag) scene.classList.add('clean');
    }, 1900);
  }
  function playback(on: boolean) {
    previous = -1;
    playing = on;
    play.setAttribute('aria-label', playing ? 'Pause' : 'Resume');
    show();
  }
  function reset() {
    zoom = 1;
    tilt = roll = 0;
    dirty = true;
  }
  function restart() {
    reset();
    elapsed = 0;
    playback(playing);
  }
  function scrub(t: number) {
    elapsed = clamp(t, 0, duration);
    dirty = true;
    playback(false);
  }
  function expand() {
    if (!document.fullscreenEnabled) return;
    const change = document.fullscreenElement ? document.exitFullscreen() : scene.requestFullscreen();
    void change.catch(() => { fullscreen.hidden = true; });
  }
  fullscreen.hidden = !document.fullscreenEnabled;
  fullscreen.addEventListener('click', expand, { signal });
  document.addEventListener('fullscreenchange', () => {
    fullscreen.setAttribute('aria-label', document.fullscreenElement ? 'Exit fullscreen' : 'Fullscreen');
    dirty = true;
  }, { signal });
  play.addEventListener('click', () => playback(!playing), { signal });
  seek.addEventListener('input', () => scrub(seek.valueAsNumber), { signal });
  document.querySelector('#reset')!.addEventListener('click', restart, { signal });
  scene.addEventListener('pointermove', show, { signal });
  scene.addEventListener('pointerdown', show, { signal });
  controls.addEventListener('focusin', () => { locked = false; show(); }, { signal });
  window.addEventListener('keydown', e => {
    if (e.key === 'Tab') { locked = false; show(); }
  }, { signal });
  controls.addEventListener('pointerleave', show, { signal });
  canvas.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button !== 0) return;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
  }, { signal });
  canvas.addEventListener('pointermove', e => {
    if (drag?.id !== e.pointerId) return;
    roll += (e.clientX - drag.x) * .004;
    tilt = clamp(tilt + (e.clientY - drag.y)*.005, -.52, 1.1);
    drag.x = e.clientX;
    drag.y = e.clientY;
    dirty = true;
  }, { signal });
  canvas.addEventListener('lostpointercapture', () => { drag = undefined; show(); }, { signal });
  canvas.addEventListener('dblclick', reset, { signal });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    zoom = clamp(zoom * Math.exp(-.001 * clamp(e.deltaY,-150,150)), .65, 2.4);
    dirty = true;
  }, { signal, passive: false });
  window.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return;
    if (e.code === 'Space' && !(e.target instanceof HTMLButtonElement)) {
      e.preventDefault();
      if (!e.repeat) playback(!playing);
    }
    if (e.code === 'KeyR') restart();
    if (e.code === 'KeyF' && !e.repeat && !window.frameElement) expand();
    if (e.code === 'KeyH' && !e.repeat) { locked = !scene.classList.contains('clean'); show(); }
    if (e.code === 'Escape') { locked = false; show(); }
    if ((e.code === 'ArrowLeft' || e.code === 'ArrowRight') && e.target !== seek) {
      e.preventDefault();
      scrub(seek.valueAsNumber + (e.code === 'ArrowLeft' ? -1 : 1) / 60);
    }
  }, { signal });
  reduced.addEventListener('change', () => { if (reduced.matches) playback(false); }, { signal });
  document.addEventListener('visibilitychange', () => { previous = -1; dirty = true; }, { signal });
  window.addEventListener('resize', () => { dirty = true; }, { signal });

  try {
    const field = await createLens(render.device);
    if (signal.aborted) { await field.draw.dispose(); return; }
    lens = field;
    playback(playing);
    async function tick(now: number) {
      if (signal.aborted) return;
      try {
        if ((dirty || playing) && !document.hidden) {
          dirty = false;
          const limit = render.device.limits.maxTextureDimension2D;
          const ratio = Math.min(devicePixelRatio, limit / Math.max(1, canvas.clientWidth, canvas.clientHeight),
            Math.sqrt(3840 * 2160 / Math.max(1, canvas.clientWidth * canvas.clientHeight)));
          const width = Math.max(1, Math.floor(canvas.clientWidth * ratio));
          const height = Math.max(1, Math.floor(canvas.clientHeight * ratio));
          if (!initialized || width !== canvas.width || height !== canvas.height) {
            canvas.width = width;
            canvas.height = height;
            await render.prepareHdrTarget();
            if (signal.aborted) return;
            previous = -1;
          }
          if (playing && previous >= 0) elapsed += Math.max(0, now - previous) / 1000;
          previous = now;
          // Reverse the travel after the 12s push-in. Keep the plasma moving forward.
          const seconds = duration - Math.abs(elapsed % (duration * 2) - duration);
          const approach = seconds / duration;
          const pose = camera([0, 0, 4.1 - approach*.4], [0, 0, 0], width/height, .84);
          field.update(width, height, elapsed, approach, .267 + .005*approach + roll, tilt, zoom);
          render.render(frame(pose, [0,0,0]), { terrain: field.draw });
          clock.value = seconds.toFixed(1).padStart(4,'0');
          seek.value = String(seconds);
          seek.style.setProperty('--progress', (approach * 100).toFixed(2) + '%');
          scene.dataset.time = seconds.toFixed(3);
          if (!initialized) {
            initialized = true;
            status.dataset.state = 'ready';
            status.hidden = true;
          }
        }
        handle = requestAnimationFrame(tick);
      } catch (error) { fail(error); await close(); }
    }
    handle = requestAnimationFrame(tick);
  } catch (error) { fail(error); await close(); }
}
void start().catch(fail);
