import type { play } from './player';
import type { SceneAction } from './stage';
import { openExhibit, sceneNavigation } from './navigation';
import { buildCards, preview, library, featured, type Card } from './cards';
import { sourceViewer } from './source';
import { sceneFinder } from './finder';

const el = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
if (import.meta.env.TERRA_SITE) {
  const brand = el('.brand');
  const home = document.createElement('a');
  home.className = brand.className;
  home.href = '../';
  home.setAttribute('aria-label', 'Terra home');
  home.append(...brand.childNodes);
  brand.replaceWith(home);
}
const player = el<HTMLDialogElement>('#player');
const files = el<HTMLDialogElement>('#files');
const showCode = sourceViewer(files);
const finder = el<HTMLDialogElement>('#finder');
const about = el<HTMLDialogElement>('#about');
const action = el<HTMLButtonElement>('#action');
const notice = el('#notice');
const canvas = el<HTMLCanvasElement>('canvas');
const still = el<HTMLImageElement>('#still');
const message = el('#message');
const retry = el('#retry');
const toggle = el<HTMLButtonElement>('#toggle');
const quickToggle = el<HTMLButtonElement>('#quick-toggle');
const expand = el<HTMLButtonElement>('#expand');
const reset = el<HTMLButtonElement>('#reset');
const stats = el<HTMLButtonElement>('#stats');
const metrics = el('#metrics');
const tools = el('#tools');
const local = el<HTMLInputElement>('#local');
const openFile = el<HTMLButtonElement>('#open-local');
const restore = el('#restore');
const note = el('#file-state');
const tune = el('#tune');
const slider = el<HTMLInputElement>('#tune input');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let selected: Card | undefined;
let exhibit: HTMLIFrameElement | undefined;
let version = 0, paused = false;
let active: Awaited<ReturnType<typeof play>> | undefined;
let transition = Promise.resolve();
let preparation: AbortController | undefined;

preview(el('#hero'), featured.id);
el('#title').textContent = featured.title;
el<HTMLAnchorElement>('.feature .primary').href = '#' + featured.id;
const scope = buildCards(el('.cards'), el('#filters'), showCode);
const navigation = sceneNavigation(scope, entry => navigate('#' + entry.id));
const suspended = () => paused || files.open || finder.open;
const showSearch = sceneFinder(finder, entry => {
  if (location.hash === '#' + entry.id) return;
  navigate('#' + entry.id);
});
function search() {
  if (document.activeElement === document.body) el('#search').focus({ preventScroll: true });
  active?.pause(true);
  showSearch(selected);
}
files.onclose = finder.onclose = () => active?.pause(suspended());
el('#search').onclick = el('#switch').onclick = search;
let toastTimer = 0;
el('#share').onclick = async () => {
  const ticket = version;
  let result = 'Link copied';
  try {
    await navigator.clipboard.writeText(location.href);
  } catch {
    result = 'Copy the address from your browser';
  }
  if (version !== ticket) return;
  notice.textContent = result;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => { notice.textContent = ''; }, 2300);
};
el('#source').onclick = () => showCode(featured);
el('#scene-code').onclick = () => {
  active?.pause(true);
  if (selected) showCode(selected);
};
el('#info').onclick = () => about.showModal();
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-close]')) {
  button.onclick = () => button.closest('dialog')!.close();
}

function resetStats() {
  metrics.textContent = paused ? 'Paused' : 'Sampling 30 frames…';
}
function setPaused(value: boolean) {
  paused = value;
  quickToggle.textContent = toggle.textContent = paused ? 'Play' : 'Pause';
  active?.pause(suspended());
  resetStats();
}
toggle.onclick = quickToggle.onclick = () => setPaused(!paused);

// Keep the running scene mounted. A resize is enough to reframe it and preserve input and audio.
function setExpanded(value: boolean) {
  player.classList.toggle('expanded', value);
  exhibit?.contentDocument?.body.classList.toggle('immersive', value);
  quickToggle.hidden = !value || toggle.disabled;
  const label = value ? 'Restore controls' : 'Expand scene';
  expand.title = label + (value ? ' (Esc)' : ' (F)');
  expand.setAttribute('aria-label', label);
  expand.querySelector('use')!.setAttribute('href', value ? '#shrink' : '#grow');
}

expand.onclick = () => {
  const opening = !player.classList.contains('expanded');
  setExpanded(opening);
  if (opening && active) canvas.focus({ preventScroll: true });
  else if (opening && exhibit) exhibit.focus({ preventScroll: true });
  else expand.focus({ preventScroll: true });
};
reset.onclick = () => {
  active?.reset();
  if (active?.control) {
    slider.value = String(active.control.initial);
    slider.dispatchEvent(new Event('input'));
  }
  resetStats();
};
retry.onclick = () => route();
stats.onclick = () => {
  metrics.hidden = !metrics.hidden;
  stats.setAttribute('aria-pressed', String(!metrics.hidden));
  active?.measure(!metrics.hidden);
  resetStats();
};
slider.oninput = () => {
  active?.adjust(slider.valueAsNumber);
  el('#tune output').textContent = slider.value + '%';
};

function updateAction(state: SceneAction) {
  if (action.textContent !== state.label) action.textContent = state.label;
  if (action.disabled !== state.disabled) action.disabled = state.disabled;
  if (note.textContent !== state.status) note.textContent = state.status;
}
action.onclick = () => {
  if (!active?.action) return;
  if (document.activeElement === action) slider.focus({ preventScroll: true });
  active.action.run();
  updateAction(active.action);
  setPaused(false);
};

function configureTools() {
  const input = selected && 'input' in selected ? selected.input : undefined;
  const control = active?.control;
  tools.hidden = !input && !control && !active?.action;
  action.hidden = !active?.action;
  if (active?.action) updateAction(active.action);
  tune.hidden = !control;
  if (control) {
    el('#tune span').textContent = control.label;
    slider.value = String(control.initial);
    el('#tune output').textContent = slider.value + '%';
  }
  openFile.hidden = !input;
  if (input) {
    const model = input === 'model';
    openFile.textContent = model ? 'Open GLB' : 'Open music';
    local.accept = model ? '.glb' : 'audio/*';
    if (!note.textContent) note.textContent = model ? 'Self-contained GLB · Read locally' : 'Demo signal · Choose a local track';
  }
}

openFile.onclick = () => local.click();
local.onchange = () => {
  const file = local.files?.[0];
  local.value = '';
  if (!file || !active || !selected || !('input' in selected)) return;
  if (selected.input === 'model') {
    route(file);
  } else if (selected.input === 'audio') {
    setPaused(false);
    restore.hidden = false;
    note.textContent = file.name;
    active.setTrack(file);
  }
};
restore.onclick = () => route();

function route(model?: File) {
  const ticket = ++version;
  preparation?.abort();
  preparation = new AbortController();
  const { signal } = preparation;
  const entry = library.find(scene => scene.id === location.hash.slice(1));
  const last = selected;
  selected = entry;
  exhibit?.remove();
  exhibit = undefined;
  player.classList.toggle('exhibit', !!entry && 'page' in entry);
  files.close();
  finder.close();
  about.close();
  notice.textContent = '';
  setExpanded(false);
  toggle.disabled = reset.disabled = stats.disabled = true;
  canvas.style.visibility = 'hidden';
  still.hidden = false;
  tools.hidden = restore.hidden = retry.hidden = metrics.hidden = true;
  note.textContent = '';
  const old = active;
  active = undefined;
  if (entry) {
    navigation.update(entry);
    preview(still, entry.id);
    message.textContent = 'Preparing scene…';
    setPaused(reducedMotion.matches);
    if (!player.open) player.showModal();
  } else if (player.open) {
    player.close();
    if (document.activeElement === document.body && last) {
      const trigger = Array.from(document.querySelectorAll<HTMLElement>('main a[href="#' + last.id + '"]'))
        .find(link => link.offsetWidth);
      if (trigger) trigger.focus();
      else el('#search').focus({ preventScroll: true });
    }
  }
  document.title = (entry ? entry.title : 'Demo gallery') + ' · Terra';
  function failed(error: unknown) {
    if (ticket !== version) return;
    console.error(error);
    message.textContent = 'Could not render this scene. Check WebGPU support or open the source.';
    canvas.style.visibility = 'hidden';
    still.hidden = false;
    retry.hidden = false;
    setExpanded(false);
    tools.hidden = metrics.hidden = toggle.disabled = reset.disabled = stats.disabled = true;
  }

  // Serialise device teardown and mounting, including rapid history navigation.
  transition = transition.then(async () => {
    await old?.dispose();
    if (ticket !== version || !entry) return;
    if ('page' in entry) {
      message.textContent = '';
      exhibit = openExhibit(el('#player .stage'), entry, shortcut, escapePlayer, closePlayer);
      return;
    }
    if (!navigator.gpu) {
      message.textContent = 'Preview only. Live scenes require WebGPU on HTTPS or localhost.';
      return;
    }
    const [{ play }, { createScene }] = await Promise.all([import('./player'), entry.load()]);
    if (ticket !== version) return;
    const start = async (bytes?: ArrayBuffer) => {
      const scene = await createScene(signal);
      if (signal.aborted) {
        scene.dispose?.();
        throw signal.reason;
      }
      return play(canvas, scene, {
        model: bytes, paused: suspended(), onError: failed,
        onAim(value) {
          if (ticket !== version) return;
          slider.valueAsNumber = value;
          slider.dispatchEvent(new Event('input'));
          action.click();
        },
        onAction(state) {
          if (ticket === version) updateAction(state);
        },
        onAudioError(text) {
          if (ticket === version) note.textContent = text;
        },
        onStats(report, diagnostics) {
          if (ticket !== version || metrics.hidden || paused) return;
          const frame = report.frameIntervalMs!;
          metrics.textContent = [
            report.fps!.toFixed(1) + ' FPS',
            'Frame ' + frame.mean.toFixed(2) + ' ms',
            'P95   ' + frame.p95.toFixed(2) + ' ms',
            'CPU   ' + report.cpuWorkMs!.mean.toFixed(2) + ' ms',
            ...(diagnostics ? [
              diagnostics.colorDrawCalls + ' color draws',
              diagnostics.sourceTriangleInstances.toLocaleString('en-US') + ' source tris',
              ...(diagnostics.mixedFrustumCulling ? ['GPU frustum culling'] : []),
            ] : []),
          ].join('\n');
        },
      });
    };
    let instance: Awaited<ReturnType<typeof play>>;
    if (model) {
      try {
        const bytes = await model.arrayBuffer();
        if (ticket !== version) return;
        instance = await start(bytes);
        if (ticket === version) {
          note.textContent = model.name;
          restore.hidden = false;
        }
      } catch {
        if (ticket !== version) return;
        note.textContent = 'Could not open this model. Try a self-contained, uncompressed GLB.';
        instance = await start();
      }
    } else {
      instance = await start();
    }
    if (ticket !== version) return instance.dispose();
    active = instance;
    quickToggle.hidden = !player.classList.contains('expanded');
    active.pause(suspended());
    metrics.hidden = stats.getAttribute('aria-pressed') !== 'true';
    active.measure(!metrics.hidden);
    configureTools();
    canvas.style.visibility = 'visible';
    still.hidden = true;
    message.textContent = '';
    toggle.disabled = reset.disabled = stats.disabled = false;
  }).catch(failed);
}

// Nested demos can add their own history entries. Return to the exact
// top-level entry that opened the player when the browser exposes its key.
const browserHistory = (window as Window & { navigation?: {
  currentEntry?: { key: string };
  traverseTo(key: string): { finished: Promise<unknown> };
} }).navigation;
function navigate(hash: string) {
  const depth = player.open ? history.state?.galleryDepth : 0;
  const galleryKey = player.open ? history.state?.galleryKey : browserHistory?.currentEntry?.key;
  history.pushState({ galleryKey, galleryDepth: depth == null ? null : depth + 1 }, '', hash);
  route();
}
function returnToCatalog() {
  if (!player.open) return;
  history.pushState(null, '', location.pathname + location.search);
  route();
}
function closePlayer() {
  const { galleryKey, galleryDepth } = history.state ?? {};
  if (galleryKey && browserHistory) {
    void browserHistory.traverseTo(galleryKey).finished.catch(returnToCatalog);
  } else if (galleryDepth > 0 && galleryDepth < history.length && !exhibit) {
    history.go(-galleryDepth);
  } else {
    returnToCatalog();
  }
}
el('main').addEventListener('click', event => {
  const link = event.target instanceof Element ? event.target.closest('a') : null;
  if (!link || !link.getAttribute('href')?.startsWith('#') || event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  navigate(link.hash);
});
el('#back').onclick = closePlayer;
function escapePlayer() {
  if (player.classList.contains('expanded')) expand.click();
  else closePlayer();
}
player.oncancel = event => {
  event.preventDefault();
  escapePlayer();
};
function shortcut(event: KeyboardEvent) {
  const target = event.target as HTMLElement | null;
  if (target?.matches?.('input:not([type=range]), textarea, select, [contenteditable=true]')) return;
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat || files.open || finder.open || about.open) return;
  if (event.key === '/') search();
  else if (player.open && event.code === 'KeyF') expand.click();
  else if (player.open && event.code === 'BracketLeft') navigation.step(-1);
  else if (player.open && event.code === 'BracketRight') navigation.step(1);
  else if (active?.action && event.code === 'Space' && (event.target === canvas || event.target === slider)) action.click();
  else if (active && event.code === 'Space' && event.target === canvas) setPaused(!paused);
  else return;
  event.preventDefault();
}
window.addEventListener('keydown', shortcut);
window.addEventListener('hashchange', () => route());
route();
const requested = new URLSearchParams(location.search).get('source');
const sample = library.find(entry => entry.id === requested);
if (sample && !location.hash) {
  const isFeatured = sample === featured;
  history.replaceState(null, '', location.pathname + (isFeatured ? '' : '#card-' + sample.id));
  const trigger = isFeatured ? el('#source') : el('#card-' + sample.id + ' button');
  trigger.focus();
  showCode(sample);
}
