import { profiles } from './reference/scenePlayback.js';
import scoreUrl from '../../assets/light/neuroglitch-protocol.json?url&no-inline';
import trackUrl from '../../assets/light/neuroglitch-protocol.mp3?url&no-inline';
import { exposeMusicClock } from './music-channel.ts';
import type { MusicScore } from './music-score.ts';

const scene = document.querySelector<HTMLIFrameElement>('#light-scene')!;
const audio = document.querySelector<HTMLAudioElement>('#audio')!;
const interactive = document.querySelector<HTMLButtonElement>('#interactive')!;
const soundtrack = document.querySelector<HTMLButtonElement>('#soundtrack')!;
const status = document.querySelector<HTMLOutputElement>('#status')!;
const credit = document.querySelector<HTMLElement>('#track')!;
const caption = document.querySelector<HTMLElement>('#light-caption')!;
const quality=document.querySelector<HTMLSelectElement>('#quality')!;
for(const [name,{dust,cubes}] of Object.entries(profiles)){
  quality.add(new Option((dust+cubes).toLocaleString('en-US'),name));
}
const initialQuality=new URL(location.href).searchParams.get('q')??'high';
quality.value=Object.hasOwn(profiles,initialQuality)?initialQuality:'high';
let playOnReady=false;
quality.addEventListener('change',()=>{
  const url=new URL(location.href);
  if(quality.value==='high')url.searchParams.delete('q');else url.searchParams.set('q',quality.value);
  history.replaceState(null,'',url);
  if(expected){
    playOnReady=mode && (!audio.paused || playOnReady);
    audio.pause();
    navigate(mode);
  }
});
let request = 0;
let revision = 0;
let mode = false;
let expected = '';
let soundtrackRequested = false;
let score: MusicScore | undefined;
audio.volume = 0.65;
audio.addEventListener('seeking', () => { revision++; });

function show(message: string, error = false) {
  status.hidden = false;
  status.value = message;
  status.dataset.state = error ? 'error' : 'loading';
}

function navigate(music: boolean) {
  if (!navigator.gpu) {
    show('This scene needs a browser with WebGPU and hardware acceleration.', true);
    return;
  }
  scene.hidden = false;
  mode = music;
  interactive.setAttribute('aria-pressed', String(!music));
  soundtrack.setAttribute('aria-pressed', String(music));
  soundtrack.textContent = music ? 'Soundtrack mode' : 'Play soundtrack';
  audio.hidden = credit.hidden = !music;
  caption.textContent = music ? 'The camera and particle motion follow the track.' : 'Move the pointer to steer the camera.';
  const url = new URL('./light-player.html', location.href);
  url.search = new URLSearchParams({
    q: quality.value,
    hud: '0', soundtrack: music ? '1' : '0', view: String(++request),
  }).toString();
  expected = url.pathname + url.search;
  show('Opening The Light of Terra…');
  scene.src = url.href;
}

window.addEventListener('message', event => {
  if (event.origin !== location.origin || event.source !== scene.contentWindow || event.data?.path !== expected) return;
  if (typeof event.data.lightError === 'string') {
    show(event.data.lightError, true);
    return;
  }
  if (!event.data.musicReady && !event.data.lightReady) return;
  status.dataset.state = 'ready';
  status.hidden = true;
  if (mode && playOnReady && audio.paused){
    playOnReady=false;
    void audio.play().catch(() => { caption.textContent = 'Press play to start the synchronized soundtrack.'; });
  }
});

interactive.addEventListener('click', () => {
  soundtrackRequested = false;
  playOnReady=false;
  audio.pause();
  if (mode || !expected || status.dataset.state === 'error') navigate(false);
});
soundtrack.addEventListener('click', async () => {
  if (mode && status.dataset.state!=='error') {
    if (audio.paused) void audio.play().catch(() => { caption.textContent = 'Use the audio player to resume.'; });
    return;
  }
  if (soundtrackRequested) return;
  soundtrackRequested = true;
  try {
    if (!score) {
      show('Loading Neuroglitch Protocol…');
      const response = await fetch(scoreUrl);
      if (!response.ok) throw new Error('The soundtrack score could not be loaded.');
      score = await response.json() as MusicScore;
      audio.src = trackUrl;
      exposeMusicClock({
        score,
        get time() { return audio.currentTime; },
        get revision() { return revision; },
      });
    }
    if (soundtrackRequested){playOnReady=true;navigate(true);}
  } catch (error) {
    if (soundtrackRequested) show(error instanceof Error ? error.message : String(error), true);
  } finally {
    soundtrackRequested = false;
  }
});
window.addEventListener('pagehide', () => audio.pause());
