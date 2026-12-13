import type { MusicScore } from './music-score.ts';

export interface MusicClock {
  readonly score: MusicScore;
  readonly time: number;
  readonly revision: number;
}

type MusicWindow = Window & { __theLightMusic?: MusicClock };

export function exposeMusicClock(clock: MusicClock) {
  (window as MusicWindow).__theLightMusic = clock;
}

export function connectMusicClock(params: URLSearchParams): MusicClock | undefined {
  if (params.get('soundtrack') !== '1') return undefined;
  const clock = (window.parent as MusicWindow).__theLightMusic;
  if (!clock) throw new Error('Откройте музыкальную сцену через The Light.');
  return clock;
}

export function reportMusicReady() {
  if (window.parent !== window) window.parent.postMessage({ musicReady: true, path: location.pathname + location.search }, location.origin);
}
