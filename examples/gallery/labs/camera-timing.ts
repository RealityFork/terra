import { createRunHistory } from './run-history.ts';
import type { View } from './ui.ts';

// Measure presentation cadence, including frame scheduling and renderer work.
export function createCameraTiming(view: View) {
  const results = view.output();
  const history = createRunHistory(results,view.canvas,'camera-array','frame-interval');
  const samples: number[] = [];
  let previous = 0;
  let frames = -1;
  let settings = '';
  const button = view.button('Measure frame time', () => {
    frames = 0;
    samples.length = 0;
    previous = 0;
    button.disabled = true;
    results.value = 'Warming up…';
  });
  function stop() {
    frames = -1;
    button.disabled = false;
  }
  function interrupt() {
    if (frames < 0) return;
    stop();
    results.value = ['Measurement interrupted',history.summary()].filter(Boolean).join(' | ');
  }
  return {
    interrupt,
    dispose:history.dispose,
    frame(now: number, configuration: string, width: number, height: number, rate: number) {
      if (frames < 0) return;
      if (!frames) settings = configuration;
      if (configuration !== settings || document.hidden) { interrupt(); return; }
      if (frames > 20) samples.push(now-previous);
      previous = now;
      if (++frames === 21) results.value = 'Measuring 120 frame intervals…';
      if (samples.length < 120) return;
      history.record(samples,20,{secondaryWidth:width,secondaryHeight:height,refresh:rate || 'every frame'},settings);
      stop();
    },
  };
}
