import { createRunHistory } from './run-history.ts';
import { camera } from './common.ts';
import type { View } from './ui.ts';

const warmup = 24;
const samples = 144;

export function createPickingSweep(view: View, grid: HTMLSelectElement) {
  let step = -1, width = 0, height = 0;
  let hits = 0;
  const times: number[] = [];
  const output = view.output();
  const history = createRunHistory(output,view.canvas,'instance-picking','cpu-nearest-hit');
  const dot = document.createElement('span');
  dot.className = 'sweep-cursor';
  dot.hidden = true;
  view.overlay.append(dot);

  function finish() {
    step = -1;
    dot.hidden = true;
    grid.disabled = false;
    button.textContent = 'Run pointer sweep';
  }

  function interrupt(){
    if(step<0)return;
    finish();
    output.value=['Sweep interrupted. Keep the viewport size fixed and the tab visible.',history.summary()].filter(Boolean).join(' | ');
  }
  const onVisibility=()=>{if(document.hidden)interrupt();};
  document.addEventListener('visibilitychange',onVisibility);
  const button = view.button('Run pointer sweep', () => {
    if (step >= 0) {
      finish();
      output.value = ['Sweep cancelled',history.summary()].filter(Boolean).join(' | ');
      return;
    }
    times.length = hits = 0;
    step = 0;
    width=view.canvas.width;height=view.canvas.height;
    dot.hidden = false;
    grid.disabled = true;
    button.textContent = 'Cancel sweep';
    output.value = 'Warming up…';
  });

  return {
    dispose(){document.removeEventListener('visibilitychange',onVisibility);history.dispose();dot.remove();},
    checkViewport(){if(step>=0 && (width!==view.canvas.width || height!==view.canvas.height))interrupt();},
    get active() { return step >= 0; },
    get phase() { return step / 60; },
    pose() {
      const aspect = view.canvas.width / view.canvas.height;
      const scale = Math.max(1,1 / aspect);
      return camera([7*scale,8*scale,9*scale],[0,.4,0],aspect);
    },
    pointer() {
      const theta = (step-warmup) * 2 * Math.PI / samples;
      const rect = view.canvas.getBoundingClientRect();
      const side = Math.min(rect.width,rect.height);
      const x = rect.width/2 + side*.29*Math.sin(theta);
      const y = rect.height/2 + side*.19*Math.sin(2*theta);
      dot.style.left = x+'px';
      dot.style.top = y+'px';
      return {x:rect.left+x, y:rect.top+y};
    },
    record(milliseconds: number, hit: boolean, count: number) {
      if (step >= warmup) {
        times.push(milliseconds);
        if (hit) hits++;
      }
      step++;
      if (step === warmup) output.value = 'Measuring 144 rays…';
      if (times.length !== samples) return;
      history.record(times,warmup,{tiles:count,hits},count+' tiles',' · '+hits+'/'+samples+' hits');
      finish();
    },
  };
}
