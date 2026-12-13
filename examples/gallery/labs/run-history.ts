import { timingDistribution } from './timing-distribution.ts';

type Metric = 'frame-interval' | 'cpu-nearest-hit';
type Settings = Record<string, string | number>;

interface Run {
  sceneUrl: string;
  finishedAt: string;
  canvasWidth: number;
  canvasHeight: number;
  warmupFrames: number;
  settings: Settings;
  milliseconds: readonly number[];
  medianMs: number;
  p95Ms: number;
  label: string;
}

/** Persist only the discrete workload settings exposed by the benchmark. */
export function bindRunPreset(control: HTMLInputElement | HTMLSelectElement, key: string, values: readonly string[]) {
  const initial = control.value;
  const value = new URL(location.href).searchParams.get(key);
  if (value && values.includes(value)) {
    control.value = value;
    control.dispatchEvent(new Event('input'));
    control.dispatchEvent(new Event('change'));
  }
  control.addEventListener('change',()=>{
    const url=new URL(location.href);
    if(control.value===initial)url.searchParams.delete(key);
    else url.searchParams.set(key,control.value);
    history.replaceState(null,'',url);
  });
}

/** Keep the last two completed runs. Raw samples stay in acquisition order for plotting. */
export function createRunHistory(output: HTMLOutputElement, canvas: HTMLCanvasElement, scene: string, metric: Metric) {
  const runs: Run[] = [];
  const link = document.createElement('a');
  link.textContent='Download measurements (JSON)';
  link.download=scene+'-runs.json';
  link.className='run-download';
  link.hidden=true;
  const distribution=timingDistribution(metric==='cpu-nearest-hit');
  output.after(distribution.panel,link);
  let fileUrl='';
  function summary() { return runs.map(run=>run.label).join(' | '); }
  return {
    summary,
    record(samples: readonly number[], warmupFrames: number, settings: Settings, description: string, extra='') {
      const sorted=[...samples].sort((a,b)=>a-b);
      const nearestRank=(fraction:number)=>sorted[Math.ceil(fraction*sorted.length)-1]!;
      const medianMs=nearestRank(.5), p95Ms=nearestRank(.95);
      const digits=metric==='cpu-nearest-hit'?2:1;
      const label=description+' · median '+medianMs.toFixed(digits)+' ms · p95 '+p95Ms.toFixed(digits)+' ms'+extra;
      runs.unshift({sceneUrl:location.href,finishedAt:new Date().toISOString(),canvasWidth:canvas.width,canvasHeight:canvas.height,
        warmupFrames,settings,milliseconds:[...samples],medianMs,p95Ms,label});
      runs.length=Math.min(2,runs.length);
      distribution.update(runs);
      const json=JSON.stringify({scene,metric,unit:'milliseconds',runs},null,2);
      if(fileUrl) URL.revokeObjectURL(fileUrl);
      fileUrl=URL.createObjectURL(new Blob([json],{type:'application/json'}));
      link.href=fileUrl;link.hidden=false;
      output.value=summary();
    },
    dispose() {
      if(fileUrl)URL.revokeObjectURL(fileUrl);
      distribution.panel.remove();
      link.remove();
    },
  };
}
