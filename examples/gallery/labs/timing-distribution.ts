/** Equal-width bins with an overflow band. Both runs share an axis determined by their p95. */
export function timingBands(series:readonly (readonly number[])[],p95:number){
  const target=Math.max(.001,p95)/7;
  const magnitude=10**Math.floor(Math.log10(target));
  const step=([1,2,2.5,5,10].find(n=>n*magnitude>=target)??10)*magnitude;
  return {step,counts:series.map(samples=>{
    const bins=Array<number>(9).fill(0);
    for(const sample of samples)bins[Math.min(8,Math.floor(sample/step))]!++;
    return bins;
  })};
}

export function timingDistribution(cpu:boolean){
  const panel=document.createElement('details');
  panel.className='timing-distribution';panel.hidden=true;
  const summary=document.createElement('summary');
  summary.textContent=cpu?'CPU search time distribution':'Frame interval distribution';
  const legend=document.createElement('p');
  const chart=document.createElement('div');chart.className='timing-bands';
  const detail=document.createElement('output');
  panel.append(summary,legend,chart,detail);
  const format=(t:number)=>Number(t.toPrecision(4)).toString();
  return {panel,update(runs:readonly {milliseconds:readonly number[];p95Ms:number}[]){
    panel.hidden=false;
    legend.textContent=runs.length===1?'Latest run':'Latest (teal) · previous (ochre)';
    const {step,counts}=timingBands(runs.map(run=>run.milliseconds),Math.max(...runs.map(run=>run.p95Ms)));
    const shares=counts.map((bins,i)=>bins.map(n=>n/runs[i]!.milliseconds.length));
    const peak=Math.max(...shares.flat());
    const bands=Array.from({length:9},(_,index)=>{
      const button=document.createElement('button');button.type='button';
      const label=index===8?'≥ '+format(index*step)+' ms':format(index*step)+' to < '+format((index+1)*step)+' ms';
      const values=counts.map((bins,i)=>(i===0?'latest ':'previous ')+bins[index]+' of '+runs[i]!.milliseconds.length);
      const text=label+' · '+values.join(' · ');
      button.title=text;button.setAttribute('aria-label',text);
      for(const run of shares){
        const bar=document.createElement('span');
        bar.style.height=(100*run[index]!/peak)+'%';button.append(bar);
      }
      button.onclick=()=>{
        for(const other of chart.children)other.setAttribute('aria-pressed',String(other===button));
        detail.value=text;
      };
      return button;
    });
    chart.replaceChildren(...bands);
    // Start on the most frequent band in the latest run.
    bands[counts[0]!.indexOf(Math.max(...counts[0]!))]!.click();
  }};
}
