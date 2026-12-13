import type { V3 } from './common.ts';
import type { CityLodTile } from './city-lod.ts';
import type { View } from './ui.ts';

interface Sample {
  routeSeconds:number;
  wallSeconds:number;
  eyeMetres:V3;
  visible:number;
  resident:number;
  loadingMeshes:number;
  cutChanges:number;
  finestVisibleErrorMetres:number|null;
  coarsestVisibleErrorMetres:number|null;
  canvasPixels:readonly [number,number];
}

/** Record the cut actually drawn. A stationary route slot retains its latest streamed result. */
export function cityTrace(view:View){
  const samples:Sample[]=[];
  const checkpoints=[{time:0,name:'Start'},{time:15,name:'Street arrival'},{time:20,name:'After hold'},{time:30,name:'Retreat'}];
  const holder=document.createElement('details');
  holder.className='route-observations';holder.hidden=true;
  const title=document.createElement('summary');title.textContent='Route observations';
  const observations=document.createElement('ol');
  const save=document.createElement('button');save.type='button';save.textContent='Download route trace (JSON)';
  holder.append(title,observations,save);
  const anchor=view.output();anchor.replaceWith(holder);
  let started=0,url='',slot=-1,lastChanges=-1,lastLoading=-1,lastResident=-1;
  const rows:HTMLLIElement[]=[];
  save.addEventListener('click',()=>{
    if(!samples.length)return;
    const data={route:'Senate Square',intervalSeconds:.5,geometricErrorUnit:'metres',samples};
    if(url)URL.revokeObjectURL(url);
    url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='helsinki-route.json';link.click();
  });
  return {
    start(){
      started=performance.now();samples.length=rows.length=0;slot=-1;
      observations.replaceChildren();holder.hidden=false;save.disabled=true;
    },
    sample(time:number,eye:V3,cut:readonly CityLodTile[],resident:number,loading:number,changes:number,stationary:boolean){
      const next=Math.floor(time*2);
      if(next===slot){
        const previous=samples[samples.length-1]!;
        if(previous.routeSeconds!==time && !stationary)return;
        if(previous.routeSeconds===time && changes===lastChanges && loading===lastLoading && resident===lastResident)return;
      }
      const errors=cut.map(tile=>tile.error);
      const data:Sample={routeSeconds:time,wallSeconds:(performance.now()-started)/1000,eyeMetres:[...eye],
        visible:cut.length,resident,loadingMeshes:loading,cutChanges:changes,
        finestVisibleErrorMetres:errors.length?Math.min(...errors):null,coarsestVisibleErrorMetres:errors.length?Math.max(...errors):null,
        canvasPixels:[view.canvas.width,view.canvas.height]};
      if(next===slot)samples[samples.length-1]=data;else samples.push(data);
      slot=next;lastChanges=changes;lastLoading=loading;lastResident=resident;
      const station=checkpoints.find(s=>s.time*2===slot);
      if(station){
        const i=checkpoints.indexOf(station);
        if(!rows[i]){rows[i]=document.createElement('li');observations.append(rows[i]!);}
        const range=errors.length?data.finestVisibleErrorMetres!.toFixed(2)+'–'+data.coarsestVisibleErrorMetres!.toFixed(2)+' m error':'awaiting visible tiles';
        rows[i]!.textContent=station.name+' · '+cut.length+' visible · '+range;
      }
      save.disabled=false;
    },
    dispose(){if(url)URL.revokeObjectURL(url);holder.remove();},
  };
}
