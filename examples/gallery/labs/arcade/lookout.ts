import type { TerraRenderTarget } from '@realityfork/terra/render';
import { addAssets, box, camera, canvasPixels, daylight, part, renderer, sdrFrame, sphere, surface, transform, updateMatrix, type Part } from '../common.ts';
import { gameFeedback, gameKeys } from './controls.ts';
import { exhibitBytes } from '../exhibit.ts';
import type { View } from '../ui.ts';

export async function mountLookout(view: View) {
  const {canvas}=view;
  const model=await exhibitBytes('crowd/runner.glb');
  const render=await renderer(canvas,{morphSkinPnt:'bounded-draws',mixedScene:{instancing:true,drawCapacity:180},outputColor:undefined,hdrEdgeAa:undefined});
  const steel=surface([.095,.17,.20],.51,.22), tile=surface([.33,.43,.39]), amber=surface([.99,.45,.08]);
  const black=surface([.032,.05,.056]), lamp=surface([.80,.94,.86],.35,0,[.48,.63,.47]);
  const bays=[surface([.04,.41,.47]),surface([.70,.21,.12])];
  const hall:Part[]=[];
  for(const [i,tint] of bays.entries()){
    const x=i*16;
    hall.push(part(box,steel,[x,-.16,0],[12,.32,10]),part(box,tile,[x,2,-2.5],[12,4,.30]),
      part(box,tint,[x,1.45,-2.25],[3.85,2.90,.40]),part(box,black,[x,1.28,-1.99],[2.96,2.50,.13]),
      part(box,lamp,[x,2.92,-1.97],[1.7,.12,.12]));
    for(let j=-3;j<=3;j++)hall.push(part(box,steel,[x+j*1.55,2.1,-2.30],[.07,4.2,.10]));
    for(const side of [-1,1]){
      hall.push(part(box,tint,[x+side*2.05,.06,.54],[.19,.12,4.7]));
      for(let j=0;j<3;j++)hall.push(part(box,amber,[x+side*2.05,.14,-.9+j*1.2],[.20,.04,.25]));
    }
  }
  const kraft=surface([.64,.33,.11]), tape=surface([1,.78,.38]);
  const parcel:Part[]=[part(box,kraft,[0,0,0],[.62,.45,.50]),
    part(box,tape,[0,.004,0],[.11,.46,.51]),part(box,tape,[.18,.12,.253],[.15,.1,.01])];
  for(let i=0;i<2;i++){
    const x=i*16, side=i===0?-1:1;
    for(let j=0;j<3;j++){
      const cx=x+side*(2.65+(j===1?.78:0)), cy=j===2?.91:.32;
      hall.push(part(box,kraft,[cx,cy,-1.04],[.74,.58,.64]),
        part(box,tape,[cx,cy,-1.04],[.12,.59,.65]));
    }
    // Rubber bumpers mark the clear loading lane at each dock.
    for(const sign of [-1,1])hall.push(part(box,black,[x+sign*1.68,.56,-1.95],[.18,.93,.27]),
      part(box,amber,[x+sign*1.68,.72,-1.80],[.19,.14,.04]));
  }
  const contact=[part(sphere,black,[0,0,0],[1.04,.023,.58])];
  const targets:TerraRenderTarget[]=[];
  try {
    const shutter:Part[]=[part(box,steel,[0,1.25,0],[2.85,2.50,.11])];
    for(let i=0;i<9;i++)shutter.push(part(box,tile,[0,.17+i*.26,.067],[2.72,.035,.05]));
    const [hallAsset,parcelAsset,doorAsset,contactAsset]=await addAssets(render,[hall,parcel,shutter,contact]);
    const actorAsset=await render.loadSceneAsset('dock-runner',{kind:'glb',bytes:model});
    const clips=render.getSceneAssetAnimationClips(actorAsset);
    const running=clips.find(clip=>clip.name==='Run')!, idle=clips.find(clip=>clip.name==='Idle')!;
    const [,actor,packageHandle,contactHandle,...shutters]=render.applySceneInstanceChanges({creates:[{id:'bays',asset:hallAsset!},
      {id:'courier',asset:actorAsset},{id:'parcel',asset:parcelAsset!},{id:'contact',asset:contactAsset!},
      ...bays.map((_,i)=>({id:'shutter-'+i,asset:doorAsset!}))]});
    const {score,message:caption}=gameFeedback(view);
    const clock=document.createElement('progress');
    clock.className='dock-clock';clock.max=4;clock.hidden=true;
    view.overlay.append(clock);
    let opening=-1;
    const choices=['West','East'];
    const cameras=choices.map((name,i)=>{
      const label=document.createElement('span');label.className='viewport-tag';label.textContent=name+' dock';
      label.style.left=(i*50+2)+'%';label.style.top='3%';view.overlay.append(label);return label;
    });
    let rescued=0,missed=0,bay=0,elapsed=0,transition=0,active=false,over=false;
    const doors=choices.map((name,i)=>view.button('Open '+name.toLowerCase()+' door',()=>answer(i)));
    function report(){score.value=rescued+' / 6 admitted · '+missed+' / 3 missed';}
    function finishRound(ok:boolean){
      caption.removeAttribute('aria-label');
      if(ok)rescued++;else missed++;
      over=rescued===6||missed===3;
      active=false;transition=.85;
      caption.value=over?(rescued===6?'Shift complete. All six couriers admitted.':'Shift over. Try again.'):ok?'Courier admitted.':'Missed delivery.';
      doors.forEach(b=>b.disabled=true);report();
    }
    function answer(i:number){if(active && !over){opening=i;finishRound(i===bay);}}
    function next(){
      opening=-1;transition=0;
      bay=Math.random()<.5?0:1;
      elapsed=0;active=true;
      caption.value='Find the courier carrying the parcel.';
      caption.setAttribute('aria-label','Courier at the '+choices[bay]!.toLowerCase()+' dock');
      doors.forEach(b=>b.disabled=false);
    }
    function reset(){rescued=missed=0;over=false;next();report();}
    view.button('Restart shift',reset);
    const tap=(e:PointerEvent)=>{
      if(!e.isPrimary||e.button!==0)return;
      const rect=canvas.getBoundingClientRect();
      const stacked=rect.width<rect.height;
      answer(Number(stacked?e.clientY-rect.top>=rect.height/2:e.clientX-rect.left>=rect.width/2));
    };
    canvas.addEventListener('pointerdown',tap);
    const releaseKeys=gameKeys(canvas,{ArrowLeft:()=>answer(0),ArrowRight:()=>answer(1)});
    view.hint('Tap the courier’s monitor or focus the view and press ← for west or → for east. The first courier waits. Later arrivals stay for four seconds.');
    let width=0,height=0;
    reset();
    view.run((_time,dt)=>{
      if(active){
        elapsed+=dt;
        if(rescued+missed>0 && elapsed>=4)finishRound(false);
      }else{
        transition=Math.max(0,transition-dt);
        if(!over && transition===0)next();
      }
      clock.hidden=!active || rescued+missed===0;
      if(!clock.hidden)clock.value=Math.max(0,4-elapsed);
      const [w,h]=canvasPixels(canvas,1);
      const stacked=w<h;
      const panelW=stacked?w:Math.max(1,Math.floor(w/2));
      const panelH=stacked?Math.max(1,Math.floor(h/2)):h;
      if(width!==w || height!==h){
        width=canvas.width=w;height=canvas.height=h;
        targets.forEach(t=>t.dispose());targets.length=0;
        for(let i=0;i<2;i++){
          targets.push(render.createRenderTarget(panelW,panelH));
          cameras[i]!.style.left=(stacked?2:i*50+2)+'%';
          cameras[i]!.style.top=(stacked?i*50+3:3)+'%';
        }
      }
      const approach=Math.min(1,elapsed/.85);
      const depart=active?0:1-transition/.85;
      const admitted=opening===bay;
      const x=bay*16+(1-approach)*1.12+(admitted?0:depart*3.7);
      const z=.67-(admitted?depart*2.92:0);
      const turn=active?-.23*(1-approach):admitted?Math.min(1,depart*3)*Math.PI:depart*1.4;
      const visible=active||transition>0;
      const footY=visible?.015:-30;
      render.applySceneInstanceChanges({updates:[
        {handle:actor!,worldMatrix:transform([x,footY,z],[1.73,1.73,1.73],turn),
          animation:{clipIndex:approach<1||!active?running.index:idle.index,elapsedSeconds:_time,loop:true}},
        updateMatrix(packageHandle!,transform([x+.36*Math.cos(turn)+.30*Math.sin(turn),footY+.79,
          z-.36*Math.sin(turn)+.30*Math.cos(turn)],[1,1,1],turn)),
        updateMatrix(contactHandle!,transform([x,footY,z])),
        ...shutters.map((handle,i)=>updateMatrix(handle,
          transform([i*16,i===opening?2.35*Math.min(1,depart*4):0,-1.85])))]});
      const aspect=panelW/panelH;
      const poses=bays.map((_,i)=>camera([i*16+.95,2.3,4.45],[i*16,1.1,-.5],aspect,.90));
      targets.forEach((target,i)=>render.render(sdrFrame(poses[i]!),{target,directLights:daylight}));
      render.render(sdrFrame(poses[0]!),{directLights:daylight,sprites:{hud:targets.map((texture,i)=>({
        texture,position:[stacked?0:i*panelW,stacked?i*panelH:0],
        size:[!stacked && i?w-panelW:panelW,stacked && i?h-panelH:panelH]}))}});
    },()=>{releaseKeys();clock.remove();canvas.removeEventListener('pointerdown',tap);cameras.forEach(x=>x.remove());targets.forEach(t=>t.dispose());void render.dispose();});
  }catch(error){targets.forEach(t=>t.dispose());await render.dispose();throw error;}
}
