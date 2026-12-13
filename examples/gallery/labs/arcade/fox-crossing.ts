import { createTerraSphere } from '@realityfork/terra/render';
import { addAssets, box, camera, daylight, frame, part, renderer, size, sphere, surface, transform, updateMatrix, type Part } from '../common.ts';
import { exhibitBytes, exhibitionFloor } from '../exhibit.ts';
import { gameFeedback, gameKeys } from './controls.ts';
import type { View } from '../ui.ts';

import { cartX, firstContact, foxSpeed } from './railway.ts';
const waitingX = [-1.65,-.55,.55,1.65];
const canopy=createTerraSphere({radius:.5,segments:8,rings:5});
const scale = [.016,.016,.016] as const;

export async function mountFoxCrossing(view: View) {
  const {canvas} = view;
  const [model, meadow,rocks] = await Promise.all([exhibitBytes('fox.glb'),exhibitionFloor(34,32,[0,0,0],'meadow'),exhibitBytes('rock_moss_set_01.glb')]);
  const render = await renderer(canvas,{morphSkinPnt:'bounded-draws',mixedScene:{instancing:true,drawCapacity:260},
    directionalShadow:{mapSize:1024,comparisonFilter:'linear'}});
  try {
    const wood=surface([.24,.11,.045]), iron=surface([.10,.15,.14],.43,.3);
    const foliage=[surface([.12,.33,.15]),surface([.055,.18,.13]),surface([.24,.39,.15])];
    const ochre=surface([.80,.37,.08]), endGrain=surface([.73,.50,.27]), tie=surface([.05,.085,.08],.43,.24);
    const ground:Part[]=[meadow,part(box,wood,[0,.025,0],[24,.05,1.48])];
    for(const z of [-.54,.54])ground.push(part(box,iron,[0,.11,z],[24,.1,.10]));
    for(let x=-11;x<=11;x+=.66)ground.push(part(box,wood,[x,.055,0],[.19,.09,1.65]));
    for(let i=0;i<27;i++){
      const side=i%2?1:-1;
      const x=i<19?side*(5+(i%5)*.84):(i-23)*1.65;
      const z=i<19?Math.sin(i*2.19)*7.1:7.4+.9*Math.cos(i);
      if(Math.abs(z)<1.5)continue;
      const h=1.8+.43*Math.cos(i*1.91);
      ground.push(part(box,wood,[x,h*.36,z],[.20,h*.72,.23]));
      for(let j=0;j<3;j++){
        const a=i+j*Math.PI*2/3;
        ground.push(part(canopy,foliage[(i+j)%foliage.length]!,
          [x+.36*Math.cos(a),h*(j===2?1.04:.77),z+.34*Math.sin(a)],
          [1.13,h*.83,1.27],a,.07));
      }
    }
    const railcar:Part[]=[part(box,iron,[0,.39,0],[2.15,.30,1.32])];
    for(const [y,count] of [[.67,3],[.93,2]] as const){
      for(let i=0;i<count;i++){
        const z=(i-(count-1)/2)*.34, length=1.85+.1*Math.sin(i+y);
        railcar.push(part(box,wood,[0,y,z],[length,.24,.29]));
        for(const side of [-1,1])railcar.push(part(box,endGrain,[side*length/2,y,z],[.014,.23,.28]));
      }
    }
    for(const x of [-.72,.72]){
      railcar.push(part(box,tie,[x,1.06,0],[.06,.035,.65]));
      for(const z of [-.54,.54])railcar.push(part(box,ochre,[x,.70,z],[.08,.68,.08]));
    }
    for(const x of [-.74,.74])for(const z of [-.58,.58])railcar.push(part(sphere,iron,[x,.29,z],[.43,.43,.15]));
    const stone=await render.loadSceneAsset('crossing-stones',{kind:'glb',bytes:rocks});
    const signalBase=surface([.025,.06,.05]);
    ground.push(part(box,wood,[-2.8,.52,2],[.16,1.04,.16]),
      part(box,signalBase,[-2.8,1.08,2],[.58,.64,.22]));
    const clearLamp=surface([.16,.76,.36],.36,0,[.18,.8,.35]);
    const waitLamp=surface([.95,.21,.05],.36,0,[.9,.14,.03]);
    const lamps=[clearLamp,waitLamp].map(mat=>[-.145,.145].map(z=>part(sphere,mat,[0,0,z],[.36,.36,.12])));
    const [field,cart,green,red]=await addAssets(render,[ground,railcar,...lamps]);
    const foxes=await Promise.all(waitingX.map((_,i)=>render.loadSceneAsset('crossing-fox-'+i,{kind:'glb',bytes:model})));
    const clips=render.getSceneAssetAnimationClips(foxes[0]!);
    const run=clips.find(c=>c.name==='Run')!, idle=clips.find(c=>c.name==='Survey')!;
    const [,wagon,goLamp,stopLamp,...instances]=render.applySceneInstanceChanges({creates:[
      {id:'field',asset:field!},{id:'wagon',asset:cart!},{id:'go-lamp',asset:green!},{id:'stop-lamp',asset:red!},
      ...waitingX.map((x,i)=>({id:'fox-'+i,asset:foxes[i]!,worldMatrix:transform([x,.04,3],scale),
        animation:{clipIndex:idle.index,elapsedSeconds:0,loop:true}})),
      ...([[-3.9,0,3.7],[3.7,0,-3.4],[-5.5,0,-2.4]] as const).map((p,i)=>({id:'stones-'+i,asset:stone,
        worldMatrix:transform(p,[.34,.35,.41],i*1.9)}))]});
    const animals=instances.slice(0,waitingX.length);
    const {score,message:note}=gameFeedback(view);
    let time=0, safe=0, bumps=0, crossing=-1;
    let contact:number|undefined, retreat=0, retreatZ=0;
    function ended(){return safe===animals.length || bumps===3;}
    function report(){score.value=safe+' / 4 across · '+bumps+' / 3 bumps';}
    function callFox(){
      if(ended() || crossing>=0 || retreat>0)return;
      contact=firstContact(time,waitingX[safe]!);
      crossing=0;note.value='Crossing…';
    }
    const signal=view.output();
    const call=view.button('Call next fox',callFox);
    function reset(){time=0; safe=bumps=retreat=0; crossing=-1; call.disabled=false; note.value='Watch the crossing signal. Call the fox when the track is clear.';report();}
    view.button('Restart crossing',reset);
    const tap=(e:PointerEvent)=>{if(e.isPrimary && e.button===0)callFox();};
    canvas.addEventListener('pointerdown',tap);
    const releaseKeys=gameKeys(canvas,{Space:callFox});
    view.hint('Tap the clearing or focus it and press Space to call a fox. Lead all four across the timber railway.',{
      text:'Fox by PixelMannen · animation by tomkranis · CC BY 4.0',href:'https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox'});
    reset();
    view.run(async (_elapsed,dt)=>{
      const resize=size(canvas,render);if(resize)await resize;
      time+=dt;
      retreat=Math.max(0,retreat-dt);
      if(crossing>=0){
        crossing+=dt*foxSpeed;
        if(contact!==undefined && crossing>=contact*foxSpeed){
          retreat=.48;retreatZ=3-contact*foxSpeed;
          bumps++; crossing=-1; note.value=ended()?'Crossing closed. Try again.':'Too close! Wait for the wagon to pass.';report();
        }else if(crossing>=6){
          safe++; crossing=-1; note.value=ended()?'All four foxes made it!':'Across safely. Call the next fox.';report();
        }
      }
      const clear=!ended() && retreat===0 && firstContact(time,waitingX[safe]!)===undefined;
      const lightText=ended()?'Crossing finished':crossing>=0?'Fox on track':retreat>0?'Fox returning':clear?'Track clear':'Wagon approaching';
      if(signal.value!==lightText)signal.value=lightText;
      const lampY=1.08;
      call.disabled=ended() || crossing>=0 || retreat>0;
      const moving=crossing>=0;
      const updates=animals.map((handle,i)=>{
        const active=i===safe && moving;
        const retreating=i===safe && retreat>0;
        const z=i<safe?-3:active?3-crossing:retreating?3+(retreatZ-3)*retreat/.48:3;
        const lift=retreating?.36*Math.sin(Math.PI*retreat/.48):0;
        return {handle,worldMatrix:transform([waitingX[i]!, .06+lift,z],scale,Math.PI),
          animation:{clipIndex:active?run.index:idle.index,elapsedSeconds:time+i*.27,loop:true}};
      });
      render.applySceneInstanceChanges({updates:[updateMatrix(wagon!,transform([cartX(time),0,0])),
        updateMatrix(goLamp!,transform([-2.8,clear?lampY:-3,2])),
        updateMatrix(stopLamp!,transform([-2.8,clear?-3:lampY,2])),...updates]});
      const aspect=canvas.width/canvas.height, zoom=Math.max(1,.95/aspect);
      render.render(frame(camera([-3.1*zoom,6.4*zoom,-8.9*zoom],[0,.1,0],aspect),[.20,.32,.29]),{
        directionalShadow:{direction:[-.58,.75,-.43],radiance:[3.2,2.75,2.02],coverage:{center:[0,0,0],radius:13}},
        directLights:[daylight[1]]});
    },()=>{releaseKeys();canvas.removeEventListener('pointerdown',tap);void render.dispose();});
  } catch(error){await render.dispose();throw error;}
}
