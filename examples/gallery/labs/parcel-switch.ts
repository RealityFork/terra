import { buildIndexedMeshBvh, rayPickBvhInstance } from '@realityfork/terra/render';
import { addAssets, box, camera, colors, daylight, frame, part, ray, renderer, size, sphere, surface, transform, updateMatrix, type Part } from './common.ts';
import { gameFeedback, gameKeys } from './arcade/controls.ts';
import type { View } from './ui.ts';

export async function mountParcelSwitch(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { mixedScene: { instancing: true, drawCapacity: 160 } });
  const steel = surface(colors.slate, .48, .26);
  const rubber = surface([.055, .075, .08]);
  const brass = surface(colors.gold, .36, .35);
  const cream = surface([.95, .87, .68]);
  const docks = [surface([.04, .57, .61]), surface([.94, .25, .08])];
  const board: Part[] = [part(box, steel, [0,-.48,0], [11,.55,9])];
  function belt(x: number, z: number, length: number, yaw: number, pieces: Part[]) {
    pieces.push(part(box, rubber, [x,-.09,z], [1.12,.19,length], yaw));
    for (let t = -length/2+.22; t < length/2; t += .48) {
      pieces.push(part(box, steel, [x+Math.sin(yaw)*t,.014,z+Math.cos(yaw)*t], [1.02,.02,.055], yaw));
    }
  }
  const feeder: Part[] = [];
  const dockBvh=buildIndexedMeshBvh(box.positions,box.indices);
  const dockFaces:{side:number;part:Part}[]=[];
  let pose:ReturnType<typeof camera>|undefined;
  belt(0,1.9,3.8,0,board);
  belt(1.35,2.6,2.8,Math.PI/4,feeder);
  for (const side of [-1,1]) {
    const tint = docks[(side+1)/2]!;
    belt(2*side,-1.2,4.66,Math.atan2(4*side,-2.4),board);
    const faces=[part(box,tint,[4*side,.02,-2.65],[1.65,.29,1.6]),
      part(box,tint,[4*side,.55,-3.36],[1.65,1.15,.18])];
    board.push(...faces);
    dockFaces.push(...faces.map(part=>({side,part})));
    if (side === -1) board.push(part(sphere,cream,[-4,.65,-3.24],[.62,.62,.12]));
    else board.push(part(box,cream,[4,.65,-3.24],[.46,.46,.09],0,0,Math.PI/4));
  }
  const parcels = docks.map((tint,i) => [
    part(box,tint,[0,.31,0],[.76,.58,.76]),
    part(box,brass,[0,.607,0],[.13,.02,.76]),
    part(i === 0 ? sphere : box,cream,[0,.636,0],[.34,.04,.34],i*Math.PI/4),
    part(i === 0 ? sphere : box,cream,[0,.32,.39],[.33,.33,.055],0,0,i*Math.PI/4),
  ]);
  const assets = await addAssets(render,[board,feeder,...parcels,[
    part(box,brass,[0,.14,.65],[.22,.14,1.4]),
    part(box,cream,[.16,.14,1.19],[.13,.14,.52],-.75),
    part(box,cream,[-.16,.14,1.19],[.13,.14,.52],.75),
    part(sphere,cream,[0,.12,0],[.44,.13,.44]),
  ]]);
  const hidden = transform([0,-1000,0]);
  const [, extra, blue, orange, lever] = render.applySceneInstanceChanges({creates:
    assets.map((asset,i)=>({id:'sorter-'+i,asset,worldMatrix:i===0?transform([0,0,0]):hidden}))});
  const {score,message}=gameFeedback(view);
  let direction = -1, deliveries = 0, misses = 0, index = 0, progress = 0, route = 0;
  const cue = document.createElement('span');
  cue.className = 'parcel-cue';
  view.overlay.append(cue);
  let finished = false;
  function showDirection() { cue.textContent = direction < 0 ? '↖  ●' : '◆  ↗'; }
  showDirection();
  function target() { return [1,-1,-1,1,1,-1,1,-1][index % 8]!; }
  function report() {
    score.value = deliveries + ' / 8 delivered · ' + misses + ' / 3 missed';
  }
  function selectDock(side:number) {
    if (finished) return;
    direction=side;
    showDirection();
    switchButton.textContent = direction === -1 ? 'Switch track · Circle selected' : 'Switch track · Diamond selected';
  }
  const switchTrack=()=>selectDock(-direction);
  const switchButton = view.button('Switch track · Circle selected', switchTrack);
  view.button('Restart shift', () => {
    direction = -1; showDirection(); deliveries = misses = index = progress = route = 0; finished = false;
    switchButton.textContent = 'Switch track · Circle selected';
    message.value = 'First parcel → orange diamond'; report();
  });
  const tap=(event:PointerEvent)=>{
    if(!event.isPrimary || event.button!==0 || !pose)return;
    const pointer=ray(canvas,pose,event.clientX,event.clientY);
    let nearest=Infinity,side=-direction;
    for(const face of dockFaces){
      const hit=rayPickBvhInstance(dockBvh,face.part.matrix,pointer.origin,pointer.direction);
      if(hit && hit.distance<nearest){nearest=hit.distance;side=face.side;}
    }
    selectDock(side);
  };
  canvas.addEventListener('pointerdown',tap);
  const releaseKeys=gameKeys(canvas,{Space:switchTrack,ArrowLeft:()=>selectDock(-1),ArrowRight:()=>selectDock(1)});
  view.hint('Tap a dock to select its symbol, or tap the belt to flip the junction. With the belt focused, use ←, → or Space.');
  message.value = 'First parcel → orange diamond';
  report();
  view.run(async (_time,dt) => {
    const resize = size(canvas,render);
    if (resize) await resize;
    const secondLane = deliveries >= 2;
    if (!finished) {
      progress += dt * (secondLane ? .65 : .44);
      if (!route && progress >= 1) {
        if (!index && direction !== target()) progress = 1;
        else route = direction;
      }
      if (progress >= 2) {
        const matched = route === target();
        if (matched) deliveries++; else misses++;
        if(!matchMedia('(prefers-reduced-motion: reduce)').matches)cue.animate([{transform:'scale(1.2)',background:matched?'#17685a':'#95392e'},{}],{duration:350});
        index++; progress = 0; route = 0;
        finished = deliveries >= 8 || misses >= 3;
        message.value = finished ? (deliveries >= 8 ? 'Shift complete!' : 'Shift over. Try another run.')
          : deliveries === 2 && matched ? 'Second feeder online!' : matched ? 'Delivered!' : 'Wrong dock';
        report();
      }
    }
    const t = Math.min(1,progress), branch = Math.max(0,progress-1);
    const lateral = secondLane && index%2 === 0;
    const x = branch ? 4*route*branch : lateral ? Math.max(0,2.34*(1-t*1.55)) : 0;
    const z = branch ? -2.4*branch : 3.6*(1-t);
    const parcel = transform([x,.04,z]);
    render.applySceneInstanceChanges({updates:[
      updateMatrix(extra!,secondLane?transform([0,0,0]):hidden),
      updateMatrix(blue!,!finished && target()===-1?parcel:hidden),
      updateMatrix(orange!,!finished && target()===1?parcel:hidden),
      updateMatrix(lever!,transform([0,.05,0],[1,1,1],Math.atan2(direction,-.6))),
    ]});
    const aspect = canvas.width/canvas.height;
    const zoom = Math.max(1,1.37/aspect);
    pose=camera([0,10*zoom,8.3*zoom],[0,0,0],aspect,.87);
    render.render(frame(pose,[.11,.19,.20]),{directLights:daylight});
  },()=>{releaseKeys();canvas.removeEventListener('pointerdown',tap);render.dispose();});
}
