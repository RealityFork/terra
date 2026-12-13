import { buildIndexedMeshBvh, rayPickBvhInstance } from '@realityfork/terra/render';
import { addAssets, box, colors, daylight, frame, orbit, part, ray, renderer, size, surface, transform, updateMatrix } from './common.ts';
import { exhibitBytes, exhibitionFloor, galleryLight } from './exhibit.ts';
import { bindRunPreset } from './run-history.ts';
import { createPickingSweep } from './picking-sweep.ts';
import type { View } from './ui.ts';

export async function mountInstances(view: View, picking: boolean) {
  const { canvas } = view;
  let n = picking ? 13 : 28;
  const footprint = picking ? 13*.67 : 14;
  let spacing = footprint/n;
  const render = await renderer(canvas, { maxDrawCount: 1400, mixedScene: { instancing: true, gpuFrustumCulling: true, drawCapacity: 1400 } });
  const tones = [colors.petrol, colors.glass, colors.paper, colors.rust].map(c => surface(c, 0.44, 0.07));
  const assets = await addAssets(render, [...tones.map(material=>[part(box,material,[0,0,0],[1,1,1])]),
    [part(box,surface(colors.gold,0.39,0,[0.28,0.09,0.01]),[0,0,0],[1,1,1])],
    [part(box,surface(colors.slate),[0,-0.15,0],[n*spacing+0.45,0.3,n*spacing+0.45])]]);
  const makeTiles = () => Array.from({length:n*n}, (_,i)=>({ x:(i%n-(n-1)/2)*spacing, z:(Math.floor(i/n)-(n-1)/2)*spacing, i }));
  let tiles = makeTiles();
  const createTiles = () => tiles.map(({x,z,i})=>({id:'tile-'+i,asset:assets[(i*19 + Math.floor(i/n)*13)%4]!,worldMatrix:transform([x,.1,z],[.4,.4,.4])}));
  let handles = render.applySceneInstanceChanges({creates:createTiles()});
  const [marker] = render.applySceneInstanceChanges({creates:[
    {id:'highlight',asset:assets[4]!,worldMatrix:transform([0,-10,0],[.4,.04,.4])}, {id:'floor',asset:assets[5]!},
  ]});
  const grid = picking ? view.choice('Grid size',['13 × 13','24 × 24','36 × 36']) : undefined;
  const sweep = grid ? createPickingSweep(view,grid) : undefined;
  const readout = view.output();
  const feedback = picking ? view.output() : undefined;
  const speed = view.range('Wave speed',0,3,1,0.1);
  let phase = 0;
  let frozen = false;
  view.button('Pause wave', button => { frozen=!frozen;button.textContent=frozen?'Resume wave':'Pause wave'; });
  view.hint(picking?'Click a tile to pin it. Compare two grid sizes with the same pointer sweep. Timings cover the CPU nearest-hit search across every tile.':'Drag to orbit. Scroll to zoom.');
  const camera = orbit(canvas,[0,0.4,0],picking?14:22,0.73,0.59);
  const bvh = picking ? buildIndexedMeshBvh(box.positions,box.indices) : undefined;
  let pointer: {x:number;y:number} | undefined;
  let pressed: {x:number;y:number} | undefined;
  let click: {x:number;y:number} | undefined;
  let pinned: number | undefined;
  let hover: number | undefined;
  grid?.addEventListener('change',()=>{
    n = [13,24,36][grid.selectedIndex]!;
    spacing = footprint/n;
    render.applySceneInstanceChanges({removes:handles});
    tiles = makeTiles();
    handles = render.applySceneInstanceChanges({creates:createTiles()});
    pinned = hover = undefined;
  });
  if (grid) bindRunPreset(grid,'grid',Array.from(grid.options,o=>o.value));
  if (picking) {
    canvas.addEventListener('pointermove',e=>{pointer={x:e.clientX,y:e.clientY};});
    canvas.addEventListener('pointerleave',()=>{pointer=undefined;});
    canvas.addEventListener('pointerdown',e=>{pressed={x:e.clientX,y:e.clientY};});
    canvas.addEventListener('pointerup',e=>{
      if(pressed&&Math.hypot(e.clientX-pressed.x,e.clientY-pressed.y)<5) click={x:e.clientX,y:e.clientY};
      pressed=undefined;
    });
    canvas.addEventListener('pointercancel',()=>{pressed=undefined;});
    view.button('Clear selection',()=>{pinned=undefined;});
  }
  view.run(async (_time, dt)=>{
    const resize = size(canvas,render);
    if(resize) await resize;
    sweep?.checkViewport();
    const measuring = sweep?.active === true;
    if(!frozen && !measuring) phase+=dt*speed.valueAsNumber;
    const wavePhase = measuring ? sweep.phase : phase;
    const pose = measuring ? sweep.pose() : camera();
    const instances=tiles.map(({x,z,i})=>{
      const h=0.18+(picking?0.8:1.22)*(0.5+0.5*Math.sin(2.15*wavePhase-Math.hypot(x,z)*1.22+0.42*Math.cos(z*1.5)))**1.5;
      return updateMatrix(handles[i]!,transform([x,h*.5,z],[spacing*.71,h,spacing*.71]));
    });
    hover=undefined;
    const query=measuring ? sweep.pointer() : click??pointer;
    if(query&&bvh&&(measuring || !pressed)){
      const {origin,direction}=ray(canvas,pose,query.x,query.y);
      const started = measuring ? performance.now() : 0;
      let nearest=Infinity;
      for(const [id,{worldMatrix}] of instances.entries()){
        const hit=rayPickBvhInstance(bvh,worldMatrix,origin,direction);
        if(hit&&hit.distance<nearest){nearest=hit.distance;hover=id;}
      }
      if(measuring) sweep.record(performance.now()-started,hover!==undefined,tiles.length);
    }
    if(click && !measuring){
      pinned=hover===pinned?undefined:hover;
      click=undefined;
    }
    if(measuring) click=undefined;
    const active=measuring ? hover : pinned??hover;
    const selected=active===undefined?undefined:instances[active]!.worldMatrix;
    const markerTransform=selected?transform([selected[12]!,selected[13]!*2+.023,selected[14]!],[spacing*.73,.036,spacing*.73])
      :transform([0,-10,0],[.4,.04,.4]);
    render.applySceneInstanceChanges({updates:[...instances,updateMatrix(marker!,markerTransform)]});
    const chroma = [
      { kind: 'point', light: { position: [Math.sin(phase)*5, 2.9, Math.cos(phase)*5], intensity: [34,6,2], range: 15 } },
      { kind: 'point', light: { position: [-Math.sin(phase)*5, 2.9, -Math.cos(phase)*5], intensity: [1,16,32], range: 15 } },
    ] as const;
    render.render(frame(pose,[.15,.22,.23]),{directLights: picking ? daylight : [...daylight, ...chroma]});
    readout.value=`${tiles.length.toLocaleString('en')} tiles · ${render.lastFrameDiagnostics?.colorDrawCalls ?? '—'} draws`;
    if(feedback) feedback.value=active===undefined?'No tile selected':`${measuring?'Sweep':pinned===undefined?'Hover':'Pinned'} · tile ${active+1}`;
  },()=>{sweep?.dispose();return render.dispose();});
}

export async function mountHerd(view: View) {
  const { canvas } = view;
  const count = 14;
  const render = await renderer(canvas, { morphSkinPnt: 'bounded-draws', mixedScene: { instancing: true, drawCapacity: 96 },
    directionalShadow: {mapSize:1536,comparisonFilter:'linear'} });
  const [bytes,rocks,floor] = await Promise.all([
    exhibitBytes('fox.glb'),exhibitBytes('rock_moss_set_01.glb'),exhibitionFloor(100,100,[0,0,0],'meadow'),
  ]);
  const foxes = await Promise.all(Array.from({length:count},(_,i)=>
    render.loadSceneAsset('fox-'+i,{kind:'glb',bytes})));
  const clips = render.getSceneAssetAnimationClips(foxes[0]!);
  const run = clips.find(clip => clip.name === 'Run'), walk = clips.find(clip => clip.name === 'Walk');
  if (!run || !walk) throw new Error('Run or Walk is missing from the fox animation set');
  const [field] = await addAssets(render, [[floor]]);
  const stone = await render.loadSceneAsset('stones',{kind:'glb',bytes:rocks});
  const actors = Array.from({ length: count }, (_, i) => ({
    radius: 4.5+(i%3)*0.78, phase: i/count*2*Math.PI + 0.14*Math.sin(i*5.7), step: i*0.073, size: 0.011 + (i%4)*0.00055,
  }));
  const handles = render.applySceneInstanceChanges({ creates: [
    ...actors.map((actor, i) => ({ id: 'fox-' + i, asset: foxes[i]!,
      animation: { clipIndex: run.index, elapsedSeconds: actor.step, loop: true } })),
    { id: 'field', asset: field! },
    ...([[7,0,-5],[-7,0,-4],[-6,0,5],[6.9,0,4.5],[0.1,0,-7]] as const).map((p,i)=>({
      id:'stones-'+i,asset:stone,worldMatrix:transform(p,[0.55,0.61,0.56],i*1.45),
    })),
  ] });
  const gait = view.choice('Gait', ['Run', 'Walk']);
  const pace = view.range('Animation speed', 0, 1.8, 1, 0.05);
  const meter = view.output();
  const pose = orbit(canvas, [0,0.44,0.65], 13.3, 0.64, 0.35);
  let time=0, lap=0;
  view.hint('Each fox follows the same authored clip with independent timing. Drag to orbit.', {
    text: 'Fox by PixelMannen · rig and animation by tomkranis (CC BY 4.0)',
    href: 'https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox',
  });
  view.run(async (_elapsed,dt)=>{
    const resize=size(canvas,render); if(resize) await resize;
    const clip = gait.selectedIndex === 0 ? run : walk;
    time += dt * pace.valueAsNumber;
    lap += dt * pace.valueAsNumber * (clip === run ? 0.55 : 0.24);
    render.applySceneInstanceChanges({ updates: actors.map(({radius,phase,step,size:s}, i) => {
      const a=lap+phase;
      return { handle: handles[i]!, worldMatrix: transform([Math.cos(a)*radius,0,Math.sin(a)*radius], [s,s,s], -a),
        animation: { clipIndex: clip.index, elapsedSeconds: time+step, loop: true } };
    }) });
    render.render(frame(pose(),[0.33,0.52,0.55]), {
      directionalShadow: {direction:[-0.58,0.55,0.22],radiance:[3.20,2.64,1.94],coverage:{center:[0,0.5,0],radius:13}},
      directLights:[galleryLight[1]],
    });
    meter.value = count + ' skinned foxes · ' + clip.name;
  }, () => { void render.dispose(); });
}
