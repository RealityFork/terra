import { addAssets, box, camera, frame, orbit, part, project, renderer, size, sphere, surface, transform,
  type V3 } from './common.ts';
import { brass, displayPlinth, exhibitBytes, exhibitionFloor, floorCredit, galleryDark, galleryLight, modelCredit } from './exhibit.ts';
import { makeSpotScene } from './spot-scene.ts';
import type { View } from './ui.ts';

const plaster = surface([0.14,0.23,0.23],0.84);
const rib = surface([0.25,0.31,0.30],0.60);
const liner = surface([0.047,0.063,0.074],0.72);
const ivory = surface([0.66,0.58,0.43],0.55);

function backdrop() {
  return [
    part(box,plaster,[0,3.0,-3.95],[14,6.0,0.18]),
    ...[-3.9,-2.6,-1.3,0,1.3,2.6,3.9].map(x=>part(box,rib,[x,3.0,-3.79],[0.045,6.00,0.15])),
    part(box,brass,[0,0.26,-3.76],[12,0.025,0.045]),
  ];
}

async function physical(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { mixedScene: { drawCapacity: 64 } });
  const [marble, lion, floor] = await Promise.all([exhibitBytes('marble_bust_01.glb'), exhibitBytes('lion_head.glb'), exhibitionFloor()]);
  const [stage,lamp] = await addAssets(render, [
    [floor,...backdrop(),...displayPlinth(-1.2,-0.21),...displayPlinth(1.20,-0.21)],
    [part(sphere,surface([1,0.77,0.48],0.22,0,[1,0.74,0.36]),[0,0,0],[0.14,0.14,0.14])],
  ]);
  const stone = await render.loadSceneAsset('marble', { kind:'glb', bytes:marble });
  const wood = await render.loadSceneAsset('carving', { kind:'glb', bytes:lion });
  const [,lampHandle] = render.applySceneInstanceChanges({ creates: [
    {id:'room',asset:stage!}, {id:'lamp',asset:lamp!},
    {id:'stone',asset:stone,worldMatrix:transform([-1.2,0.84,-0.21],[2.24,2.24,2.24],-0.10)},
    {id:'wood',asset:wood,worldMatrix:transform([1.2,0.84,-0.21],[2.35,2.35,2.35],0.12)},
  ] });
  const power = view.range('Radiant intensity',0,160,58,1);
  const distance = view.range('Lamp distance (m)',1.0,7.5,2.4,0.05);
  const tone = view.choice('Light color',['Warm white','Neutral white','Cool white']);
  const readout = view.output();
  const pose = orbit(canvas,[0,1.02,-0.26],6.34,0.06,0.25);
  let sweep = true;
  let angle = -0.20;
  view.button('Pause sweep', button => { sweep=!sweep; button.textContent=sweep?'Pause sweep':'Resume sweep'; });
  view.hint('Compare marble and carved wood. Move the lamp away to see inverse-square falloff.', modelCredit);
  const credit = document.createElement('a'); credit.href=floorCredit.href; credit.textContent=floorCredit.text; readout.after(credit);
  view.run(async (_time,dt)=>{
    const resize=size(canvas,render); if(resize)await resize;
    if(sweep)angle+=dt*0.56;
    const d=distance.valueAsNumber;
    const position:V3=[Math.sin(angle)*2.02,1.84+d*.14,d-0.10];
    const rgb:V3=tone.selectedIndex===1?[1,1,1]:tone.selectedIndex===2?[0.60,0.78,1]:[1,0.72,0.46];
    const w=power.valueAsNumber;
    render.applySceneInstanceChanges({ updates:[{handle:lampHandle!,worldMatrix:transform(position)}] });
    render.render(frame(pose(),galleryDark),{directLights:[
      {kind:'point',light:{position,intensity:[rgb[0]*w,rgb[1]*w,rgb[2]*w]}},
      {kind:'directional',light:{directionToLight:[0.3,0.73,-0.61],irradiance:[0.19,0.34,0.51]}},
    ]});
    readout.value='Distance to display center: '+Math.hypot(position[0],position[1]-1.35,position[2]+0.21).toFixed(1)+' m';
  },()=>{void render.dispose();});
}

async function reflections(view: View) {
  const {canvas}=view;
  const render=await renderer(canvas,{mixedScene:{drawCapacity:96}});
  const [bust,lion,floor]=await Promise.all([exhibitBytes('marble_bust_01.glb'),exhibitBytes('lion_head.glb'),exhibitionFloor(12,13,[0,0,1.5])]);
  const plane=-2.10, back=plane-0.06;
  const [scene,reflectedStand]=await addAssets(render,[[floor,
    ...displayPlinth(-0.95,-0.05,0.70),...displayPlinth(1.25,0.46,0.62),
    part(box,plaster,[-4.35,2.82,back],[4.7,5.64,0.20]),part(box,plaster,[4.35,2.82,back],[4.7,5.64,0.20]),
    part(box,plaster,[0,4.25,back],[5.0,2.80,0.20]),part(box,plaster,[0,0.14,back],[5,0.28,0.20]),
    ...[-2.05,2.05].map(x=>part(box,brass,[x,1.56,plane],[0.075,2.60,0.07])),
    ...[0.27,2.85].map(y=>part(box,brass,[0,y,plane],[4.17,0.065,0.07])),
    part(box,liner,[0,1.75,-6.95],[12,3.5,0.22]),
  ],[...displayPlinth(-0.95,-0.05,0.70),...displayPlinth(1.25,0.46,0.62)]]);
  const marble=await render.loadSceneAsset('marble',{kind:'glb',bytes:bust});
  const carving=await render.loadSceneAsset('carving',{kind:'glb',bytes:lion});
  const models=[{id:'marble',asset:marble,p:[-0.95,0.75,-0.05] as V3,scale:2.12,heading:0.19},
    {id:'carved',asset:carving,p:[1.25,0.67,0.46] as V3,scale:2.20,heading:-0.50}];
  const handles=render.applySceneInstanceChanges({creates:[
    {id:'room',asset:scene!},
    ...models.map(({id,asset,p,scale,heading})=>({id,asset,worldMatrix:transform(p,[scale,scale,scale],heading)})),
  ]});
  const mirrors=render.applySceneInstanceChanges({creates:[
    {id:'mirror-plinths',asset:reflectedStand!,worldMatrix:transform([0,0,2*plane],[1,1,-1])},
    ...models.map(({id,asset,p,scale,heading})=>({id:'mirror-'+id,asset,
      worldMatrix:transform([p[0],p[1],2*plane-p[2]],[scale,scale,-scale],-heading)})),
  ]});
  let visible=true;
  view.button('Hide reflection',button=>{
    visible=!visible;
    button.textContent=visible?'Hide reflection':'Show reflection';
    render.applySceneInstanceChanges({updates:[
      {handle:mirrors[0]!,worldMatrix:transform([0,visible?0:-15,2*plane],[1,1,-1])},
      ...models.map(({p,scale,heading},i)=>({handle:mirrors[i+1]!,
        worldMatrix:transform([p[0],p[1]+(visible?0:-15),2*plane-p[2]],[scale,scale,-scale],-heading)})),
    ]});
  });
  const pose=orbit(canvas,[0,1.30,-0.77],6.67,0.10,0.21);
  view.hint('Orbit the display and watch both sculptures move inside the framed mirror.', modelCredit);
  view.run(async time=>{
    const resize=size(canvas,render); if(resize)await resize;
    const angle=Math.sin(time*0.43)*0.24;
    render.applySceneInstanceChanges({updates:models.flatMap(({p,scale,heading},i)=>[
      {handle:handles[i+1]!,worldMatrix:transform(p,[scale,scale,scale],heading+angle)},
      {handle:mirrors[i+1]!,worldMatrix:transform([p[0],p[1]+(visible?0:-15),2*plane-p[2]],[scale,scale,-scale],-heading-angle)},
    ])});
    render.render(frame(pose(),galleryDark),{directLights:galleryLight});
  },()=>{void render.dispose();});
}

async function lensFlare(view: View) {
  const {canvas,overlay}=view;
  const render=await renderer(canvas,{
    gltfPunctualLights:true, directionalShadow:{mapSize:1024}, spotShadow:{mapSize:2048},
    hdrBloom:{intensity:0.34,threshold:0.72,knee:0.2,radius:3},
  });
  const source:V3=[0.64,2.14,-3.55];
  const sourceDiameter=0.32;
  const disk=surface([1,0.76,0.42],0.4,0,[1,0.64,0.27]);
  const buttresses=[[-2.5,-1.65],[-0.68,-2.75],[1.37,-2.06],[2.89,-1.33]] as const;
  const arch=[
    part(box,liner,[0,-0.14,0],[14,0.28,13]),
    ...displayPlinth(-0.55,-0.24,0.58),
    ...buttresses.flatMap(([x,z])=>[
      part(box,plaster,[x,1.42,z],[0.45,2.84,0.53]),
      part(box,ivory,[x,2.56,z],[0.54,0.12,0.59]),
      part(box,brass,[x,2.46,z],[0.46,0.024,0.54]),
    ]),
    part(box,plaster,[0.17,3.06,-2.05],[6.0,0.44,0.52]),
    part(sphere,disk,source,[sourceDiameter,sourceDiameter,sourceDiameter]),
  ];
  const scene=makeSpotScene(await exhibitBytes('lion_head.glb'),arch,transform([-0.55,.63,-0.24],[2.65,2.65,2.65],0.26),{
    position:source, target:[0,1.10,-0.24], color:[1,0.53,0.26],
    intensity:66, range:14, innerConeAngle:0.55, outerConeAngle:1.02,
  });
  await render.setScene(scene.bytes);
  // The emitter is the final mesh in the assembled GLB. Pick it by identity.
  const emitter = render.getInstances().at(-1)!.nodeIndex;
  const fill = { direction:[-0.38,0.62,0.49], radiance:[0.34,0.54,0.73] } as const;
  const sampleOffsets = [[0,0],[1,0],[-1,0],[0,1],[0,-1]] as const;
  const optics=[
    [0,400,220,'radial-gradient(ellipse,#ffd49684,transparent 65%)'],
    [0,520,10,'radial-gradient(ellipse,#ffce9bd9,transparent 65%)'],
    [0,9,245,'radial-gradient(ellipse,#ffedb386,transparent 68%)'],
    [0.21,50,50,'radial-gradient(circle,#fde2a452,transparent 63%)'],
    [0.56,62,62,'radial-gradient(circle,transparent 38%,#de976359 52%,transparent 70%)'],
    [0.78,25,25,'radial-gradient(circle,#d9ee968d,transparent 66%)'],
    [1.24,108,108,'radial-gradient(circle,transparent 39%,#6cae9754 51%,transparent 67%)'],
    [1.53,43,43,'radial-gradient(circle,#b39ce776,transparent 66%)'],
    [1.81,175,175,'radial-gradient(circle,transparent 45%,#cb746f3d 54%,transparent 69%)'],
  ] as const;
  const elements=optics.map(([,width,height,gradient])=>{
    const glow=document.createElement('i');
    glow.style.cssText='position:absolute;transform:translate(-50%,-50%);width:'+width+'px;height:'+height+'px;background:'+gradient;
    overlay.append(glow);
    return glow;
  });
  overlay.style.mixBlendMode='screen';
  const readout=view.output();
  const play=view.choice('Camera',['Automatic sweep','Manual orbit']);
  const manual=orbit(canvas,[0,1.3,-1.0],8.1,-0.15,0.22);
  let angle=0.62,intensity=0;
  view.hint('Watch the ghost images fade when the sun moves behind the stone piers from the camera’s viewpoint.', modelCredit);
  view.run(async (_time,dt)=>{
    const resize=size(canvas,render); if(resize)await resize;
    angle+=dt*0.60;
    const eye:V3=[Math.sin(angle)*4.68,2.03,6.3];
    const p=play.selectedIndex===0?camera(eye,[0,1.46,-1.33],canvas.width/canvas.height,0.78):manual();
    const screen=project(canvas,p.clip,source);
    const off=screen.w<=0||screen.x<0||screen.x>canvas.clientWidth||screen.y<0||screen.y>canvas.clientHeight;
    let exposed=0;
    if(!off) {
      const spread=sourceDiameter*0.35;
      for(const [x,y] of sampleOffsets) {
        const direction=source.map((coordinate,i)=>coordinate-p.eye[i]!+spread*(x*p.view[4*i]!+y*p.view[4*i+1]!));
        const hit=render.pickRay(p.eye,direction);
        if(hit?.nodeIndex===emitter) exposed++;
      }
    }
    const visible=(exposed/sampleOffsets.length)**2;
    intensity=Math.min(visible,intensity+(visible-intensity)*(1-Math.exp(-dt*12)));
    for(const [i,element] of elements.entries()){
      const [shift]=optics[i]!;
      element.style.left=screen.x+(canvas.clientWidth/2-screen.x)*shift+'px';
      element.style.top=screen.y+(canvas.clientHeight/2-screen.y)*shift+'px';
      element.style.opacity=intensity.toFixed(3);
    }
    readout.value=off?'Sun outside view':exposed===0?'Sun occluded':exposed===sampleOffsets.length?'Sun visible':'Sun partly occluded';
    const result=await render.renderWithMixedShadows(frame(p,[0.009,0.024,0.035]),fill,{spotNodeIndex:scene.spotNodeIndex});
    if(result.mode!=='mixed-shadow')throw new Error(result.reason??'Lens flare shadow unavailable');
  },()=>{void render.dispose();});
}

export function mountLighting(view: View, demo: 'physical-lights' | 'spotlight' | 'reflections' | 'lens-flare') {
  if (demo==='physical-lights') return physical(view);
  if (demo==='spotlight') return import('./shadow-sculpture.ts').then(module => module.mountShadowSculpture(view));
  if (demo==='reflections') return reflections(view);
  return lensFlare(view);
}
