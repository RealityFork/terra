import { renderer, canvasPixels, frame, transform } from '../common.ts';
import type { TerraRenderTarget } from '@realityfork/terra/render';
import modelUrl from '../../assets/ocean/ship.glb?url&no-inline';
import { createSeaSpectrum, shipSpeed } from './spectrum.js';
import { createSpray } from './spray.js';
import { createShipCamera } from './camera.ts';
import { createWater, sunlight, moonlight, type OceanState } from './water.ts';

const scene = document.querySelector<HTMLElement>('#scene')!;
const canvas = scene.querySelector('canvas')!;
const loading = scene.querySelector<HTMLDivElement>('#status')!;
const message=loading.querySelector('p')!;
const seaButtons = [...scene.querySelectorAll<HTMLButtonElement>('[data-sea]')];
const viewButtons = [...scene.querySelectorAll<HTMLButtonElement>('[data-view]')];
const lightButtons = [...scene.querySelectorAll<HTMLButtonElement>('[data-light]')];
const pause = scene.querySelector<HTMLButtonElement>('#pause')!;
const cinema = scene.querySelector<HTMLButtonElement>('#cinema')!;
const restore = scene.querySelector<HTMLButtonElement>('#restore')!;
const sky=[.058,.083,.115] as const;
const sunset=[
  {kind:'directional',light:{directionToLight:sunlight,irradiance:[3.92,1.77,.67]}},
  {kind:'directional',light:{directionToLight:[.34,.62,.71],irradiance:[2.24,1.75,1.35]}},
  {kind:'directional',light:{directionToLight:[-.47,.80,.36],irradiance:[.73,1.01,1.35]}},
] as const;
// Lantern positions are local to the glTF hull. Use the same transform as
// the ship so their pools of light stay attached during pitch and roll.
function nightLights(world:Float32Array){
  const lantern=(x:number,y:number,z:number)=>({
    kind:'point' as const,
    light:{
      position:[0,1,2].map(i=>world[i]!*x+world[i+4]!*y+world[i+8]!*z+world[i+12]!) as [number,number,number],
      intensity:[42,12,2.1] as const,range:8,
    },
  });
  return [
    {kind:'directional',light:{directionToLight:moonlight,irradiance:[1.13,1.96,3.54]}},
    {kind:'directional',light:{directionToLight:[.34,.62,.71],irradiance:[.42,.74,1.23]}},
    lantern(-4.2,7.8,-16.9),lantern(4.2,7.8,-16.9),lantern(0,8.5,-17.9),
    lantern(-1.35,5.1,15.8),lantern(1.35,5.1,15.8),
  ] as const;
}
const states=[.28,1,1.69] as const;

function pressed(buttons: readonly HTMLButtonElement[], active?: HTMLButtonElement) {
  for(const button of buttons)button.setAttribute('aria-pressed',String(button===active));
}
function sprayTexture(device: GPUDevice, mist: boolean) {
  const size=64, pixels=new Uint8Array(size*size*4);
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const v=2*(y+.5)/size-1, u=2*(x+.5)/size-1+.27*v;
    const radius=u*u+v*v*(mist?1.75:1);
    const alpha=Math.max(0,Math.min(1,(1-radius)*1.9))*(mist?Math.exp(-radius*4.3):1);
    const i=4*(y*size+x);
    pixels.set(mist?[188,196,201,Math.round(alpha*255)]:[211,224,234,Math.round(alpha*255)],i);
  }
  const texture=device.createTexture({label:mist?'Windblown sea mist':'Bow droplets',size:[size,size],format:'rgba8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  device.queue.writeTexture({texture},pixels,{bytesPerRow:size*4},[size,size]);
  return texture;
}
function fail(error: unknown) {
  console.error(error);
  scene.dataset.state='error'; loading.dataset.state='error';
  loading.hidden=false;
  message.textContent=error instanceof Error ? error.message : String(error);
}

async function boot() {
  const glb=fetch(modelUrl).then(response=>{
    if(!response.ok)throw Error('The galleon model could not be loaded.');
    return response.arrayBuffer();
  });
  const render=await renderer(canvas,{mixedScene:{drawCapacity:64}}).catch(async error=>{
    await glb.catch(()=>{});
    throw error;
  });
  const controller=new AbortController(), {signal}=controller;
  let mirror: TerraRenderTarget | undefined;
  let water: Awaited<ReturnType<typeof createWater>> | undefined;
  let textures: readonly GPUTexture[]=[];
  let handle=0, closing=false;
  async function dispose() {
    if(closing)return;
    closing=true; controller.abort(); cancelAnimationFrame(handle);
    await render.device.queue.onSubmittedWorkDone().catch(()=>{});
    mirror?.dispose();
    await water?.draw.dispose();
    for(const texture of textures)texture.destroy();
    await render.dispose();
  }
  try {
    const bytes=await glb;
    const asset=await render.loadSceneAsset('galleon',{kind:'glb',bytes});
    const [ship]=render.applySceneInstanceChanges({creates:[{id:'ship',asset}]});
    await render.setHdrExposure(1.16);
    const ocean=await createWater(render.device);
    water=ocean;
    const particles=[sprayTexture(render.device,true),sprayTexture(render.device,false)] as const;
    textures=particles;
    const spectrum=createSeaSpectrum();
    const spray=createSpray(spectrum);
    const camera=createShipCamera(canvas,signal,()=>pressed(viewButtons));
    const state: OceanState={z:0,y:0,pitch:0,roll:0,strength:1,time:0,night:false};
    let world=transform([0,0,0],[1,1,1]);
    const hull={position:{y:0,z:0},rotation:{x:0,z:0}};
    const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
    let targetSea=1, paused=reduced, first=true, last=performance.now();
    function syncPause(){
      pause.textContent=paused?'Resume':'Pause';
      pause.setAttribute('aria-pressed',String(paused));
    }
    syncPause();
    seaButtons.forEach((button,i)=>button.addEventListener('click',()=>{
      targetSea=states[i]!;
      if(paused)state.strength=targetSea;
      pressed(seaButtons,button);
    },{signal}));
    lightButtons.forEach(button=>button.addEventListener('click',()=>{
      state.night=button.dataset.light==='night';
      pressed(lightButtons,button);
    },{signal}));
    viewButtons.forEach((button,i)=>button.addEventListener('click',()=>{
      camera.setPlan(i); pressed(viewButtons,button);
    },{signal}));
    pause.addEventListener('click',()=>{
      paused=!paused; syncPause();
    },{signal});
    function setClean(value:boolean) {
      scene.classList.toggle('clean',value); restore.hidden=!value;
      (value?restore:cinema).focus({preventScroll:true});
    }
    cinema.addEventListener('click',()=>setClean(true),{signal});
    restore.addEventListener('click',()=>setClean(false),{signal});
    window.addEventListener('keydown',event=>{
      if(event.key==='Escape'&&!restore.hidden)setClean(false);
    },{signal});
    window.addEventListener('pagehide',event=>{
      if(!event.persisted)void dispose();
    },{signal});

    async function tick(now:number) {
      if(closing)return;
      try {
        const dt=Math.min(.05,Math.max(0,(now-last)/1000)); last=now;
        const [width,height]=canvasPixels(canvas,1);
        if(!mirror || width!==canvas.width || height!==canvas.height) {
          const before=mirror;
          canvas.width=width;canvas.height=height;
          await render.prepareHdrTarget();
          if(closing)return;
          mirror=render.createRenderTarget(width,height);
          ocean.setMirror(mirror);
          if(before)void render.device.queue.onSubmittedWorkDone().then(()=>before.dispose(),()=>before.dispose());
        }
        if(!paused)state.time+=dt;
        if(!paused)state.strength+=(targetSea-state.strength)*(1-Math.exp(-1.7*dt));
        const changed=spectrum.update(state.time,state.strength,paused?0:dt);
        if(changed) {
          ocean.upload(spectrum.fields);
          state.z=state.time*shipSpeed;
          const {z}=state, heightAt=spectrum.waterHeight;
          const bow=heightAt(0,z+12), stern=heightAt(0,z-12);
          const port=(heightAt(-3.7,z+4)+heightAt(-3.7,z-4))*.5;
          const starboard=(heightAt(3.7,z+4)+heightAt(3.7,z-4))*.5;
          const blend=first||paused ? 1 : 1-Math.exp(-dt*3.1);
          state.y+=((bow+stern+port+starboard)*.25-state.y)*blend;
          state.pitch+=(-Math.atan2(bow-stern,24)*.94-state.pitch)*blend;
          state.roll+=(Math.atan2(starboard-port,7.4)*.76-state.roll)*blend;
          world=transform([0,state.y,z],[1,1,1],0,state.pitch,state.roll);
          render.applySceneInstanceChanges({updates:[{handle:ship!,worldMatrix:world}]});
          hull.position.y=state.y; hull.position.z=z; hull.rotation.x=state.pitch; hull.rotation.z=state.roll;
        }
        const light=state.night ? nightLights(world) : sunset;
        const pose=camera.frame(state.z,dt,width/height,state.time,spectrum.waterHeight,reduced);
        ocean.frame(pose.mirror,pose.mirror,state,true);
        render.render(frame(pose.mirror,sky),{target:mirror,directLights:light,terrain:ocean.draw});
        ocean.frame(pose,pose.mirror,state,false);
        spray.update(paused?0:dt,state.strength,hull,pose.eye);
        const droplets=spray.collect(pose.eye,pose.view,pose.projection[5]!*height/2,particles);
        render.render(frame(pose,sky),{directLights:light,terrain:ocean.draw,sprites:{world:droplets}});
        if(first){
          first=false; loading.hidden=true; loading.dataset.state='ready'; scene.dataset.state='rendered';
        }
        scene.dataset.time=state.time.toFixed(3);
        scene.dataset.sea=state.strength.toFixed(3);
        scene.dataset.pitch=state.pitch.toFixed(3);
        scene.dataset.roll=state.roll.toFixed(3);
        scene.dataset.spray=String(droplets.length);
        handle=requestAnimationFrame(tick);
      } catch(error) { fail(error); await dispose(); }
    }
    handle=requestAnimationFrame(tick);
  } catch(error){await dispose();throw error;}
}
void boot().catch(fail);
