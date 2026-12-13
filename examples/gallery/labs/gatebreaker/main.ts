import { createApp, type Scope } from '@realityfork/terra/runtime';
import { createKeyboardInput, createPhysicsModule } from '@realityfork/terra';
import { duration, waves } from './layout.ts';
import { createPresentation } from './presentation.ts';
import { createSession, type Controls, type GateSession, type Impact } from './simulation.ts';

const get = <T extends HTMLElement>(id: string) => document.getElementById(id)! as T;
const canvas=document.querySelector('canvas')!;
get<HTMLAnchorElement>('game-recipe').href = new URL('../../../../docs/agent/recipes/game-systems.md?no-inline', import.meta.url).href;
const veil=get<HTMLDivElement>('veil'), action=get<HTMLButtonElement>('action');
const title=get('card-title'), copy=get('card-copy'), kicker=get('card-kicker');
const pauseButton=get<HTMLButtonElement>('pause');
const health=get<HTMLProgressElement>('gate'), chargeBar=get<HTMLProgressElement>('charge');
const healthLabel=get('gate-label'), chargeLabel=get('charge-label'), wave=get('wave'), timer=get('timer');
const alive=get('alive'), defeated=get('defeated'), propHits=get('props'), renderStats=get('render-stats');
const keyboard=createKeyboardInput(window);
const touch=new Set<string>();
const controls:Controls={x:0,z:0,aimX:0,aimZ:0,hasAim:false,charge:false};
const format=new Intl.NumberFormat('en');
const game=document.querySelector<HTMLElement>('.game')!;
let cursor:readonly [number,number]|undefined;
type Screen = 'loading'|'intro'|'playing'|'paused'|'end'|'error';
let screen:Screen='loading';

function panel(stage:Screen, heading:string, instruction:string, button:string) {
  screen=stage;
  const status = get('status');
  status.dataset.state = stage === 'error' || stage === 'loading' ? stage : 'ready';
  status.textContent = instruction;
  veil.hidden=stage==='playing';
  pauseButton.disabled=stage!=='playing';
  action.disabled=stage==='loading'||stage==='error';
  kicker.textContent=stage==='end' ? 'Raid report' : 'Gate defense';
  title.textContent=heading;
  copy.textContent=instruction;
  action.textContent=button;
  game.dataset.screen=stage;
}

function fail(error:unknown) {
  console.error(error);
  panel('error','Arena unavailable',error instanceof Error ? error.message : String(error),'Unable to start');
}

async function boot() {
  if (!navigator.gpu) throw new Error('Gatebreaker needs WebGPU. Enable hardware acceleration or return to Casual Arcade.');
  const presentation=await createPresentation(canvas);
  try { await presentation.resize(); }
  catch(error) { await presentation.dispose(); throw error; }
  const app=createApp({fixedStep:1/60,maxFrameDt:.10,maxSubSteps:6,onError:fail});
  app.root.own(presentation,value=>{void value.dispose().catch(console.error);});
  const keyboardHandle=app.use(keyboard.module);
  let session:GateSession;
  let sessionScope:Scope|undefined;
  let lastHud=0, fps=60, renderTime=0;

  const observer=new ResizeObserver(()=>{void presentation.resize().catch(fail);});
  observer.observe(canvas);
  app.root.own(observer,value=>value.disconnect());
  const signal=app.root.signal;

  function reset() {
    sessionScope?.dispose();
    presentation.effects.player.clear();
    touch.clear(); controls.charge=false;
    const scope=app.root.child('run');
    sessionScope=scope;
    const impacts=app.channel<Impact>(scope,'frame');
    session=createSession({app,scope,controls,onImpact:impact=>impacts.publish(impact)});
    impacts.subscribe(scope,impact=>{presentation.effects.impact(impact);return undefined;});
    app.use(createPhysicsModule({id:'gatebreaker-gameplay',requires:[keyboardHandle],step(dt){
      if(keyboard.consumeFixed().pressed.has('Space')) controls.charge=true;
      session.step(dt);
      return undefined;
    }}),{scope});
    lastHud=0;
  }

  function play(newRun: boolean) {
    if(newRun) reset();
    else controls.charge=false;
    panel('playing','','','');
    app.setSimulationPaused(false);
    canvas.focus({preventScroll:true});
  }
  function pause() {
    if(screen!=='playing')return;
    touch.clear();controls.charge=false;
    app.setSimulationPaused(true);
    lastHud=0;
    panel('paused','Paused','The raid will continue from here.','Resume');
    action.focus({preventScroll:true});
  }

  action.addEventListener('click',()=>play(screen!=='paused'),{signal});
  pauseButton.addEventListener('click',pause,{signal});
  const movementKeys=new Set(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowLeft','ArrowDown','ArrowRight']);
  window.addEventListener('keydown',event=>{
    if (event.code==='Escape'&&screen==='playing'){event.preventDefault();pause();return;}
    if (event.code==='Escape'&&screen==='paused'){event.preventDefault();play(false);return;}
    if (screen!=='playing') return;
    if (movementKeys.has(event.code)||event.code==='Space') event.preventDefault();
  },{signal});
  window.addEventListener('blur',()=>{touch.clear();controls.charge=false;},{signal});
  document.addEventListener('visibilitychange',()=>{if(document.hidden) pause();},{signal});
  canvas.addEventListener('pointermove',event=>{
    if(event.pointerType!=='touch') cursor=[event.clientX,event.clientY];
  },{signal});
  canvas.addEventListener('pointerleave',()=>{cursor=undefined;},{signal});
  canvas.addEventListener('pointerdown',event=>{
    if(screen!=='playing'||event.button!==0)return;
    cursor=[event.clientX,event.clientY];
    controls.charge=true;
  },{signal});
  document.querySelectorAll<HTMLButtonElement>('[data-move]').forEach(button=>{
    const direction=button.dataset.move!;
    button.addEventListener('pointerdown',event=>{
      if(screen!=='playing')return;
      event.preventDefault(); cursor=undefined;
      button.setPointerCapture(event.pointerId);touch.add(direction);
    },{signal});
    for(const event of ['lostpointercapture','pointercancel','pointerup']) button.addEventListener(event,()=>touch.delete(direction),{signal});
  });
  get('touch-charge').addEventListener('click',()=>{if(screen==='playing')controls.charge=true;},{signal});

  app.use({id:'gatebreaker-presentation',requires:[keyboardHandle],install({system}){
    system({id:'input and aim',phase:'collect',run(){
      const held=(a:string,b:string,c:string)=>Number(keyboard.isDown(a)||keyboard.isDown(b)||touch.has(c));
      controls.x=held('KeyD','ArrowRight','right')-held('KeyA','ArrowLeft','left');
      controls.z=held('KeyS','ArrowDown','down')-held('KeyW','ArrowUp','up');
      const aim=cursor&&presentation.aim(...cursor);
      controls.hasAim=Boolean(aim);
      if(aim){controls.aimX=aim[0];controls.aimZ=aim[1];}
      return undefined;
    }});
    system({id:'HUD and effects',phase:'frame',run(frame){
      renderTime+=frame.frameDt;
      if(frame.frameDt>0)fps+=(1/frame.frameDt-fps)*.075;
      const stats=session.stats;
      if(screen!=='paused') presentation.effects.player.advance(frame.frameDt);
      if(renderTime>=lastHud || screen==='playing' && stats.outcome!=='playing'){
        lastHud=renderTime+.095;
        health.value=stats.integrity;
        healthLabel.textContent=Math.ceil(stats.integrity)+'%';
        chargeBar.value=stats.chargeFill;
        chargeLabel.textContent=stats.chargeFill>=1?'Ready':((1-stats.chargeFill)*1.58).toFixed(1)+' s';
        wave.textContent='Wave '+stats.wave+' / '+waves.length;
        const left=Math.max(0,Math.ceil(duration-stats.time));
        timer.textContent='0:'+String(left).padStart(2,'0');
        alive.textContent=format.format(stats.alive);
        defeated.textContent=format.format(stats.defeated);
        propHits.textContent=format.format(stats.cartHits);
        renderStats.textContent='Terra WebGPU · '+Math.round(fps)+' FPS · '+presentation.stats.poseCount+' GPU poses';
        game.dataset.wave=String(stats.wave); game.dataset.time=stats.time.toFixed(2);
        game.dataset.alive=String(stats.alive); game.dataset.defeated=String(stats.defeated);
      }
      if(screen==='playing' && stats.outcome!=='playing') {
        controls.charge=false;
        const won=stats.outcome==='won';
        panel('end',won?'Gate held':'Gate lost',
          format.format(stats.defeated)+' knockouts · '+format.format(stats.cartHits)+' prop hits · '+Math.ceil(stats.integrity)+'% gate integrity.',
          'Play again');
      }
      return undefined;
    }});
    system({id:'extract ECS to GPU instances',phase:'extract',run(){
      presentation.extract(session,renderTime);return undefined;
    }});
    system({id:'draw arena',phase:'render',run(){presentation.draw();return undefined;}});
    return undefined;
  }});

  reset();
  app.setSimulationPaused(true);
  panel('intro','Gatebreaker','Hold the gate through three waves. Charge a crowd directly, or send a siege cart through the front line.','Enter the arena');
  app.start();
  window.addEventListener('pagehide',event=>{if(!event.persisted)app.dispose();},{signal});
}

void boot().catch(fail);
