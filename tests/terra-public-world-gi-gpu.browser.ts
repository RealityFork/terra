import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;
 const context=scratch.getContext('2d',{willReadFrequently:true});if(!context)throw Error('2D capture unavailable');context.drawImage(image,0,0);
 return Array.from(context.getImageData(Math.floor(image.width/2),Math.floor(image.height/2),1,1).data).slice(0,3).map(linear);
 }finally{image.close();}}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+60000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
   maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024}});
  try{renderer=await wait(opening,'renderer');}catch(error){retirements.push(opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  await wait(r.setScene(publicWorldGiBounceFixture()),'scene');await wait(r.prepareWorldGiScene(),'BVH');if(r.worldGiStatus.state!=='ready')throw Error('BVH unavailable');
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
  const direction=[0,-Math.SQRT1_2,-Math.SQRT1_2] as const;
  async function draw(power:number,gi:boolean){
   const irradiance=[power,power,power] as const;
   if(gi)await wait(r.renderWithWorldGiBounce(frame,{directionToLight:direction,irradiance}),'world bounce');
   else r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'fence');return wait(capture(),'PNG');
  }
  const directOn=await draw(4,false),bounceOn=await draw(4,true),directOff=await draw(0,false),bounceOff=await draw(0,true);
  await wait(r.prepareWorldGiBounceGpu(),'GPU-only owner');
  async function gpu(power:number){
   r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[power,power,power]});
   if(r.worldGiBounceDiagnostics?.coverage!=='unknown')throw Error('status was not initially unknown');
   await wait(r.device.queue.onSubmittedWorkDone(),'GPU-only fence');
   const image=await wait(capture(),'GPU-only PNG');
   return image;
  }
  const gpuOn=await gpu(4),gpuOff=await gpu(0);
  const maxDelta=Math.max(...gpuOn.map((v,i)=>Math.abs(v-bounceOn[i]!)),...gpuOff.map((v,i)=>Math.abs(v-bounceOff[i]!)));
  if(maxDelta>0.001)throw Error('GPU-only/proof parity failed '+JSON.stringify({gpuOn,gpuOff,bounceOn,bounceOff,maxDelta}));
  const indirect=bounceOn.map((v,i)=>v-directOn[i]!),offDelta=bounceOff.map((v,i)=>v-directOff[i]!);
  if(Math.max(...indirect)<.01||Math.max(...offDelta.map(Math.abs))>.01)throw Error('isolated bounce control failed '+JSON.stringify({directOn,bounceOn,directOff,bounceOff,indirect,offDelta}));
  if(Math.max(...bounceOff)>.015)throw Error('no-light image is not dark');
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({directOn,bounceOn,directOff,bounceOff,gpuOn,gpuOff,maxDelta,indirect,offDelta,diagnostics:r.worldGiBounceDiagnostics,scope:'one synthetic 2-triangle glTF scene, center PNG→linear, single sample, factor-only; no texture/performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);const retired=await Promise.allSettled(retirements);if(retired.some(r=>r.status==='rejected'))throw Error('late retirement failed');if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
