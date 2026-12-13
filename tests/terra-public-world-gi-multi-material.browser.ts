import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;
 const context=scratch.getContext('2d',{willReadFrequently:true});if(!context)throw Error('2D capture unavailable');context.drawImage(image,0,0);
 return Array.from(context.getImageData(Math.floor(image.width/2),Math.floor(image.height/2),1,1).data).slice(0,3).map(linear);
 }finally{image.close();}}
async function texturePng(){const scratch=document.createElement('canvas');scratch.width=4;scratch.height=1;const c=scratch.getContext('2d');if(!c)throw Error('2D texture unavailable');
 const data=c.createImageData(4,1);data.data.set([128,64,32,255,64,128,64,255,192,64,128,255,32,32,32,255]);c.putImageData(data,0,0);
 const blob=await new Promise<Blob>((resolve,reject)=>scratch.toBlob(b=>b?resolve(b):reject(Error('texture PNG unavailable')),'image/png'));return new Uint8Array(await blob.arrayBuffer());}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+90000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const png=await wait(texturePng(),'texture');
  const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',textureTransform:'base-mr-uv0',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
   maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024}});
  try{renderer=await wait(opening,'renderer');}catch(error){retirements.push(opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
  const direction=[0,-Math.SQRT1_2,-Math.SQRT1_2] as const;
  async function setup(control:{offset?:number;donorUv?:number;donorMaterial?:boolean}){
   await wait(r.setScene(worldGiTexturedFixture(png,control)),'scene');
   await wait(r.prepareWorldGiScene(),'BVH');await wait(r.prepareWorldGiBounceGpu(),'textured world bounce preparation');
  }
  async function draw(power:number,gi:boolean){
   const irradiance=[power,power,power] as const;
   if(gi)r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance});
   else r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'fence');
   if(gi){let diag=r.worldGiBounceDiagnostics;for(let i=0;i<100&&diag?.coverage==='unknown';i++){await wait(new Promise<void>(resolve=>setTimeout(resolve,0)),'diagnostic');diag=r.worldGiBounceDiagnostics;}
    if(!diag||diag.coverage!=='complete')throw Error('world bounce diagnostic not complete: '+JSON.stringify(diag));}
   return wait(capture(),'PNG');
  }
  async function directTextureProbe(){
   r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:[0,0,1],irradiance:[2,2,2]}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'texture probe fence');return wait(capture(),'texture probe PNG');
  }
  await setup({donorMaterial:true});const transformedDirectTexture=await directTextureProbe();
  const directOn=await draw(4,false),bounceOn=await draw(4,true),directOff=await draw(0,false),bounceOff=await draw(0,true);
  const delta=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]!);
  const indirect=delta(bounceOn,directOn),offDelta=delta(bounceOff,directOff);
  if(Math.max(...indirect)<.005||Math.max(...offDelta.map(Math.abs))>.01)throw Error('isolated bounce control failed '+JSON.stringify({directOn,bounceOn,directOff,bounceOff,indirect,offDelta}));
  await setup({offset:0,donorMaterial:true});const plainDirectTexture=await directTextureProbe();
  if(Math.abs(transformedDirectTexture[0]!-plainDirectTexture[0]!)<.01)throw Error('direct raster texture transform is not visible '+JSON.stringify({transformedDirectTexture,plainDirectTexture}));
  const directNoTransform=await draw(4,false),bounceNoTransform=await draw(4,true),noTransform=delta(bounceNoTransform,directNoTransform);
  await setup({});const directWrongDonor=await draw(4,false),bounceWrongDonor=await draw(4,true),wrongDonor=delta(bounceWrongDonor,directWrongDonor);
  if(Math.abs(indirect[1]!-noTransform[1]!)<.005||Math.abs(indirect[1]!-wrongDonor[1]!)<.005)
   throw Error('material/transform controls did not affect isolated indirect '+JSON.stringify({indirect,noTransform,wrongDonor}));
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({directOn,bounceOn,directOff,bounceOff,indirect,offDelta,noTransform,wrongDonor,
   transformedDirectTexture,plainDirectTexture,scope:'one synthetic 2-triangle glTF, two materials and 4x1 PNG; public GPU-only UV0 + KHR transform; center PNG→linear; no general quality/performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);const retired=await Promise.allSettled(retirements);if(retired.some(r=>r.status==='rejected'))throw Error('late retirement failed');if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
