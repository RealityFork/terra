import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {multiTexturedFixture} from './terra-public-world-gi-multi-textured-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;const c=scratch.getContext('2d',{willReadFrequently:true});if(!c)throw Error('2D unavailable');
 c.drawImage(image,0,0);return Array.from(c.getImageData(Math.floor(image.width/2),Math.floor(image.height/2),1,1).data).slice(0,3).map(linear);}finally{image.close();}}
async function texturePng(){const scratch=document.createElement('canvas');scratch.width=4;scratch.height=1;const c=scratch.getContext('2d');if(!c)throw Error('2D unavailable');
 const data=c.createImageData(4,1);data.data.set([128,64,32,255,64,128,64,255,192,64,128,255,32,32,32,255]);c.putImageData(data,0,0);
 const blob=await new Promise<Blob>((resolve,reject)=>scratch.toBlob(b=>b?resolve(b):reject(Error('texture PNG unavailable')),'image/png'));return new Uint8Array(await blob.arrayBuffer());}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+90000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}const png=await wait(texturePng(),'texture');
  async function open(multi:boolean){const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',textureTransform:'base-mr-uv0',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
   maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024,
    ...(multi?{multiRange:{maxTrianglesPerRange:1,maxRanges:4,maxGpuBuffers:28}}:{})}});
   let r:TerraStaticGlbRenderer;try{r=await wait(opening,'renderer');}catch(error){retirements.push(opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   renderer=r;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));return r;
  }
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
  const direction=[0,-Math.SQRT1_2,-Math.SQRT1_2] as const;
  async function setup(r:TerraStaticGlbRenderer,bytes:Uint8Array,expectedRanges?:number){
   await wait(r.setScene(bytes),'scene');await wait(r.prepareWorldGiScene(),'BVH');
   if(r.worldGiStatus.state!=='ready'||(expectedRanges!==undefined&&r.worldGiStatus.rangeCount!==expectedRanges))throw Error('BVH coverage '+JSON.stringify(r.worldGiStatus));
   await wait(r.prepareWorldGiBounceGpu(),'world bounce preparation');
  }
  async function draw(r:TerraStaticGlbRenderer,power:number,gi:boolean){
   const irradiance=[power,power,power] as const;if(gi)r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance});
   else r.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance}}]});
   await wait(r.device.queue.onSubmittedWorkDone(),'fence');
   if(gi){let diag=r.worldGiBounceDiagnostics;for(let i=0;i<100&&diag?.coverage==='unknown';i++){await wait(new Promise<void>(resolve=>setTimeout(resolve,0)),'diagnostic');diag=r.worldGiBounceDiagnostics;}
    if(!diag||diag.coverage!=='complete')throw Error('bounce diagnostic '+JSON.stringify(diag));}
   return wait(capture(),'PNG');
  }
  const delta=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]!);
  const scene=multiTexturedFixture(png);
  const single=await open(false);await setup(single,scene);const singleDirect=await draw(single,4,false),singleGi=await draw(single,4,true),singleIndirect=delta(singleGi,singleDirect);
  await wait(single.dispose(),'single disposal');single.device.destroy();renderer=undefined;
  const multi=await open(true);await setup(multi,scene,3);const direct=await draw(multi,4,false),gi=await draw(multi,4,true),indirect=delta(gi,direct);
  const offDirect=await draw(multi,0,false),offGi=await draw(multi,0,true),off=delta(offGi,offDirect);
  const parity=Math.max(...indirect.map((v,i)=>Math.abs(v-singleIndirect[i]!)));
  if(parity>.003||Math.max(...indirect)<.005||Math.max(...off.map(Math.abs))>.01)throw Error('single/multi/light parity '+JSON.stringify({indirect,singleIndirect,parity,off}));
  await setup(multi,multiTexturedFixture(png,{donorMaterial:false}),3);
  const changedDirect=await draw(multi,4,false),changedGi=await draw(multi,4,true),changed=delta(changedGi,changedDirect);
  if(Math.abs(indirect[1]!-changed[1]!)<.005)throw Error('donor material control failed '+JSON.stringify({indirect,changed}));
  async function blocker(blocked:boolean){await setup(multi,multiTexturedFixture(png,{blocker:blocked?'on':'off'}),4);
   const direct=await draw(multi,4,false),gi=await draw(multi,4,true);return delta(gi,direct);}
  const openBlocker=await blocker(false),closedBlocker=await blocker(true);
  if(Math.max(...openBlocker)<.005||Math.max(...openBlocker.map((v,i)=>v-closedBlocker[i]!))<.005)throw Error('shadow blocker failed '+JSON.stringify({openBlocker,closedBlocker}));
  await wait(multi.setScene(multiTexturedFixture(png,{blocker:'on',blockerCopies:2})),'incomplete scene');
  let incompleteError='';try{await wait(multi.prepareWorldGiScene(),'incomplete BVH');}catch(error){incompleteError=String(error);}
  const incompleteStatus=multi.worldGiStatus;
  if(!/incomplete.*coverage/i.test(incompleteError)||incompleteStatus.state!=='unavailable'||!/incomplete.*coverage/i.test(incompleteStatus.reason??''))
   throw Error('expected incomplete geometry coverage rejection '+JSON.stringify({incompleteError,incompleteStatus}));
  await wait(multi.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({singleIndirect,indirect,parity,off,changed,openBlocker,closedBlocker,incomplete:multi.worldGiStatus,
   scope:'one synthetic glTF, original donor triangle 1, 3/4 ranges, two materials, center PNG→linear; no general fidelity/performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);const retired=await Promise.allSettled(retirements);if(retired.some(r=>r.status==='rejected'))throw Error('late retirement failed');if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
