import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {createStaticWorldGiTemporal} from '../src/terra/renderer/static/static-renderer-world-gi-temporal.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const c=document.createElement('canvas');c.width=image.width;c.height=image.height;const x=c.getContext('2d',{willReadFrequently:true});if(!x)throw Error('2D unavailable');
 x.drawImage(image,0,0);return Array.from(x.getImageData(Math.floor(image.width/2),Math.floor(image.height/2),1,1).data).slice(0,3).map(linear);}finally{image.close();}}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:TerraStaticGlbRenderer|undefined,temporal:Awaited<ReturnType<typeof createStaticWorldGiTemporal>>|undefined,status='fail',message='';
 const buffers:GPUBuffer[]=[],pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+90000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
   maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024,temporal:{maxFrames:4}}});
  try{renderer=await wait(opening,'renderer');}catch(error){retirements.push(opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
  const r=renderer,d=r.device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const make=(size:number,usage:GPUBufferUsageFlags)=>{const b=d.createBuffer({size,usage});buffers.push(b);return b;};
  const records=make(160,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC);
  const target=make(32,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
  const temporalOpening=createStaticWorldGiTemporal(d,{records,output:target,count:2,stride:5,maxFrames:4,isCurrent:()=>true,
   raceDeviceLoss:<T>(p:Promise<T>)=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  try{temporal=await wait(temporalOpening,'temporal pipeline');}catch(error){retirements.push(temporalOpening.then(late=>late.dispose(),()=>undefined));throw error;}
  async function controlled(frame:number,reset:boolean,a:readonly number[],b:readonly number[]){
   const input=new Float32Array(40);input.set([0,0,1],4);input.set([0,0,1],24);input.set(a,16);input.set(b,36);
   d.queue.writeBuffer(records,0,input);const read=make(48,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
   const encoder=d.createCommandEncoder();temporal!.before(encoder,frame,reset);temporal!.after(encoder);
   encoder.copyBufferToBuffer(target,0,read,0,32);encoder.copyBufferToBuffer(records,48,read,32,16);d.queue.submit([encoder.finish()]);
   await wait(read.mapAsync(GPUMapMode.READ),'temporal readback');let values:number[];
   try{values=Array.from(new Float32Array(read.getMappedRange().slice(0)));}finally{read.unmap();}
   return values;
  }
  const first=await controlled(0,true,[1,0,0,1],[.2,.4,.6,1]);
  const second=await controlled(1,false,[0,1,0,1],[.4,.4,.2,1]);
  const invalid=await controlled(2,false,[0,0,0,2],[.9,.9,.9,1]);
  const recovered=await controlled(3,false,[0,0,1,1],[.8,.2,.2,1]);
  const reset=await controlled(0,true,[.3,.2,.1,1],[.1,.2,.3,1]);
  const close=(a:number,b:number)=>Math.abs(a-b)<1e-5;
  if(!close(second[0]!,.5)||!close(second[1]!,.5)||!close(second[4]!,.3)||!close(second[5]!,.4)||!close(second[6]!,.4))
   throw Error('temporal mean failed '+JSON.stringify(second));
  if([0,4].some(i=>invalid[i]!==0||invalid[i+1]!==0||invalid[i+2]!==0||invalid[i+3]!==2))
   throw Error('global invalid reset failed '+JSON.stringify(invalid));
  if(!close(recovered[2]!,1)||!close(recovered[4]!,.8)||!close(reset[0]!,.3))throw Error('history reset failed');
  if(Math.hypot(first[8]!-second[8]!,first[9]!-second[9]!,first[10]!-second[10]!)<.05)throw Error('sample direction did not change');
  await wait(temporal.dispose(),'controlled temporal dispose');temporal=undefined;
  await wait(r.setScene(publicWorldGiBounceFixture()),'scene');await wait(r.prepareWorldGiScene(),'BVH');await wait(r.prepareWorldGiBounceGpu(),'bounce owner');
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
  const direction=[0,-Math.SQRT1_2,-Math.SQRT1_2] as const;
  async function draw(power:number){r.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[power,power,power]});
   await wait(d.queue.onSubmittedWorkDone(),'frame fence');return wait(capture(),'frame PNG');}
  const firstImage=await draw(4),sequence=[firstImage];for(let i=0;i<3;i++)sequence.push(await draw(4));
  const off=await draw(0),restart=await draw(4);
  await wait(r.setScene(publicWorldGiBounceFixture()),'scene reinstall');await wait(r.prepareWorldGiScene(),'BVH rebuild');await wait(r.prepareWorldGiBounceGpu(),'bounce rebuild');
  const reinstalled=await draw(4);
  const diff=(a:number[],b:number[])=>Math.max(...a.map((x,i)=>Math.abs(x-b[i]!)));
  if(Math.max(...firstImage)<.01||Math.max(...off)>.01||diff(firstImage,restart)>.002||diff(restart,reinstalled)>.002)
   throw Error('public temporal light/scene reset failed '+JSON.stringify({firstImage,off,restart,reinstalled}));
  if(Math.max(...sequence.slice(1).map(x=>diff(firstImage,x)))<.002)throw Error('public temporal accumulation did not change image '+JSON.stringify(sequence));
  await wait(d.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({first:first.slice(0,8),second:second.slice(0,8),invalid:invalid.slice(0,8),recovered:recovered.slice(0,8),
   direction0:first.slice(8,11),direction1:second.slice(8,11),sequence,off,restart,reinstalled,
   scope:'synthetic 2-patch GPU temporal + public single BVH, capped 4 frames, PNG center→linear; no denoise/performance claim'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(temporal)await temporal.dispose();if(renderer){try{await renderer.device.queue.onSubmittedWorkDone();}catch{await renderer.device.lost.catch(()=>undefined);}
  for(const b of buffers)try{b.destroy();}catch{}await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
