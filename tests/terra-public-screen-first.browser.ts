import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const linear=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
// Identical geometry and material; reversed single-sided blocker preserves bounds.
function blockerFixture(blocked:boolean):Uint8Array {
 const block=blocked?[-.3,-.9,.8,.3,-.9,.8,0,-.6,.8]:[-.3,-.9,.8,0,-.6,.8,.3,-.9,.8];
 const arrays=[new Float32Array([-1,-.7,0,1,-.7,0,0,1.4,0]),new Float32Array([0,0,1,0,0,1,0,0,1]),
  new Float32Array([-.4,-.85,1,0,-.05,1,.4,-.85,1]),new Float32Array([0,0,-1,0,0,-1,0,0,-1]),
  new Float32Array(block),new Float32Array([0,0,blocked?1:-1,0,0,blocked?1:-1,0,0,blocked?1:-1])];
 const binary=new Uint8Array(arrays.reduce((s,a)=>s+a.byteLength,0));let offset=0;
 const bufferViews=arrays.map(a=>{const view={buffer:0,byteOffset:offset,byteLength:a.byteLength};binary.set(new Uint8Array(a.buffer),offset);offset+=a.byteLength;return view;});
 const accessors=arrays.map((_,i)=>({bufferView:i,componentType:5126,count:3,type:'VEC3',...(i===0?{min:[-1,-.7,0],max:[1,1.4,0]}:i===2?{min:[-.4,-.85,1],max:[.4,-.05,1]}:i===4?{min:[-.3,-.9,.8],max:[.3,-.6,.8]}:{})}));
 const doc={asset:{version:'2.0'},buffers:[{byteLength:binary.byteLength}],bufferViews,accessors,
  materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.7,.6,1],metallicFactor:0,roughnessFactor:.9}}],
  meshes:[{primitives:[0,2,4].map(i=>({attributes:{POSITION:i,NORMAL:i+1},material:0}))}],nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0};
 const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+size+binary.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+size);bytes.set(json,20);view.setUint32(20+size,binary.length,true);view.setUint32(24+size,0x004e4942,true);bytes.set(binary,28+size);return bytes;
}
async function capture(){const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const image=await createImageBitmap(blob);try{const scratch=document.createElement('canvas');scratch.width=image.width;scratch.height=image.height;
 const context=scratch.getContext('2d',{willReadFrequently:true});if(!context)throw Error('2D unavailable');context.drawImage(image,0,0);
 return Array.from(context.getImageData(Math.floor(image.width/2),Math.floor(image.height/2),1,1).data).slice(0,3).map(linear);
 }finally{image.close();}}
type PendingApi=TerraStaticGlbRenderer;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:PendingApi|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+90000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();
  if(ms<=0)throw Error(label+' deadline expired');try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const options={directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
   maxSceneCpuBytes:8*1024*1024,maxSceneGpuBytes:8*1024*1024,worldGiBvh:{maxBytes:64*1024*1024,maxPackedBytes:1024*1024,screenFirst:{maxBytes:4*1024*1024}}} as const;
  const opening=createTerraStaticGlbRenderer(canvas,options);
  try{renderer=await wait(opening,'renderer') as PendingApi;}catch(error){retirements.push(opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  // Perspective camera between the opposing receiver/donor planes: both
  // single-sided surfaces face the camera, unlike the original z=+5 view.
  const eye=[3,0,.5] as const, length=Math.hypot(eye[0],eye[2]),zx=eye[0]/length,zz=eye[2]/length;
  const view=new Float32Array([zz,0,zx,0, 0,1,0,0, -zx,0,zz,0, 0,0,-length,1]);
  const inverseView=new Float32Array([zz,0,-zx,0, 0,1,0,0, zx,0,zz,0, ...eye,1]);
  const f=1/Math.tan(Math.PI/6),near=.1,far=20,A=far/(near-far),B=near*far/(near-far);
  const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,A,-1,0,0,B,0]);
  const inverseProjection=new Float32Array([1/f,0,0,0,0,1/f,0,0,0,0,0,1/B,0,0,-1,A/B]);
  const vp=new Float32Array(16);for(let c=0;c<4;c++)for(let row=0;row<4;row++)
   for(let k=0;k<4;k++)vp[c*4+row]+=projection[k*4+row]!*view[c*4+k]!;
  const frame={width:256,height:256,view,inverseView,projection,inverseProjection,viewProjection:vp};
  const directFrame={viewProjectionMatrix:vp,cameraPosition:eye};
  const direction=[0,-Math.SQRT1_2,-Math.SQRT1_2] as const;
  async function install(data:Uint8Array,checkReplacement=false){await wait(r.setScene(data),'scene');if(checkReplacement){let rejected=false;try{r.renderWithScreenFirstWorldGiGpu(frame,{directionToLight:direction,irradiance:[4,4,4]},{stepLength:.02,thickness:.08,maxSteps:64});}catch(e){rejected=/owner unavailable/i.test(String(e));}if(!rejected)throw Error('scene replacement did not invalidate hybrid owner');}const end=performance.now()+5000;while(true){try{await wait(r.prepareWorldGiScene(),'BVH');break;}catch(e){
   if(!/World GI BVH is already prepared or retiring/.test(String(e))||r.worldGiStatus.state==='ready'||performance.now()>=end)throw e;
   await wait(new Promise<void>(resolve=>setTimeout(resolve,10)),'BVH retirement retry');
  }}if(r.worldGiStatus.state!=='ready')throw Error('BVH unavailable');await wait(r.prepareWorldGiBounceGpu(),'hybrid prepare');}
  async function diagnostics(){return wait((async()=>{const end=performance.now()+5000;while(performance.now()<end){const d=r.worldGiBounceDiagnostics;if(d?.coverage!=='unknown'&&d?.branchCounts)return d;await new Promise<void>(resolve=>setTimeout(resolve,10));}throw Error('fresh branch diagnostics unavailable');})(),'branch diagnostics');}
  async function direct(power:number){r.render(directFrame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance:[power,power,power]}}]});await wait(r.device.queue.onSubmittedWorkDone(),'direct fence');return wait(capture(),'direct PNG');}
  async function hybrid(power:number,trace:{stepLength:number;thickness:number;maxSteps:number},activeFrame=frame){
   r.renderWithScreenFirstWorldGiGpu(activeFrame,{directionToLight:direction,irradiance:[power,power,power]},trace);
   await wait(r.device.queue.onSubmittedWorkDone(),'hybrid fence');const rgb=await wait(capture(),'hybrid PNG'),diag=await diagnostics();if(diag.coverage!=='complete'||diag.invalidSamples!==0)throw Error('hybrid coverage incomplete '+JSON.stringify(diag));return {rgb,diag};
  }
  const screenTrace={stepLength:.02,thickness:.08,maxSteps:64},fallbackTrace={stepLength:.001,thickness:.001,maxSteps:1};
  await install(publicWorldGiBounceFixture());
  const directOn=await direct(4),screen=await hybrid(4,screenTrace),world=await hybrid(4,fallbackTrace),directOff=await direct(0),off=await hybrid(0,screenTrace);
  const indirect=screen.rgb.map((v,i)=>v-directOn[i]!),worldIndirect=world.rgb.map((v,i)=>v-directOn[i]!),offDelta=off.rgb.map((v,i)=>v-directOff[i]!);
  if(!screen.diag.branchCounts||screen.diag.branchCounts.screen<1||!world.diag.branchCounts||world.diag.branchCounts.world<1||screen.diag.coverage!=='complete'||world.diag.coverage!=='complete')
   throw Error('screen/world branch control failed '+JSON.stringify({screen,world}));
  if(Math.max(...indirect)<.01||Math.max(...worldIndirect)<.01||Math.max(...offDelta.map(Math.abs))>.01)throw Error('isolated indirect control failed '+JSON.stringify({directOn,screen,world,directOff,off,indirect,worldIndirect,offDelta}));
  canvas.width=128;canvas.height=128;const resizedFrame={...frame,width:128,height:128};let resizeRejected=false;
  try{r.renderWithScreenFirstWorldGiGpu(resizedFrame,{directionToLight:direction,irradiance:[4,4,4]},screenTrace);}catch(e){resizeRejected=/viewport.*(changed|mismatch)/i.test(String(e));}
  if(!resizeRejected)throw Error('resize did not reject stale attachments');
  await wait(r.resetWorldGiBounceGpu(),'reset after resize');await wait(r.prepareWorldGiBounceGpu(),'prepare resized');const resized=await hybrid(4,fallbackTrace,resizedFrame);
  if(!resized.diag.branchCounts?.world)throw Error('resized world fallback missing');
  canvas.width=256;canvas.height=256;
  async function blocker(blocked:boolean){await install(blockerFixture(blocked),true);const directImage=await direct(4),image=await hybrid(4,screenTrace);return {directImage,image,indirect:image.rgb.map((v,i)=>v-directImage[i]!)};}
  const open=await blocker(false),blocked=await blocker(true);
  if(Math.max(...open.indirect)<.005||Math.max(...open.indirect.map((x,i)=>x-blocked.indirect[i]!))<.005)throw Error('blocker did not suppress indirect '+JSON.stringify({open,blocked}));
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({screen,world,off,resized,resizeRejected,directOn,directOff,indirect,worldIndirect,offDelta,open,blocked,
   scope:'public synthetic factor-only glTF, 2/3 triangles; center PNG→linear, screen branch/fallback diagnostics; no general fidelity/performance or Sponza claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
