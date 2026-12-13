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
  await wait(r.dispose(),'reference disposal');r.device.destroy();renderer=undefined;
  const multiOpening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
    maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,
    worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024,multiRange:{maxTrianglesPerRange:1,maxRanges:3,maxGpuBuffers:21}}});
  try{renderer=await wait(multiOpening,'multi renderer');}catch(error){retirements.push(multiOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
  const multi=renderer;multi.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  await wait(multi.setScene(publicWorldGiBounceFixture()),'multi scene');
  const cancelled=multi.prepareWorldGiScene();
  const replacement=multi.setScene(publicWorldGiBounceFixture());
  let cancelledResult=false;try{await wait(cancelled,'cancelled BVH');}catch(e){cancelledResult=e instanceof Error&&e.name==='AbortError';}
  await wait(replacement,'replacement scene');if(!cancelledResult||String(multi.worldGiStatus.state)==='ready')throw Error('scene swap did not cancel stale BVH');
  await wait(multi.prepareWorldGiScene(),'multi BVH');
  if(multi.worldGiStatus.state!=='ready'||multi.worldGiStatus.rangeCount!==2)throw Error('multi range coverage unavailable '+JSON.stringify(multi.worldGiStatus));
  await wait(multi.prepareWorldGiBounceGpu(),'multi bounce pipeline');
  async function multiDraw(power:number){
   multi.renderWithWorldGiBounceGpu(frame,{directionToLight:direction,irradiance:[power,power,power]});
   if(multi.worldGiBounceDiagnostics?.coverage!=='unknown')throw Error('multi status must initially be unknown');
   await wait(multi.device.queue.onSubmittedWorkDone(),'multi fence');
   let diag=multi.worldGiBounceDiagnostics;for(let i=0;i<100&&diag?.coverage==='unknown';i++){await wait(new Promise<void>(resolve=>setTimeout(resolve,0)),'diagnostic');diag=multi.worldGiBounceDiagnostics;}
   if(!diag||diag.coverage!=='complete')throw Error('multi bounce diagnostic not complete '+JSON.stringify(diag));
   return wait(capture(),'multi PNG');
  }
  const multiOn=await multiDraw(4),multiOff=await multiDraw(0);
  const maxDelta=Math.max(...multiOn.map((v,i)=>Math.abs(v-bounceOn[i]!)),...multiOff.map((v,i)=>Math.abs(v-bounceOff[i]!)));
  if(maxDelta>0.001)throw Error('multi/single bounce mismatch '+JSON.stringify({multiOn,multiOff,bounceOn,bounceOff,maxDelta}));
  const indirect=bounceOn.map((v,i)=>v-directOn[i]!),offDelta=bounceOff.map((v,i)=>v-directOff[i]!);
  if(Math.max(...indirect)<.01||Math.max(...offDelta.map(Math.abs))>.01)throw Error('isolated bounce control failed '+JSON.stringify({directOn,bounceOn,directOff,bounceOff,indirect,offDelta}));
  if(Math.max(...bounceOff)>.015)throw Error('no-light image is not dark');
  async function blockerControl(blocked:boolean){
   await wait(multi.setScene(blockerFixture(blocked)),'blocker scene');
   await wait(multi.prepareWorldGiScene(),'blocker BVH');
   if(multi.worldGiStatus.state!=='ready'||multi.worldGiStatus.rangeCount!==3)throw Error('blocker coverage '+JSON.stringify(multi.worldGiStatus));
   await wait(multi.prepareWorldGiBounceGpu(),'blocker pipeline');
   multi.render(frame,{directLights:[{kind:'directional',light:{directionToLight:direction,irradiance:[4,4,4]}}]});
   await wait(multi.device.queue.onSubmittedWorkDone(),'blocker direct fence');const d=await wait(capture(),'blocker direct PNG');
   const gi=await multiDraw(4);return {direct:d,gi,indirect:gi.map((v,i)=>v-d[i]!)};
  }
  // Receiver sample is index 0 of three triangles: direction (0,-sqrt(1/6),sqrt(5/6)).
  // It meets z=.8 outside the blocker; the donor-to-light ray meets it inside.
  const primaryY=-.8/Math.sqrt(5),shadowY=-1/Math.sqrt(5)-.2;
  if(!(primaryY>-.6&&shadowY>-.9&&shadowY<-.6))throw Error('blocker ray geometry invalid');
  const open=await blockerControl(false),blocked=await blockerControl(true);
  if(Math.max(...open.indirect)<.005||Math.max(...open.indirect.map((v,i)=>v-blocked.indirect[i]!))<.005)throw Error('blocker failed '+JSON.stringify({open,blocked}));
  await wait(multi.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({directOn,bounceOn,directOff,bounceOff,multiOn,multiOff,maxDelta,cancelledResult,open,blocked,rangeCount:multi.worldGiStatus.rangeCount,diagnostics:multi.worldGiBounceDiagnostics,indirect,offDelta,scope:'synthetic glTF 2/3 ranges, center PNG→linear, single sample, factor-only; no texture/performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);const retired=await Promise.allSettled(retirements);if(retired.some(r=>r.status==='rejected'))throw Error('late retirement failed');if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
