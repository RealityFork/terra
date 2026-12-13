import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
/** Add a third range far outside X, preserving the two known receiver/donor triangles. */
function fixture(){
 const original=publicWorldGiBounceFixture(),view=new DataView(original.buffer,original.byteOffset,original.byteLength);
 const n=view.getUint32(12,true),doc=JSON.parse(new TextDecoder().decode(original.subarray(20,20+n))),h=20+n,b=view.getUint32(h,true);
 const positions=new Float32Array([4,-1,0,5,-1,0,4,1,0]),normals=new Float32Array([0,0,1,0,0,1,0,0,1]);
 const binary=new Uint8Array(b+positions.byteLength+normals.byteLength);binary.set(original.subarray(h+8,h+8+b));
 binary.set(new Uint8Array(positions.buffer),b);binary.set(new Uint8Array(normals.buffer),b+positions.byteLength);
 const first=doc.bufferViews.length;doc.bufferViews.push({buffer:0,byteOffset:b,byteLength:positions.byteLength},{buffer:0,byteOffset:b+positions.byteLength,byteLength:normals.byteLength});
 const accessor=doc.accessors.length;doc.accessors.push({bufferView:first,componentType:5126,count:3,type:'VEC3',min:[4,-1,0],max:[5,1,0]},
  {bufferView:first+1,componentType:5126,count:3,type:'VEC3'});
 doc.meshes[0].primitives.push({attributes:{POSITION:accessor,NORMAL:accessor+1},material:0});doc.buffers[0].byteLength=binary.byteLength;
 const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,out=new Uint8Array(28+size+binary.byteLength),d=new DataView(out.buffer);
 d.setUint32(0,0x46546c67,true);d.setUint32(4,2,true);d.setUint32(8,out.length,true);d.setUint32(12,size,true);d.setUint32(16,0x4e4f534a,true);
 out.fill(32,20,20+size);out.set(json,20);d.setUint32(20+size,binary.byteLength,true);d.setUint32(24+size,0x004e4942,true);out.set(binary,28+size);return out;
}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),retirements:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+60000;
 const wait=async<T>(p:Promise<T>,label:string)=>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;
  try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}};
 async function run(instrumented:boolean){
  const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
   maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024,
    sparseReceivers:{maxSamples:3,maxBytes:4*1024*1024,...(instrumented?{reasonDiagnostics:true as const}:{})},multiRange:{maxTrianglesPerRange:1,maxRanges:3,maxGpuBuffers:21}}});
  try{renderer=await wait(opening,'renderer');}catch(error){retirements.push(opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
  const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));void r.device.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  await wait(r.setScene(fixture()),'scene');await wait(r.prepareWorldGiScene(),'BVH');if(r.worldGiStatus.state!=='ready'||r.worldGiStatus.rangeCount!==3)throw Error('range coverage missing');
  await wait(r.prepareWorldGiBounceGpu(),'bounce');
  const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
  r.renderWithWorldGiBounceGpu(frame,{directionToLight:[1e-9,0,-1],irradiance:[4,4,4]});
  const initial=r.worldGiBounceDiagnostics;if(initial?.coverage!=='unknown')throw Error('expected pending readback');
  await wait(r.device.queue.onSubmittedWorkDone(),'frame fence');
  let diag=r.worldGiBounceDiagnostics;
  for(let i=0;i<100&&diag?.coverage==='unknown';i++){await wait(new Promise<void>(resolve=>setTimeout(resolve,10)),'readback');diag=r.worldGiBounceDiagnostics;}
  if(!diag||diag.coverage!=='incomplete'||!diag.frameId||diag.invalidSamples===null||diag.invalidSamples<1)throw Error('missing invalid outcome '+JSON.stringify(diag));
  const result={coverage:diag.coverage,invalidSamples:diag.invalidSamples,frameId:diag.frameId,report:diag.reasonReport};
  const retirement=r.dispose().then(()=>r.device.destroy());retirements.push(retirement);renderer=undefined;await wait(retirement,'retire');return result;
 }
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  // For three samples, receiver 0 shoots (0,-sqrt(1/6),sqrt(5/6)):
  // its z=1 hit has y approximately -0.45, inside donor. Shadow x is ~0,
  // whereas the last triangle's X bounds start at 4; 1e-9 is tiny nonzero.
  const primaryY=-1/Math.sqrt(5);
  if(!(primaryY>-.85&&primaryY<-.05))throw Error('donor oracle failed');
  const baseline=await run(false),diagnostic=await run(true),report=diagnostic.report;
  if(baseline.coverage!==diagnostic.coverage||baseline.invalidSamples!==diagnostic.invalidSamples)throw Error('reason shader changed outcome');
  const example=report?.examples.find(x=>x.sample===0&&x.phase==='shadow'&&x.reason===3&&x.range===2);
  if(!report||report.frameId!==diagnostic.frameId||!example||report.shadow<1)throw Error('tiny-axis reason missing '+JSON.stringify(diagnostic));
  if(errors.length)throw Error(errors.join(' | '));status='pass';message=JSON.stringify({baseline,diagnostic,scope:'public synthetic three-range factor-only: tiny X shadow, asynchronous status/reason; not Sponza'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(retirements);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
