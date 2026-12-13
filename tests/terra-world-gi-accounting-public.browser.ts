import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicSparseMultiFixture} from './terra-public-sparse-fixture.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const MiB=1024*1024;
function localGltf(blocked:boolean){
 const glb=publicSparseMultiFixture(blocked),view=new DataView(glb.buffer,glb.byteOffset,glb.byteLength);
 const jsonLength=view.getUint32(12,true),doc=JSON.parse(new TextDecoder().decode(glb.subarray(20,20+jsonLength)));
 const binHeader=20+jsonLength,binLength=view.getUint32(binHeader,true);
 if(view.getUint32(binHeader+4,true)!==0x004e4942)throw Error('fixture BIN chunk missing');
 doc.buffers[0].uri='fixture.bin';
 return {file:new Blob([JSON.stringify(doc)],{type:'model/gltf+json'}),resources:[{path:'fixture.bin',blob:new Blob([glb.slice(binHeader+8,binHeader+8+binLength)])}]};
}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='';const pending=new Set<Promise<unknown>>(),late:Promise<unknown>[]=[],errors:string[]=[];const deadline=performance.now()+60000;
 const wait=async<T>(promise:Promise<T>,label:string)=>{pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));let timer=0;
  try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}};
 const open=async(options:Parameters<typeof createTerraStaticGlbRenderer>[1])=>{const operation=createTerraStaticGlbRenderer(canvas,options);
  try{return await wait(operation,'renderer');}catch(error){late.push(operation.then(async r=>{await r.dispose();r.device.destroy();},()=>undefined));throw error;}};
 const close=async()=>{if(renderer){const old=renderer;renderer=undefined;const retirement=old.dispose().then(()=>old.device.destroy());late.push(retirement);await wait(retirement,'dispose');}};
 try{
  if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
  const scene=localGltf(false),replacement=localGltf(true);
  const limits={maxTotalResourceBytes:2*MiB,maxWorkspaceBytes:32*MiB};
  const common={directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},maxInputBytes:2*MiB,maxPendingInputBytes:2*MiB,maxSceneCpuBytes:12*MiB,maxSceneGpuBytes:12*MiB,maxSceneTextureBytes:MiB,
   worldGiBvh:{maxBytes:62*MiB,maxPackedBytes:MiB,sparseReceivers:{maxSamples:1,maxBytes:4*MiB},multiRange:{maxTrianglesPerRange:66,maxRanges:2,maxGpuBuffers:14}}} as const;
  renderer=await open(common);await wait(renderer.setSceneFromGltf(scene.file,scene.resources,limits),'default scene');
  let defaultRejected=false;try{await wait(renderer.prepareWorldGiScene(),'default BVH');}catch(error){defaultRejected=/budget/i.test(String(error));}
  if(!defaultRejected)throw Error('conservative default did not reject declared-cap overlap');
  await close();
  const accounted={...common,worldGiBvh:{...common.worldGiBvh,sceneAccounting:{documentAllowanceBytes:MiB,decodeWorkspaceBytes:MiB,
   rendererAllowanceBytes:MiB,transientAllowanceBytes:MiB}}};
  renderer=await open(accounted);const r=renderer;
  r.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
  void r.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push(info.message);},error=>errors.push(String(error)));
  const firstLoad=r.setSceneFromGltf(scene.file,scene.resources,limits),overlapLoad=r.setSceneFromGltf(scene.file,scene.resources,limits);
  const loads=await wait(Promise.allSettled([firstLoad,overlapLoad]),'accounted scene');
  if(loads[0]!.status!=='fulfilled'||loads[1]!.status!=='rejected'||!/one pending mutation/i.test(String(loads[1]!.reason)))throw Error('pending input admission failed '+JSON.stringify(loads));
  if(r.activeDrawCount!==1)throw Error('expected fixture draw');
  await wait(r.prepareWorldGiScene(),'accounted BVH');
  if(r.worldGiStatus.state!=='ready'||r.worldGiStatus.rangeCount!==2)throw Error('accounted BVH not ready '+JSON.stringify(r.worldGiStatus));
  await wait(r.setSceneFromGltf(scene.file,scene.resources,limits),'reset before cancellation');
  const build=r.prepareWorldGiScene(),swap=r.setSceneFromGltf(replacement.file,replacement.resources,limits);
  const results=await wait(Promise.allSettled([build,swap]),'swap');
  if(results[0]!.status!=='rejected'||!(results[0]!.reason?.name==='AbortError'||/^(World GI scene changed|world GI multi-range scene changed)$/.test(results[0]!.reason?.message??''))||results[1]!.status!=='fulfilled')throw Error('build cancellation/replacement failed '+JSON.stringify(results));
  if(r.worldGiStatus.state==='ready')throw Error('replacement retained old BVH');
  await wait(r.prepareWorldGiScene(),'replacement BVH');
  if(r.worldGiStatus.state!=='ready'||r.worldGiStatus.rangeCount!==2)throw Error('replacement BVH unavailable');
  await wait(r.device.queue.onSubmittedWorkDone(),'final fence');if(errors.length)throw Error(errors.join(' | '));
  const finalDraws=r.activeDrawCount,finalStatus=r.worldGiStatus;await close();
  const tiny={...accounted,worldGiBvh:{...accounted.worldGiBvh,maxBytes:8*MiB}};let budgetRejected=false;
  try{renderer=await open(tiny);await wait(renderer.setSceneFromGltf(scene.file,scene.resources,limits),'small-budget scene');await wait(renderer.prepareWorldGiScene(),'small-budget BVH');}
  catch(error){budgetRejected=/budget|allowance/i.test(String(error));}
  if(!budgetRejected)throw Error('small accounted budget did not reject');
  status='pass';message=JSON.stringify({defaultRejected,budgetRejected,swapBuild:results[0]!.status,draws:finalDraws,status:finalStatus,
   scope:'synthetic local glTF conversion and shared accounting; no Sponza or physical memory claim'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);await Promise.allSettled(late);if(renderer){await renderer.dispose();renderer.device.destroy();}})();
  let timer=0;const done=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(done?'':' (cleanup pending)');button.disabled=!done;}
})();};
