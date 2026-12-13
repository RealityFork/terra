import {createTerraStaticGlbRenderer,type TerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {publicWorldGiSceneFixture} from './terra-public-world-gi-scene-fixture.ts';
const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{
  let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='',cleanupPending=false;
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[];
  const deadline=performance.now()+60000;
  async function wait<T>(promise:Promise<T>,label:string):Promise<T>{
   operations.add(promise);void promise.then(()=>operations.delete(promise),()=>operations.delete(promise));
   const remaining=deadline-performance.now();if(remaining<=0)throw Error(label+' deadline expired');
   let timer=0;try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),remaining);})]);}finally{clearTimeout(timer);}
  }
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   const adapter=await wait(navigator.gpu.requestAdapter(),'adapter');if(!adapter){status='skip';message='WebGPU adapter unavailable';return;}
   const opening=createTerraStaticGlbRenderer(canvas,{maxSceneCpuBytes:4*1024*1024,maxSceneGpuBytes:4*1024*1024,worldGiBvh:{maxBytes:32*1024*1024,maxPackedBytes:1024*1024}});
   try{renderer=await wait(opening,'renderer');}
   catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   const r=renderer;r.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
   void r.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
   const bytes=publicWorldGiSceneFixture();
   await wait(r.setScene(bytes,0),'load opaque+blend');
   if(r.activeDrawCount!==2)throw Error('opaque+blend scene draw count changed');
   await wait(r.prepareWorldGiScene(),'prepare opaque+blend');
   const first={...r.worldGiStatus};if(first.state!=='ready'||first.excludedBlendDraws!==1||first.sceneGeneration==null)throw Error('opaque+blend BVH status incorrect: '+JSON.stringify(first));
   await wait(r.setScene(bytes,1),'load opaque+MASK');
   let maskError='';try{await wait(r.prepareWorldGiScene(),'prepare MASK');}catch(error){maskError=String(error);}
   const mask={...r.worldGiStatus};if(mask.state!=='unavailable'||!(/mask/i.test((mask.reason??'')+' '+maskError)))throw Error('MASK must be unavailable: '+JSON.stringify(mask));
   await wait(r.setScene(bytes,0),'reload initial scene');
   const previous=r.prepareWorldGiScene();operations.add(previous);void previous.then(()=>operations.delete(previous),()=>operations.delete(previous));
   const replacement=r.setScene(bytes,2);await wait(replacement,'replace during preparation');
   let prior='resolved';try{await wait(previous,'prior preparation');}catch(error){prior=String(error);}
   if(prior==='resolved'||!/abort|cancel|stale/i.test(prior))throw Error('replacement failed to cancel in-flight preparation: '+prior);
   if(r.worldGiStatus.state!=='unavailable')throw Error('replacement retained prior BVH: '+JSON.stringify(r.worldGiStatus));
   if(Number(r.activeDrawCount)!==1)throw Error('replacement scene draw count changed');
   await wait(r.prepareWorldGiScene(),'prepare replacement');
   const final={...r.worldGiStatus};if(final.state!=='ready'||final.excludedBlendDraws!==0||final.sceneGeneration==null||final.sceneGeneration===first.sceneGeneration)throw Error('replacement BVH status incorrect: '+JSON.stringify(final));
   await wait(r.device.queue.onSubmittedWorkDone(),'GPU fence');if(errors.length)throw Error(errors.join('; '));
   status='pass';message=JSON.stringify({first,mask,prior,final,selectedDraws:[2,2,1],scope:'public static BVH preparation only, not GI shading or full Sponza'});
  }catch(error){message=String(error);}
  finally{
   const cleanup=async()=>{await Promise.allSettled([...operations]);const retired=await Promise.allSettled(retirements.map(x=>x()));
    if(retired.some(item=>item.status==='rejected'))throw Error('late renderer retirement failed');
    if(renderer){await renderer.dispose();renderer.device.destroy();}};
   const task=cleanup();let timer=0;
   const settled=await Promise.race([task.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
   cleanupPending=!settled;output.dataset.state=status;output.textContent=JSON.stringify({status,message,cleanupPending,errors});button.disabled=cleanupPending;
  }
 })();
};
