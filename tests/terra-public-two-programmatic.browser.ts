import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { twoProgrammaticSceneA, twoProgrammaticSceneB } from './terra-public-two-programmatic-fixture.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
async function capture():Promise<Uint8ClampedArray>{
 const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(v=>v?.size?resolve(v):reject(new Error('capture unavailable')),'image/png'));
 const bitmap=await createImageBitmap(blob);
 try{if(bitmap.width!==canvas.width||bitmap.height!==canvas.height||!bitmap.width||!bitmap.height)throw new Error('capture size');
  const out=document.createElement('canvas');out.width=bitmap.width;out.height=bitmap.height;const ctx=out.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw new Error('capture context unavailable');ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,out.width,out.height).data;
 }finally{bitmap.close();}
}
button.addEventListener('click',()=>{
 button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';
 void(async()=>{
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[];
  const deadline=performance.now()+60000;let renderer:TerraStaticGlbRenderer|undefined,status='fail',message='',pending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw new Error(label+' deadline expired');const op=start();operations.add(op);void op.then(()=>operations.delete(op),()=>operations.delete(op));
   let timer=0;try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}
   finally{clearTimeout(timer);}
  };
  const compare=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{
   if(!a.length||a.length!==b.length)throw new Error('capture mismatch');let max=0,changed=0;
   for(let i=0;i<a.length;i+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[i+c]!-b[i+c]!));max=Math.max(max,d);if(d>3)changed++;}
   return {max,changed};
  };
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No WebGPU adapter';return;}
   const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded'});
   try{renderer=await wait(()=>opening,'renderer setup');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   const current=renderer;
   current.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
   void current.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost '+info.reason+' '+info.message);});
   const f=1/Math.tan(.5),near=.1,far=1000,a=far/(near-far),b=near*far/(near-far);
   const frame={viewProjectionMatrix:new Float32Array([f,0,0,0,0,f,0,0,0,0,a,-1,0,0,b-4*a,4]),cameraPosition:[0,0,4] as const};
   const draw=async(label:string,unlit=false)=>{if(unlit)current.render(frame,{directLights:[]});else current.render(frame);
    await wait(()=>current.device.queue.onSubmittedWorkDone(),label+' fence');return wait(capture,label+' capture');};
   await wait(()=>current.setProgrammaticScene(twoProgrammaticSceneA()),'scene A');
   if(current.activeDrawCount!==2)throw new Error('scene A expected 2 draws');
   const aImage=await draw('A'),aOff=await draw('A light off',true),aLight=compare(aImage,aOff);
   if(aLight.changed<200){
    await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'A diagnostics');
    const inspect=(pixels:Uint8ClampedArray)=>{const bg=Array.from(pixels.slice(0,4));let foreground=0;
     for(let i=0;i<pixels.length;i+=4)if([0,1,2].some(c=>Math.abs(pixels[i+c]!-bg[c]!)>3))foreground++;
     const pixel=(x:number,y:number)=>Array.from(pixels.slice((y*canvas.width+x)*4,(y*canvas.width+x)*4+4));
     return {background:bg,foreground,left:pixel(Math.floor(canvas.width*.35),Math.floor(canvas.height*.5)),
      right:pixel(Math.floor(canvas.width*.65),Math.floor(canvas.height*.5))};};
    throw new Error('scene A point light not visible: '+JSON.stringify({aLight,width:canvas.width,height:canvas.height,
      enabled:inspect(aImage),disabled:inspect(aOff),gpuErrors:errors,lastFrame:current.lastFrameDiagnostics}));
   }
   await wait(()=>current.setProgrammaticScene(twoProgrammaticSceneB()),'scene B');
   if(current.activeDrawCount!==2)throw new Error('scene B expected 2 draws');
   const bImage=await draw('B'),bOff=await draw('B light off',true),bLight=compare(bImage,bOff),distinct=compare(aImage,bImage);
   if(bLight.changed<200||distinct.changed<200)throw new Error('scene B directional light or geometry not visible: '+JSON.stringify({bLight,distinct}));
   const bad=twoProgrammaticSceneA();bad.meshes[0]!.indices[0]=999;
   let rejected=false;try{await wait(()=>current.setProgrammaticScene(bad),'invalid scene');}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;rejected=true;}
   if(!rejected)throw new Error('invalid scene accepted');
   const rollback=compare(bImage,await draw('rollback'));if(rollback.changed)throw new Error('invalid scene changed B: '+JSON.stringify(rollback));
   await wait(()=>current.setProgrammaticScene(twoProgrammaticSceneA()),'restore scene A');
   const restored=compare(aImage,await draw('restored A'));if(restored.changed)throw new Error('A-B-A changed A: '+JSON.stringify(restored));
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
   status='pass';message=JSON.stringify({aLight,bLight,distinct,rollback,restored,scope:'one renderer, two synthetic static OPAQUE scenes; canvas PNG after fence'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{
   if(renderer)retirements.push(()=>renderer!.dispose());
   const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>renderer?.device.destroy());let timedOut=false;
   try{await wait(()=>cleanup,'cleanup',5000);}catch(error){pending=true;timedOut=/timed out/.test(String(error));status='fail';message+=' Cleanup: '+String(error);}
   const publish=()=>{result.dataset.state=status;result.textContent=status.toUpperCase()+': '+message;};publish();button.disabled=pending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},error=>{message+=' Late cleanup failed: '+String(error);publish();});
  }
 })();
});
