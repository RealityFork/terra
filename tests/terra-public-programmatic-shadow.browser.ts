import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { programmaticShadowFixture } from './terra-public-programmatic-shadow-fixture.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(target:HTMLCanvasElement=canvas): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve,reject)=>target.toBlob(value=>value?.size?resolve(value):reject(new Error('Capture unavailable')),'image/png'));
  const bitmap=await createImageBitmap(blob);
  try {
    if(bitmap.width!==target.width||bitmap.height!==target.height||!bitmap.width||!bitmap.height) throw new Error('Capture dimensions');
    const scratch=document.createElement('canvas');scratch.width=bitmap.width;scratch.height=bitmap.height;
    const ctx=scratch.getContext('2d',{willReadFrequently:true});if(!ctx)throw new Error('Readback unavailable');
    ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
  } finally {bitmap.close();}
}
button.addEventListener('click',()=>{
 button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[],renderers:TerraStaticGlbRenderer[]=[];
  const deadline=performance.now()+90000;let status='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw new Error(label+' deadline expired');const op=start();operations.add(op);void op.then(()=>operations.delete(op),()=>operations.delete(op));let timer=0;
   try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}
  };
  const diff=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{if(!a.length||a.length!==b.length)throw new Error('capture size');let max=0,changed=0;
   for(let i=0;i<a.length;i+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[i+c]!-b[i+c]!));max=Math.max(max,d);if(d>3)changed++;}return {max,changed};};
  const linear=(v:number)=>{const x=v/255;return x<=.04045?x/12.92:Math.pow((x+.055)/1.055,2.4);};
  const roi=(brighter:Uint8ClampedArray,darker:Uint8ClampedArray,from:number,to:number)=>{
   let dark=0,lit=0,max=0,count=0;for(let y=Math.floor(canvas.height*.40);y<Math.floor(canvas.height*.60);y++)
    for(let x=Math.floor(canvas.width*from);x<Math.floor(canvas.width*to);x++){
     const i=(y*canvas.width+x)*4,d=linear(brighter[i]!)-linear(darker[i]!);if(linear(brighter[i]!)>.03)lit++;
     if(d>.01)dark++;max=Math.max(max,d);count++;}
   return {dark,lit,max,count};
  };
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No adapter';return;}
   const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',directionalShadow:{mapSize:512}});
   let renderer:TerraStaticGlbRenderer;
   try{renderer=await wait(()=>opening,'renderer setup');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   renderers.push(renderer);renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
   void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
   const frame={viewProjectionMatrix:new Float32Array([2/3,0,0,0,0,2/3,0,0,0,0,-.5,0,0,0,.7,1]),cameraPosition:[0,0,5] as const};
   const light={direction:[1.6,0,1] as const,radiance:[1,1,1] as const};
   const explicit=[{kind:'directional' as const,light:{directionToLight:light.direction,irradiance:light.radiance}}];
   const frameImage=async(label:string)=>{await wait(()=>renderer.device.queue.onSubmittedWorkDone(),label+' fence');return wait(capture,label+' PNG');};
   const shadows=[],reports=[];
   for(const [on,off] of [['front','front-off'],['mirrored-double','mirrored-off']] as const){
    await wait(()=>renderer.setProgrammaticScene(programmaticShadowFixture(on)),on+' scene');
    if(renderer.activeDrawCount!==2)throw new Error(on+' draw count');
    renderer.render(frame);const point=await frameImage(on+' point');
    renderer.render(frame,{directLights:explicit});const directional=await frameImage(on+' directional');
    const distinct=diff(point,directional);if(distinct.changed<200)throw new Error('Explicit shadow source indistinguishable from scene point: '+JSON.stringify(distinct));
    const result=await wait(()=>renderer.renderWithDirectionalShadow(frame,light),on+' shadow');
    if(result.mode!=='shadow')throw new Error(on+' unsupported shadow: '+JSON.stringify(result));
    const shadow=await frameImage(on+' shadow');shadows.push(shadow);
    await wait(()=>renderer.setProgrammaticScene(programmaticShadowFixture(off)),off+' scene');
    const control=await wait(()=>renderer.renderWithDirectionalShadow(frame,light),off+' shadow');
    if(control.mode!=='shadow')throw new Error(off+' unsupported shadow: '+JSON.stringify(control));
    const noCaster=await frameImage(off+' shadow');
    const shadowRoi=roi(noCaster,shadow,.13,.21),outside=roi(noCaster,shadow,.72,.80);
    if(shadowRoi.lit<shadowRoi.count*.9||shadowRoi.dark<shadowRoi.count*.35||outside.lit<outside.count*.9||outside.dark>outside.count*.02)
     throw new Error('Same-fit shadow control failed: '+JSON.stringify({on,shadowRoi,outside}));
    reports.push({on,result,control,distinct,shadowRoi,outside});
   }
   await wait(()=>renderer.setProgrammaticScene(programmaticShadowFixture('front')),'restore scene');
   const restoredResult=await wait(()=>renderer.renderWithDirectionalShadow(frame,light),'restored shadow');
   if(restoredResult.mode!=='shadow')throw new Error('Restored scene fallback');
   const restored=diff(shadows[0]!,await frameImage('restored'));
   if(restored.changed)throw new Error('Scene swap changed restored frame '+JSON.stringify(restored));
   const smallCanvas=document.createElement('canvas');smallCanvas.width=canvas.width;smallCanvas.height=canvas.height;
   const limitedOpening=createTerraStaticGlbRenderer(smallCanvas,{directLighting:'bounded',directionalShadow:{mapSize:64,maxCasterBytes:36}});
   let limited:TerraStaticGlbRenderer;
   try{limited=await wait(()=>limitedOpening,'limited renderer');}catch(error){retirements.push(()=>limitedOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
   renderers.push(limited);limited.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
   void limited.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('limited device lost: '+info.message);});
   await wait(()=>limited.setProgrammaticScene(programmaticShadowFixture('front')),'limited scene');
   limited.render(frame);await wait(()=>limited.device.queue.onSubmittedWorkDone(),'limited direct fence');
   const point=await wait(()=>capture(smallCanvas),'limited direct PNG');
   const fallback=await wait(()=>limited.renderWithDirectionalShadow(frame,light),'limited shadow');
   if(fallback.mode!=='direct-fallback'||!/budget|limit/i.test(fallback.reason??''))throw new Error('Expected caster-budget fallback: '+JSON.stringify(fallback));
   await wait(()=>limited.device.queue.onSubmittedWorkDone(),'limited fallback fence');
   const fallbackParity=diff(point,await wait(()=>capture(smallCanvas),'limited fallback PNG'));
   if(fallbackParity.changed)throw new Error('Fallback did not retain scene point: '+JSON.stringify(fallbackParity));
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
   status='pass';message=JSON.stringify({reports,restored,fallback,fallbackParity,scope:'one synthetic OPAQUE receiver/caster, same-fit reversed caster, PNG after fence; no general shadow quality'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{
   for(const renderer of renderers)retirements.push(()=>renderer.dispose());
   const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>{for(const renderer of renderers)renderer.device.destroy();});
   let timedOut=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(error){cleanupPending=true;timedOut=/timed out/.test(String(error));status='fail';message+=' Cleanup: '+String(error);}
   const publish=()=>{output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;};publish();button.disabled=cleanupPending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},error=>{message+=' Late cleanup failed: '+String(error);publish();});
  }
 })();
});
