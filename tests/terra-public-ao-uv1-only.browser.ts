import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { aoUv1OnlyFixture, type AoOnlyVariant } from './terra-public-ao-uv1-only-fixture.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!, output=document.querySelector<HTMLPreElement>('#result')!, button=document.querySelector<HTMLButtonElement>('#run')!;
async function capture():Promise<Uint8ClampedArray>{
 const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(v=>v?.size?resolve(v):reject(new Error('capture unavailable')),'image/png'));
 const bitmap=await createImageBitmap(blob);
 try{if(bitmap.width!==canvas.width||bitmap.height!==canvas.height||!bitmap.width)throw new Error('capture dimensions');
  const scratch=document.createElement('canvas');scratch.width=bitmap.width;scratch.height=bitmap.height;
  const ctx=scratch.getContext('2d',{willReadFrequently:true});if(!ctx)throw new Error('capture context');ctx.drawImage(bitmap,0,0);
  return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
 }finally{bitmap.close();}
}
button.addEventListener('click',()=>{
 button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{
  const operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],errors:string[]=[],renderers:TerraStaticGlbRenderer[]=[];
  const deadline=performance.now()+90000;let status='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw new Error(label+' deadline expired');const op=start();operations.add(op);void op.then(()=>operations.delete(op),()=>operations.delete(op));
   let timer=0;try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}
   finally{clearTimeout(timer);}
  };
  const diff=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{if(!a.length||a.length!==b.length)throw new Error('capture sizes');
   let max=0,changed=0;for(let p=0;p<a.length;p+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[p+c]!-b[p+c]!));max=Math.max(max,d);if(d>3)changed++;}
   return {max,changed};
  };
  try{
   if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No adapter';return;}
   const frame={viewProjectionMatrix:new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
   const f=1/Math.tan(.5),projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]);
   const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),light={direction:[0,0,1] as const,radiance:[0,0,0] as const};
   const sh=new Float32Array(27);sh[0]=sh[1]=sh[2]=2*Math.sqrt(Math.PI)*.4;
   const reports=[];
   for(const hdr of [false,true]){
    const opening=createTerraStaticGlbRenderer(canvas,{textureTransform:'pbr-uv1',directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:64},
     ...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
    let renderer:TerraStaticGlbRenderer;
    try{renderer=await wait(()=>opening,'renderer');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
    renderers.push(renderer);renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
    void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost '+info.reason+' '+info.message);});
    await wait(()=>renderer.setDiffuseEnvironmentSH(sh),'SH');
    const render=async(shadow:boolean)=>{if(shadow){
      const result=await wait(()=>renderer.renderWithDirectionalShadow(frame,light),'shadow');
      if(result.mode!=='shadow')throw new Error('shadow unsupported: '+JSON.stringify(result));
     }else renderer.render(frame,{directLights:[]});
     await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'frame fence');return wait(capture,'capture');
    };
    const draw=async(kind:AoOnlyVariant,shadow:boolean)=>{await wait(()=>renderer.setScene(aoUv1OnlyFixture(kind)),kind+' scene');
     if(renderer.activeDrawCount!==1)throw new Error('expected one draw');return render(shadow);};
    const core=await draw('core',false),override=await draw('override',false),reference=await draw('reference',false),off=await draw('off',false);
    const coreParity=diff(core,reference),overrideParity=diff(override,reference),signal=diff(core,off);
    if(coreParity.max>2||overrideParity.max>2||signal.changed<100)throw new Error('AO direct parity/sensitivity '+JSON.stringify({coreParity,overrideParity,signal}));
    const shadowReference=await draw('reference',true),shadowCore=await draw('core',true),shadowParity=diff(shadowCore,shadowReference);
    if(shadowParity.max>2)throw new Error('shadow UV parity '+JSON.stringify(shadowParity));
    for(const kind of ['missing','malformed','requires-uv0'] as const){
      let rejected=false;try{await wait(()=>renderer.setScene(aoUv1OnlyFixture(kind)),kind+' scene');}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;rejected=true;}
      if(!rejected)throw new Error(kind+' should reject');
      const retained=await render(false);if(diff(retained,core).max>2)throw new Error(kind+' changed active scene');
    }
    const lod=await wait(()=>renderer.renderWithGpuLod({viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],timestampSeconds:1,verticalFovRadians:1,nearPlane:.1,pixelTolerance:2}),'LOD');
    if(lod.mode!=='direct-fallback'||!/texcoord_?0|UV0|no reduced LODs/i.test(lod.reason??''))throw new Error('expected explicit LOD fallback: '+JSON.stringify(lod));
    reports.push({hdr,coreParity,overrideParity,signal,shadowParity,lodReason:lod.reason});
     await wait(() => renderer.dispose(), 'release canvas for next mode');
   }
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
   status='pass';message=JSON.stringify({reports,scope:'AO-only static OPAQUE; no UV0, canvas capture after fence; Hi-Z not tested'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{for(const renderer of renderers)retirements.push(()=>renderer.dispose());
   const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>{for(const renderer of renderers)renderer.device.destroy();});let timedOut=false;
   try{await wait(()=>cleanup,'cleanup',5000);}catch(error){cleanupPending=true;timedOut=/timed out/.test(String(error));status='fail';message+=' Cleanup: '+String(error);}
   const publish=()=>{output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;};publish();button.disabled=cleanupPending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},error=>{message+=' Late cleanup failed: '+String(error);publish();});
  }
 })();
});
