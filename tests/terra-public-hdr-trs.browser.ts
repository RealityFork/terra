import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { hdrTrsCamera, hdrTrsFixture } from './terra-public-hdr-trs-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLElement>('#result')!;
const { view, projection, viewProjectionMatrix } = hdrTrsCamera();
const frame = { viewProjectionMatrix, cameraPosition: [0,0,4] as const };
const light = (scale: number) => [{ kind: 'directional' as const, light: { directionToLight: [0,0,1] as const, irradiance: [scale,scale,scale] as const } }];
const decode = (byte: number) => { const c = Math.max(0, Math.min(255, byte))/255; return c <= .04045 ? c/12.92 : ((c+.055)/1.055)**2.4; };
const encode = (x: number) => { const v = x/(1+x); return 255*(v <= .0031308 ? 12.92*v : 1.055*v**(1/2.4)-.055); };
async function pixels(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve,reject) => canvas.toBlob(v => v?.size ? resolve(v) : reject(new Error('Canvas PNG unavailable'))));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Unexpected capture dimensions');
    const c=document.createElement('canvas'); c.width=bitmap.width; c.height=bitmap.height;
    const ctx=c.getContext('2d',{willReadFrequently:true}); if (!ctx) throw new Error('2D capture unavailable');
    ctx.drawImage(bitmap,0,0); return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
  } finally { bitmap.close(); }
}
function difference(a: Uint8ClampedArray,b: Uint8ClampedArray,threshold: number): number {
  let count=0; for(let i=0;i<a.length;i+=4) if(Math.max(...[0,1,2].map(c=>Math.abs(a[i+c]!-b[i+c]!)))>threshold)count++;
  return count;
}
button.addEventListener('click', () => {
  button.disabled=true; output.dataset.state='running'; output.textContent='RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined, status='fail', message='', pending=false;
    const operations=new Set<Promise<unknown>>(), retirements:Array<()=>Promise<unknown>>=[], errors:string[]=[];
    const deadline=performance.now()+90000;
    const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T> => {
      if(ms<=0)throw new Error(label+' deadline expired');
      const p=start();operations.add(p);void p.then(()=>operations.delete(p),()=>operations.delete(p));
      let timer=0;try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}
    };
    try {
      if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
      if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No WebGPU adapter';return;}
      const bytes=hdrTrsFixture();
      canvas.width=256;canvas.height=256;
      const make=async(hdr:boolean)=>{
        const opening=createTerraStaticGlbRenderer(canvas,{animation:'trs',gpuLod:true,directLighting:'bounded',directionalShadow:{mapSize:64},...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
        try { renderer=await wait(()=>opening,hdr?'HDR setup':'SDR setup'); }
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const target=renderer;target.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
        void target.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('Device lost: '+info.message);});
        await wait(()=>target.setScene(bytes),'set scene'); await wait(()=>target.selectAnimation(0),'select clip'); await wait(()=>target.sampleAnimation(0),'initial pose');return target;
      };
      const draw=async(target:TerraStaticGlbRenderer,scale:number)=>{
        target.render(frame,{directLights:scale?light(scale):[]});await wait(()=>target.device.queue.onSubmittedWorkDone(),'frame fence');return wait(pixels,'capture');
      };
      const sdr=await make(false), base=await draw(sdr,0), low=await draw(sdr,1), highSdr=await draw(sdr,16);
      await wait(()=>sdr.dispose(),'SDR disposal');sdr.device.destroy();renderer=undefined;
      const hdr=await make(true), highHdr=await draw(hdr,16);
      const pixel=(128*256+128)*4, bounds=[];
      for(let c=0;c<3;c++){
        const b=base[pixel+c]!,l=low[pixel+c]!,s=highSdr[pixel+c]!,h=highHdr[pixel+c]!;
        if(b>250 || l>250)throw new Error('SDR reference is clipped: '+JSON.stringify({channel:c,b,l}));
        const min=Math.max(0,decode(b-1.5)+16*(decode(l-1.5)-decode(b+1.5)));
        const max=Math.max(0,decode(b+1.5)+16*(decode(l+1.5)-decode(b-1.5)));
        if(min<=1 || s<252 || h<encode(min)-3 || h>encode(max)+3)throw new Error('HDR pixel control failed: '+JSON.stringify({channel:c,b,l,s,h,min,max,expected:[encode(min),encode(max)]}));
        bounds.push({channel:c,base:b,low:l,sdr:s,hdr:h,linear:[min,max],expected:[encode(min),encode(max)]});
      }
      await wait(()=>hdr.setHdrExposure(.5),'exposure update');
      const half=await draw(hdr,16);
      for(let c=0;c<3;c++){
        const b=base[pixel+c]!,l=low[pixel+c]!,h=half[pixel+c]!;
        const min=Math.max(0,decode(b-1.5)+16*(decode(l-1.5)-decode(b+1.5)));
        const max=Math.max(0,decode(b+1.5)+16*(decode(l+1.5)-decode(b-1.5)));
        if(h<encode(.5*min)-3 || h>encode(.5*max)+3)throw new Error('Exposure pixel control failed: '+JSON.stringify({channel:c,h,min,max}));
      }
      await wait(()=>hdr.setHdrExposure(1),'restore exposure');
      await wait(()=>hdr.sampleAnimation(.8),'posed animation');
      const posed=await draw(hdr,16), poseChanged=difference(highHdr,posed,8);
      if(poseChanged<40)throw new Error('TRS pose changed too few pixels: '+poseChanged);
      hdr.render(frame); await wait(()=>hdr.device.queue.onSubmittedWorkDone(),'default frame fence');
      const defaultPose=await wait(pixels,'default pose capture');
      let foreground=0;for(let i=0;i<defaultPose.length;i+=4)if(Math.max(...[0,1,2].map(c=>Math.abs(defaultPose[i+c]!-defaultPose[c]!)))>8)foreground++;
      if(foreground<100)throw new Error('Default fallback reference is empty: '+foreground);
      const lod=await wait(()=>hdr.renderWithGpuLod({viewFromWorld:view,projectionFromView:projection,cameraPosition:frame.cameraPosition,timestampSeconds:1,verticalFovRadians:1,nearPlane:.1,pixelTolerance:2}),'LOD fallback');
      if(lod.mode!=='direct-fallback'||!/animat/i.test(lod.reason??''))throw new Error('Expected animated LOD direct fallback: '+JSON.stringify(lod));
      await wait(()=>hdr.device.queue.onSubmittedWorkDone(),'LOD fallback fence');
      const lodPixels=await wait(pixels,'LOD fallback capture'),lodDelta=difference(defaultPose,lodPixels,2);
      if(lodDelta>8)throw new Error('LOD fallback changed animated HDR pixels: '+lodDelta);
      const shadow=await wait(()=>hdr.renderWithDirectionalShadow(frame,{direction:[0,0,1],radiance:[16,16,16]}),'shadow fallback');
      if(shadow.mode!=='direct-fallback'||!/animat/i.test(shadow.reason??''))throw new Error('Expected animated direct shadow fallback: '+JSON.stringify(shadow));
      await wait(()=>hdr.device.queue.onSubmittedWorkDone(),'fallback fence');
      const fallback=await wait(pixels,'fallback capture'),delta=difference(defaultPose,fallback,2);
      if(delta>8)throw new Error('Fallback changed animated HDR pixels: '+delta);
      await wait(()=>hdr.setScene(bytes),'scene swap');
      await wait(()=>hdr.selectAnimation(0),'select replacement clip');
      await wait(()=>hdr.sampleAnimation(0),'replacement pose');
      const swapped=await draw(hdr,16);
      if(difference(highHdr,swapped,2)>8)throw new Error('Scene swap changed initial HDR pose');
      canvas.width=128;canvas.height=128;await wait(()=>hdr.prepareHdrTarget(),'HDR resize');
      const resized=await draw(hdr,16), resizedPixel=(64*128+64)*4;
      for(let c=0;c<3;c++)if(Math.abs(resized[resizedPixel+c]!-highHdr[pixel+c]!)>4)throw new Error('HDR resize changed center value');
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({bounds,poseChanged,lod:lod.mode,lodDelta,shadow:shadow.mode,fallbackChanged:delta,scope:'one synthetic TRS triangle, one SDR reference pixel and two poses; no general HDR/deformation quality claim'},null,2);
    } catch(error) { status='fail';message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?'\n'+errors.join(' | '):''); }
    finally {
      if(renderer)retirements.push(()=>renderer!.dispose());
      const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>renderer?.device.destroy());
      let timedOut=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(error){pending=true;timedOut=/timed out/.test(String(error));status='fail';message+='\nCleanup pending or failed: '+String(error);}
      const publish=()=>{output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;};publish();button.disabled=pending;
      if(timedOut)void cleanup.then(()=>{message+='\nLate cleanup completed.';publish();button.disabled=false;},error=>{message+='\nLate cleanup failed: '+String(error);publish();});
    }
  })();
});
