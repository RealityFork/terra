import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { hdrFactorFixture, type FactorFamily, type FactorSettings } from './terra-public-hdr-factor-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLElement>('#result')!;
const frame = { viewProjectionMatrix: new Float32Array([.9,0,0,0,0,.9,0,0,0,0,.5,0,0,0,.5,1]), cameraPosition: [0,0,4] as const };
const LOW_LIGHT = .5, HIGH_LIGHT = 16, LIGHT_RATIO = HIGH_LIGHT / LOW_LIGHT;
const light = (scale: number) => [{ kind: 'directional' as const, light: { directionToLight: [0,0,1] as const, irradiance: [scale,scale,scale] as const } }];
const decode = (byte: number) => { const c = Math.max(0, Math.min(255, byte))/255; return c <= .04045 ? c/12.92 : ((c+.055)/1.055)**2.4; };
const encode = (x: number) => { const v = x/(1+x); return 255*(v <= .0031308 ? 12.92*v : 1.055*v**(1/2.4)-.055); };
async function pixels(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve,reject) => canvas.toBlob(v => v?.size ? resolve(v) : reject(new Error('Canvas PNG unavailable'))));
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== 256 || bitmap.height !== 256) throw new Error('Unexpected capture dimensions');
    const c=document.createElement('canvas'); c.width=bitmap.width; c.height=bitmap.height;
    const ctx=c.getContext('2d',{willReadFrequently:true}); if (!ctx) throw new Error('2D capture unavailable');
    ctx.drawImage(bitmap,0,0); return ctx.getImageData(0,0,256,256).data;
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
      canvas.width=256;canvas.height=256;
      const families:FactorFamily[]=['ior-clearcoat','ior-specular','ior-specular-clearcoat'];
      const make=async(hdr:boolean,family:FactorFamily)=>{
        const materialOption=family==='ior-clearcoat'?{iorClearcoat:'factor-only-direct' as const}:family==='ior-specular'?{iorSpecular:'factor-only-direct' as const}:{iorSpecularClearcoat:'factor-only-direct' as const};
        const opening=createTerraStaticGlbRenderer(canvas,{...materialOption,directLighting:'bounded',...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
        try{renderer=await wait(()=>opening,hdr?'HDR setup':'SDR setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const target=renderer;target.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
        void target.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('Device lost: '+info.message);});return target;
      };
      const draw=async(target:TerraStaticGlbRenderer,scale:number)=>{
        target.render(frame,{directLights:scale?light(scale):[]});await wait(()=>target.device.queue.onSubmittedWorkDone(),'frame fence');return wait(pixels,'capture');
      };
      const pixel=(128*256+128)*4;
      const center=(p:Uint8ClampedArray)=>Array.from(p.slice(pixel,pixel+3));
      const checkDifferent=(a:number[],b:number[],label:string)=>{
        if([...a,...b].some(value=>value>250))throw new Error(label+' control clipped: '+JSON.stringify({a,b}));
        if(Math.max(...a.map((v,i)=>Math.abs(v-b[i]!)))<3)throw new Error(label+' factor control did not change pixels: '+JSON.stringify({a,b}));
      };
      const results=[];
      for(const family of families){
        const standard:FactorSettings={ior:2,specular:1,clearcoat:1};
        const sdr=await make(false,family);
        await wait(()=>sdr.setScene(hdrFactorFixture(family,standard)),'SDR scene');
        const base=center(await draw(sdr,0)),low=center(await draw(sdr,LOW_LIGHT)),highSdr=center(await draw(sdr,HIGH_LIGHT));
        const controls:Record<string,number[]>={};
        const iorControl={...standard,ior:1,clearcoat:0};
        const iorReference={...standard,clearcoat:0};
        await wait(()=>sdr.setScene(hdrFactorFixture(family,iorControl)),'IOR zero control');controls.iorLow=center(await draw(sdr,LOW_LIGHT));
        await wait(()=>sdr.setScene(hdrFactorFixture(family,iorReference)),'IOR high control');controls.iorHigh=center(await draw(sdr,LOW_LIGHT));
        checkDifferent(controls.iorLow,controls.iorHigh,family+' IOR');
        if(family!=='ior-clearcoat'){
          await wait(()=>sdr.setScene(hdrFactorFixture(family,{...standard,specular:0,clearcoat:0})),'specular off');
          controls.specularOff=center(await draw(sdr,LOW_LIGHT));checkDifferent(controls.specularOff,controls.iorHigh,family+' specular');
        }
        if(family!=='ior-specular'){
          await wait(()=>sdr.setScene(hdrFactorFixture(family,{...standard,clearcoat:0})),'clearcoat off');
          controls.clearcoatOff=center(await draw(sdr,LOW_LIGHT));checkDifferent(controls.clearcoatOff,low,family+' clearcoat');
        }
        await wait(()=>sdr.dispose(),'SDR dispose');sdr.device.destroy();renderer=undefined;
        const hdr=await make(true,family);
        await wait(()=>hdr.setScene(hdrFactorFixture(family,standard)),'HDR scene');
        const high=center(await draw(hdr,HIGH_LIGHT));await wait(()=>hdr.setHdrExposure(.5),'half exposure');
        const half=center(await draw(hdr,HIGH_LIGHT));const bounds=[];let aboveOne=0;
        for(let c=0;c<3;c++){
          const b=base[c]!,l=low[c]!,v=high[c]!,h=half[c]!;
          if(b>250||l>250)throw new Error('SDR reference clipped: '+JSON.stringify({family,c,b,l}));
          const min=Math.max(0,decode(b-1.5)+LIGHT_RATIO*(decode(l-1.5)-decode(b+1.5)));
          const max=Math.max(0,decode(b+1.5)+LIGHT_RATIO*(decode(l+1.5)-decode(b-1.5)));
          if(min>1){aboveOne++;if(highSdr[c]!<252)throw new Error('high SDR did not clamp');}
          if(v<encode(min)-3||v>encode(max)+3||h<encode(min*.5)-3||h>encode(max*.5)+3)
            throw new Error('HDR/exposure oracle mismatch: '+JSON.stringify({family,c,b,l,v,h,min,max}));
          bounds.push({channel:c,base:b,low:l,sdr:highSdr[c],hdr:v,half:h,linear:[min,max]});
        }
        if(!aboveOne)throw new Error('No channel proven above 1: '+family+' '+JSON.stringify(bounds));
        await wait(()=>hdr.setHdrExposure(1),'restore exposure');
        const hdrControls:Record<string,number[]>={};
        hdrControls.standard=center(await draw(hdr,LOW_LIGHT));
        await wait(()=>hdr.setScene(hdrFactorFixture(family,iorControl)),'HDR IOR low');hdrControls.iorLow=center(await draw(hdr,LOW_LIGHT));
        await wait(()=>hdr.setScene(hdrFactorFixture(family,iorReference)),'HDR IOR high');hdrControls.iorHigh=center(await draw(hdr,LOW_LIGHT));
        checkDifferent(hdrControls.iorLow,hdrControls.iorHigh,family+' HDR IOR');
        if(family!=='ior-clearcoat'){
          await wait(()=>hdr.setScene(hdrFactorFixture(family,{...standard,specular:0,clearcoat:0})),'HDR specular off');
          hdrControls.specularOff=center(await draw(hdr,LOW_LIGHT));checkDifferent(hdrControls.specularOff,hdrControls.iorHigh,family+' HDR specular');
        }
        if(family!=='ior-specular'){
          await wait(()=>hdr.setScene(hdrFactorFixture(family,{...standard,clearcoat:0})),'HDR clearcoat off');
          hdrControls.clearcoatOff=center(await draw(hdr,LOW_LIGHT));checkDifferent(hdrControls.clearcoatOff,hdrControls.standard,family+' HDR clearcoat');
        }
        results.push({family,bounds,controls,hdrControls});
        await wait(()=>hdr.dispose(),'HDR dispose');hdr.device.destroy();renderer=undefined;
      }
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({results,scope:'factor-only OPAQUE single-sided untextured scenes, one SDR reference pixel; no general BRDF or HDR-display claim'},null,2);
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
