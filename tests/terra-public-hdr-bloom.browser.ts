import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { hdrBloomFixture } from './terra-public-hdr-bloom-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLElement>('#result')!;
const frame = { viewProjectionMatrix: new Float32Array([.9,0,0,0,0,.9,0,0,0,0,.5,0,0,0,.5,1]), cameraPosition: [0,0,4] as const };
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
      canvas.width=128;canvas.height=128;
      const options={threshold:1,knee:0,radius:8,intensity:1};
      const make=async(bloom:typeof options | undefined)=>{
        const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',outputColor:'hdr-reinhard',...(bloom?{hdrBloom:bloom}:{})});
        try{renderer=await wait(()=>opening,'renderer setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const target=renderer;target.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
        void target.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('Device lost: '+info.message);});return target;
      };
      const draw=async(target:TerraStaticGlbRenderer)=>{
        target.render(frame,{directLights:[]});await wait(()=>target.device.queue.onSubmittedWorkDone(),'frame fence');
        const image=await wait(pixels,'canvas capture');
        for(let i=3;i<image.length;i+=4)if(image[i]!==255)throw new Error('Canvas must remain opaque');return image;
      };
      const compare=(a:Uint8ClampedArray,b:Uint8ClampedArray,label:string)=>{
        const changed=difference(a,b,1);if(changed>0)throw new Error(label+' differs by >1 byte at '+changed+' pixels');
      };
      const without=await make(undefined);
      await wait(()=>without.setScene(hdrBloomFixture(true)),'bright reference');const base=await draw(without);
      await wait(()=>without.setScene(hdrBloomFixture(false)),'dark reference');const darkBase=await draw(without);
      await wait(()=>without.dispose(),'reference dispose');without.device.destroy();renderer=undefined;
      const zero=await make({...options,intensity:0});
      await wait(()=>zero.setScene(hdrBloomFixture(true)),'zero intensity scene');const zeroImage=await draw(zero);compare(base,zeroImage,'intensity zero');
      await wait(()=>zero.dispose(),'zero dispose');zero.device.destroy();renderer=undefined;
      const highThreshold=await make({...options,threshold:8});
      await wait(()=>highThreshold.setScene(hdrBloomFixture(true)),'high threshold scene');const noExtract=await draw(highThreshold);compare(base,noExtract,'high threshold');
      await wait(()=>highThreshold.dispose(),'threshold dispose');highThreshold.device.destroy();renderer=undefined;
      const active=await make(options);
      await wait(()=>active.setScene(hdrBloomFixture(false)),'dark marker scene');const dark=await draw(active);compare(darkBase,dark,'below threshold');
      await wait(()=>active.setScene(hdrBloomFixture(true)),'active marker scene');const full=await draw(active);
      const index=(x:number,y:number)=>(y*128+x)*4;
      let haloCount=0,farChanged=0;
      for(let y=60;y<69;y++)for(let x=69;x<79;x++){
        const p=index(x,y);if(full[p]!>base[p]!+3)haloCount++;
      }
      for(let y=55;y<73;y++)for(let x=10;x<25;x++){
        const p=index(x,y);if(Math.max(...[0,1,2].map(c=>Math.abs(full[p+c]!-base[p+c]!)))>1)farChanged++;
      }
      const center=index(64,64),far=index(16,64);
      if(base[center]!<=base[far]!+30)throw new Error('Bright source geometry missing');
      if(haloCount<4||farChanged!==0)throw new Error('Halo or far control failed: '+JSON.stringify({haloCount,farChanged}));
      await wait(()=>active.setHdrExposure(.5),'half exposure');const half=await draw(active);
      const inverse=(byte:number)=>{
        const v=decode(byte);if(v>=.98)throw new Error('Exposure reference near clipping');
        return v/(1-v);
      };
      let exposureChecked=0;
      for(let y=60;y<69;y++)for(let x=69;x<79;x++){
        const p=index(x,y),v=full[p]!,h=half[p]!;
        if(v<=base[p]!+3||v<16||v>220||h>220)continue;
        const min=inverse(Math.max(0,v-2))*.5,max=inverse(Math.min(220,v+2))*.5;
        const hv=inverse(h);
        if(hv<min-.012||hv>max+.012)throw new Error('Exposure order mismatch: '+JSON.stringify({x,y,v,h,min,max,hv}));
        exposureChecked++;
      }
      if(exposureChecked<4)throw new Error('Too few unsaturated halo samples for exposure check: '+exposureChecked);
      canvas.width=64;canvas.height=64;await wait(()=>active.prepareHdrTarget(),'resize');
      const resized=await draw(active),center64=(32*64+32)*4,far64=(32*64+8)*4;
      if(resized[center64]!<=resized[far64]!+15)throw new Error('Resize lost source geometry');
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({haloCount,farChanged,exposureChecked,scope:'one synthetic emissive marker on an opaque receiver, SDR canvas; no general bloom quality or performance claim'},null,2);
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
