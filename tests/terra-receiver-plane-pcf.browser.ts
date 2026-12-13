import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { compactReceiverPlaneFixture, receiverPlaneFixture } from './terra-receiver-plane-fixture.ts';
import { receiverPlaneFallbackProbe } from './terra-receiver-plane-fallback-probe.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}
function linear(value: number): number {
  const c = value / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [], operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 120_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const op = start(); operations.add(op);
      void op.then(() => operations.delete(op), () => operations.delete(op));
      let timer = 0;
      try { return await Promise.race([op, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const frame = { viewProjectionMatrix: new Float32Array([2/3,0,0,0, 0,2/3,0,0, 0,0,-0.5,0, 0,0,0.7,1]), cameraPosition: [0,0,5] as const };
      const results: unknown[] = []; let improvements=0;
      let fallbackProbe: Awaited<ReturnType<typeof receiverPlaneFallbackProbe>> | undefined;
      for (const size of [256,512]) for (const slope of [1.2,1.6]) {
        const light = { direction: [slope,0,1] as const, radiance: [1,1,1] as const };
        const directLights = [{kind:'directional' as const,light:{directionToLight:light.direction,irradiance:light.radiance}}];
        const absent = {mask:false,back:false,mirrored:false,doubleSided:false,noCaster:true};
        const images: Uint8ClampedArray[] = [];
        for (const filter of ['legacy','receiver-plane-pcf'] as const) {
          const opening = createTerraStaticGlbRenderer(canvas, { directLighting:'bounded', directionalShadow:{mapSize:size},
            ...(filter==='receiver-plane-pcf'?{directionalShadowFilter:'receiver-plane-pcf' as const}:{}) });
          try { renderer=await wait(()=>opening,'renderer setup'); }
          catch(error) {retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
          const owned=renderer;
          owned.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
          void owned.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
          const draw = async (bytes:Uint8Array, useShadow:boolean) => {
            await wait(()=>owned.setScene(bytes),'scene');
            if(owned.activeDrawCount!==3) throw new Error('missing fixture draws');
            if(useShadow) {const outcome=await wait(()=>owned.renderWithDirectionalShadow(frame,light),'shadow frame');
              if(outcome.mode!=='shadow')throw new Error('shadow fallback: '+JSON.stringify(outcome));}
            else owned.render(frame,{directLights});
            await wait(()=>owned.device.queue.onSubmittedWorkDone(),'frame fence');
            return wait(capture,'canvas capture');
          };
          const direct=await draw(receiverPlaneFixture(absent,0.5),false);
          const clearCaster=await draw(receiverPlaneFixture(absent,0.5),true);
          if(filter==='legacy') {images.push(direct,clearCaster);}
          else {
            images.push(direct,clearCaster);
            const stats = (a:Uint8ClampedArray,b:Uint8ClampedArray,x0:number,x1:number,y0=-0.25,y1=0.25) => {
              let sum=0,dark=0,count=0,lit=0;
              for(let y=0;y<canvas.height;y++)for(let x=0;x<canvas.width;x++){
                const wx=((x+.5)/canvas.width*2-1)*1.5,wy=(1-(y+.5)/canvas.height*2)*1.5;
                if(wx<x0||wx>x1||wy<y0||wy>y1)continue;
                const at=(y*canvas.width+x)*4,diff=linear(a[at]!)-linear(b[at]!);
                sum+=Math.abs(diff);if(diff>0.01)dark++;if(linear(a[at]!)>0.03)lit++;count++;
              }
              if(!count||lit<count*.9)throw new Error('ROI not visibly lit');
              return {meanAbsolute:sum/count,dark,count};
            };
            const oldAcne=stats(images[0]!,images[1]!,0.5,1.15);
            const newAcne=stats(images[2]!,images[3]!,0.5,1.15);
            if(newAcne.meanAbsolute>oldAcne.meanAbsolute+0.006)throw new Error('Receiver-plane increased no-caster error: '+JSON.stringify({size,slope,oldAcne,newAcne}));
            if(oldAcne.meanAbsolute-newAcne.meanAbsolute>0.01)improvements++;
            const checks=[];
            for(const mask of [false,true])for(const mirrored of [false,true])for(const height of (mask?[0.5]:[0.5,0.1])) {
              const variant={mask,back:false,mirrored,doubleSided:false};
              const off=await draw(receiverPlaneFixture({...variant,noCaster:true},height),true);
              const on=await draw(receiverPlaneFixture(variant,height),true);
              const shift=slope*height;
              const localLow=height===0.1?-0.39:-0.30,localHigh=height===0.1?-0.32:-0.18;
              const low=stats(off,on,-shift+localLow,-shift+localHigh,-0.20,0.20);
              // At 256 the oblique light's PCF footprint reaches roughly .09 world units.
              // Keep the asserted high half inside its alpha region; retain the edge as a raw diagnostic.
              const high=height===0.5?stats(off,on,-shift+0.12,-shift+0.16,-0.20,0.20):null;
              const edge=height===0.5?stats(off,on,-shift+0.04,-shift+0.12,-0.20,0.20):null;
              const lowExpected=!mask||mirrored,highExpected=!mask||!mirrored;
              for(const [region,expected] of [[low,lowExpected],...(high?[[high,highExpected] as const]:[])] as const) {
                if(expected ? region.dark<region.count*.25 : region.dark>region.count*.02)
                  throw new Error('Caster shadow or MASK discard mismatch: '+JSON.stringify({size,slope,mask,mirrored,height,region,expected}));
              }
              checks.push({mask,mirrored,height,low,high,edge});
            }
            results.push({size,slope,oldAcne,newAcne,checks});
            if(!fallbackProbe) fallbackProbe=await wait(()=>receiverPlaneFallbackProbe(owned.device),'near-singular GPU fallback');
          }
          await wait(()=>owned.dispose(),'renderer dispose');owned.device.destroy();renderer=undefined;
        }
      }
      if(!improvements)throw new Error('No measurable acne reduction across tested angles/map sizes: '+JSON.stringify(results));
      const opening = createTerraStaticGlbRenderer(canvas, { gpuLod:true, gpuLodCompaction:true,
        directLighting:'bounded', directionalShadow:{mapSize:512}, textureTransform:'pbr-uv0', directionalShadowFilter:'receiver-plane-pcf' });
      try {renderer=await wait(()=>opening,'compact renderer');}
      catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
      const compact=renderer;
      compact.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
      void compact.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
      const sh=new Float32Array(27);sh[0]=sh[1]=sh[2]=2*Math.sqrt(Math.PI)*0.4;
      await wait(()=>compact.setDiffuseEnvironmentSH(sh),'compact environment');
      const f=1/Math.tan(.5),near=.1,far=1000;
      const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
      const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
      const compactLight={direction:[0.7,0,1] as const,radiance:[1,1,1] as const};
      const renderCompact = async (back:boolean) => {
      await wait(()=>compact.setScene(compactReceiverPlaneFixture(back)),'compact scene');
      let compactSample: typeof compact.gpuLodDiagnostics = null;
      for(let frameIndex=1;frameIndex<=120&&!compactSample;frameIndex++) {
        const result=await wait(()=>compact.renderWithGpuLodAndDirectionalShadow({viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],timestampSeconds:frameIndex/60,verticalFovRadians:1,nearPlane:near,pixelTolerance:2000},compactLight),'compact combined frame');
        if(result.mode!=='gpu-indirect-shadow'||result.compacted!==true||result.shadowCasterGeometry!=='source'||result.occluderDepthMode!=='disabled')throw new Error('compact fallback: '+JSON.stringify(result));
        await wait(()=>compact.device.queue.onSubmittedWorkDone(),'compact fence');
        await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'compact sample delivery');
        compactSample=compact.gpuLodDiagnostics?.state==='available'?compact.gpuLodDiagnostics:null;
      }
      if(!compactSample||compactSample.state!=='available'||compactSample.visibleInstanceCount!==4||!compactSample.visibleInstancesByLevel?.[0]||!compactSample.visibleInstancesByLevel.slice(1).some(v=>v>0))
        throw new Error('compact actual source/reduced readback missing: '+JSON.stringify(compactSample));
      return {sample:compactSample,image:await wait(capture,'compact shadow capture')};
      };
      const compactFront=await renderCompact(false),compactBack=await renderCompact(true);
      if(compactFront.sample.submittedTriangleInstances!==compactBack.sample.submittedTriangleInstances||
         JSON.stringify(compactFront.sample.visibleInstancesByLevel)!==JSON.stringify(compactBack.sample.visibleInstancesByLevel))
        throw new Error('compact controls differ in indirect counts');
      let compactShadowPixels=0,compactOutsidePixels=0;
      for(let y=Math.floor(canvas.height*.46);y<Math.floor(canvas.height*.54);y++)for(let x=0;x<canvas.width;x++) {
        const at=(y*canvas.width+x)*4,delta=linear(compactBack.image[at]!)-linear(compactFront.image[at]!);
        if(x>=canvas.width*.23&&x<canvas.width*.28&&delta>0.01)compactShadowPixels++;
        if(x>=canvas.width*.72&&x<canvas.width*.80&&Math.abs(delta)>0.01)compactOutsidePixels++;
      }
      if(compactShadowPixels<4||compactOutsidePixels>4)throw new Error('Compact caster shadow or outside control mismatch: '+JSON.stringify({compactShadowPixels,compactOutsidePixels,compactSample:compactFront.sample}));
      results.push({compactSample:compactFront.sample,compactShadowPixels,compactOutsidePixels});
      await wait(()=>compact.dispose(),'compact dispose');compact.device.destroy();renderer=undefined;
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message='Receiver-plane PCF controls on synthetic geometry.\\n'+JSON.stringify({improvements,results,fallbackProbe,
        scope:'Source shadow, two angles/map sizes, MASK/mirror and .1 near-contact; not universal bias/quality.'},null,2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => renderer?.device.destroy());
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => {
        message += '\nLate cleanup completed; device released.'; publish(); button.disabled = false;
      }, error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
