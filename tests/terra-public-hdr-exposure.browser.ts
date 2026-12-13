import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildTerraStaticRendererEmissiveFixture } from './terra-static-glb-renderer-emissive-strength-fixture.ts';
import { hdrBlendFixture } from './terra-public-hdr-blend-fixture.ts';
import { hdrExposureOracle as oracle } from './terra-public-hdr-exposure-oracle.ts';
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
    return context.getImageData(Math.floor(bitmap.width / 2), Math.floor(bitmap.height / 2), 1, 1).data;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [], operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 90_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms);
      })]); } finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const marker=buildTerraStaticRendererEmissiveFixture({emissiveFactor:[.25,.5,1],strength:4,required:true,baseColor:[0,0,0,1]});
      const frame={viewProjectionMatrix:new Float32Array([1,0,0,0,0,1,0,0,0,0,-.5,0,0,0,.7,1]),cameraPosition:[0,0,5] as const};
      canvas.width=256;canvas.height=256;
      const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',outputColor:'hdr-reinhard'});
      try{renderer=await wait(()=>opening,'HDR renderer setup');}
      catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
      const owned=renderer;
      owned.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
      void owned.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
      await wait(()=>owned.setScene(marker),'marker scene');
      const draw=async()=>{owned.render(frame,{directLights:[]});await wait(()=>owned.device.queue.onSubmittedWorkDone(),'frame fence');
        const rgba=await wait(capture,'canvas capture');if(rgba[3]!==255)throw new Error('invalid canvas alpha');return Array.from(rgba.slice(0,3));};
      const check=(actual:number[],expected:number[],label:string)=>{
        if(actual.some((v,i)=>Math.abs(v-expected[i]!)>3))throw new Error(label+': '+JSON.stringify({actual,expected}));
      };
      const defaultPixel=await draw();check(defaultPixel,oracle([1,2,4],1),'default exposure');
      const markerResults=[];
      for(const exposure of [0,.5,1,2]) {
        await wait(()=>owned.setHdrExposure(exposure),'exposure update');
        const pixel=await draw(),expected=oracle([1,2,4],exposure);check(pixel,expected,'marker exposure '+exposure);
        markerResults.push({exposure,pixel,expected});
      }
      await wait(()=>owned.setScene(hdrBlendFixture()),'BLEND scene');
      if(owned.activeDrawCount!==3)throw new Error('BLEND draw count: '+owned.activeDrawCount);
      const blendResults=[];
      for(const exposure of [0,.5,1,2]) {
        await wait(()=>owned.setHdrExposure(exposure),'blend exposure');
        const pixel=await draw(),expected=oracle([2.075,1.65,.725],exposure);
        check(pixel,expected,'blend exposure '+exposure);blendResults.push({exposure,pixel,expected});
      }
      await wait(()=>owned.setScene(marker),'marker replacement');
      const afterScene=await draw();check(afterScene,oracle([1,2,4],2),'exposure after scene swap');
      canvas.width=128;canvas.height=128;
      await wait(()=>owned.prepareHdrTarget(),'HDR resize');
      const afterResize=await draw();check(afterResize,oracle([1,2,4],2),'exposure after resize');
      for(const invalid of [-1,65,NaN,Infinity]) {
        let rejected=false;
        try{await wait(()=>owned.setHdrExposure(invalid),'invalid exposure');}
        catch(error){if(/timed out|deadline/i.test(String(error)))throw error;rejected=true;}
        if(!rejected)throw new Error('invalid exposure accepted: '+invalid);
      }
      const afterInvalid=await draw();check(afterInvalid,oracle([1,2,4],2),'exposure after invalid updates');
      await wait(()=>owned.dispose(),'HDR dispose');owned.device.destroy();renderer=undefined;
      const fogPixels = [];
      for (const edgeAa of [false, true]) {
        const color = [0.2, 0.15, 0.1] as const;
        renderer = await wait(() => createTerraStaticGlbRenderer(canvas, {
          directLighting: 'bounded', outputColor: 'hdr-reinhard', ...(edgeAa ? { hdrEdgeAa: true as const } : {}),
          hdrDistanceFog: { near: 1, far: 9, density: 0.25, colorLinear: color },
        }), 'fog renderer setup');
        const fogRenderer = renderer;
        fogRenderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        await wait(() => fogRenderer.setScene(marker), 'fog marker');
        for (const distance of [3, 6]) {
          // Keep the triangle's screen size fixed while moving it through a 1..9 perspective frustum.
          const vp = new Float32Array([distance,0,0,0, 0,distance,0,0, 0,0,-1.125,-1, 0,0,1.125*(distance-1),distance]);
          fogRenderer.render({ viewProjectionMatrix: vp, cameraPosition: [0,0,distance] }, { directLights: [] });
          await wait(() => fogRenderer.device.queue.onSubmittedWorkDone(), 'fog fence');
          const pixel = Array.from((await wait(capture, 'fog pixel')).slice(0,3));
          const transmittance = Math.exp(-((distance * 0.25) ** 2));
          const expected = oracle([1,2,4].map((v,i) => color[i]! + transmittance * (v-color[i]!)), 1);
          check(pixel, expected, 'fog depth ' + distance);
          fogPixels.push({ edgeAa, distance, pixel, expected });
        }
        await wait(() => fogRenderer.dispose(), 'fog dispose');
        fogRenderer.device.destroy();
        renderer = undefined;
      }
      const sdrOpening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded'});
      try{renderer=await wait(()=>sdrOpening,'SDR renderer setup');}
      catch(error){retirements.push(()=>sdrOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
      renderer.device.addEventListener('uncapturederror',event=>errors.push('SDR: '+event.error.message));
      void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('SDR device lost: '+info.message);});
      let rejected=false;
      try{await wait(()=>renderer!.setHdrExposure(1),'SDR exposure');}
      catch(error){if(/timed out|deadline/i.test(String(error)))throw error;rejected=true;}
      if(!rejected)throw new Error('SDR exposure unexpectedly accepted');
      await wait(()=>renderer!.setScene(marker),'SDR marker');
      renderer.render(frame,{directLights:[]});await wait(()=>renderer!.device.queue.onSubmittedWorkDone(),'SDR fence');
      const sdr=Array.from((await wait(capture,'SDR capture')).slice(0,3));check(sdr,[255,255,255],'SDR remains direct');
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message='HDR exposure is applied once after linear BLEND.\\n'+JSON.stringify({defaultPixel,markerResults,blendResults,afterScene,afterResize,afterInvalid,fogPixels,sdr,
        scope:'one synthetic marker and non-intersecting BLEND scene on SDR canvas; not HDR display validation'},null,2);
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
