import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { hdrBlendFixture, hdrBlendExpected, type HdrBlendFixtureOptions } from './terra-public-hdr-blend-fixture.ts';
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
    const deadline = performance.now() + 60_000;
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
      const frame={viewProjectionMatrix:new Float32Array([1,0,0,0, 0,1,0,0, 0,0,-.5,0, 0,0,.7,1]),cameraPosition:[0,0,5] as const};
      const variants:Array<{name:string; options:HdrBlendFixtureOptions}>=[
        {name:'ordered',options:{}},{name:'reversed',options:{reverse:true}},
        {name:'alpha-zero',options:{nearAlpha:0}},{name:'alpha-one',options:{nearAlpha:1}},
        {name:'opaque-occluder',options:{occluder:true}},
      ];
      const reports:unknown[]=[];
      for(const hdr of [false,true]) {
        const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
        try{renderer=await wait(()=>opening,'renderer setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const owned=renderer;
        owned.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void owned.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
        for(const item of variants) {
          await wait(()=>owned.setScene(hdrBlendFixture(item.options)),item.name+' scene');
          const count=item.options.occluder?4:3;
          if(owned.activeDrawCount!==count)throw new Error('draw count mismatch: '+JSON.stringify({name:item.name,actual:owned.activeDrawCount,expected:count}));
          owned.render(frame,{directLights:[]});
          await wait(()=>owned.device.queue.onSubmittedWorkDone(),item.name+' GPU fence');
          const rgba=await wait(capture,item.name+' canvas capture');
          if(rgba[3]!==255)throw new Error('invalid output alpha: '+rgba[3]);
          const actual=Array.from(rgba.slice(0,3)),expected=hdrBlendExpected(item.options,hdr);
          if(actual.some((v,i)=>Math.abs(v-expected[i]!)>3))throw new Error('blend oracle mismatch: '+JSON.stringify({hdr,name:item.name,actual,expected}));
          reports.push({hdr,name:item.name,actual,expected});
        }
        await wait(()=>owned.dispose(),'renderer dispose');owned.device.destroy();renderer=undefined;
      }
      const expectedOrder=hdrBlendExpected({},true), expectedReversed=hdrBlendExpected({reverse:true},true);
      const sdrOrder=hdrBlendExpected({},false);
      if(!expectedOrder.some((v,i)=>Math.abs(v-expectedReversed[i]!)>5)||
         !expectedOrder.some((v,i)=>Math.abs(v-sdrOrder[i]!)>5))throw new Error('oracle controls insufficiently distinct');
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message='Public HDR blend-before-tone controls and actual SDR comparison.\\n'+
        JSON.stringify({reports,scope:'one synthetic non-intersecting scene, center PNG pixel, SDR canvas; no general transparency or HDR display claim'},null,2);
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
