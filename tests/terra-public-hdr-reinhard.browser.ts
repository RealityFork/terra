import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildTerraStaticRendererEmissiveFixture } from './terra-static-glb-renderer-emissive-strength-fixture.ts';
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
      const scene=buildTerraStaticRendererEmissiveFixture({emissiveFactor:[0.25,0.5,1],strength:4,required:true,baseColor:[0,0,0,1]});
      const frame={viewProjectionMatrix:new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0.5,1]),cameraPosition:[0,0,5] as const};
      const results: number[][]=[];
      for(const hdr of [false,true]) {
        const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
        try{renderer=await wait(()=>opening,'renderer setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const owned=renderer;
        owned.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void owned.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.reason+' '+info.message);});
        await wait(()=>owned.setScene(scene),'scene');
        if(owned.activeDrawCount!==2)throw new Error('Expected two OPAQUE instance draws; actual=' + owned.activeDrawCount);
        owned.render(frame,{directLights:[]});
        await wait(()=>owned.device.queue.onSubmittedWorkDone(),'GPU fence');
        const pixel=await wait(capture,'canvas capture');
        if(pixel[3]!==255)throw new Error('Unexpected alpha: '+pixel[3]);
        results.push(Array.from(pixel.slice(0,3)));
        await wait(()=>owned.dispose(),'dispose');owned.device.destroy();renderer=undefined;
      }
      const [sdr,hdr]=results;
      const srgb=(v:number)=>v<=0.0031308?12.92*v:1.055*v**(1/2.4)-0.055;
      const expected=[1,2,4].map(v=>Math.round(255*srgb(v/(1+v))));
      const clampedBeforeTone=[1,1,1].map(v=>Math.round(255*srgb(v/(1+v))));
      if(!sdr||!hdr||sdr.some(v=>Math.abs(v-255)>2))throw new Error('SDR control not saturated: '+JSON.stringify({sdr,hdr}));
      if(hdr.some((v,i)=>Math.abs(v-expected[i]!)>3))throw new Error('HDR numerical oracle mismatch: '+JSON.stringify({sdr,hdr,expected}));
      if(hdr[1]!-hdr[0]!<15||hdr[2]!-hdr[1]!<10||hdr.every((v,i)=>Math.abs(v-clampedBeforeTone[i]!)<=3))
        throw new Error('HDR channels collapsed by an early clamp: '+JSON.stringify({hdr,clampedBeforeTone}));
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message='Public HDR Reinhard, exposure 1, vs SDR clamp.\\n'+JSON.stringify({sdr,hdr,expected,clampedBeforeTone,
        capture:'center pixel from canvas PNG after queue completion; not HDR display validation'},null,2);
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
