import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { patchGiShFixture } from './terra-public-patch-gi-sh-fixture.ts';
import { hdrGiMarker, invertHdrByte } from './terra-public-hdr-gi-sh-fixture.ts';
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
      const reports:unknown[]=[];
      const srgb=(v:number)=>v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055;
      const oracle=[1,2,4].map(v=>Math.round(255*srgb(v/(1+v))));
      for(const hdr of [false,true]) {
        const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},
          ...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
        try {renderer=await wait(()=>opening,'renderer setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const owned=renderer;
        owned.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void owned.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.reason+' '+info.message);});
        const markerFrame={viewProjectionMatrix:new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
        await wait(()=>owned.setScene(hdrGiMarker(false)),'marker scene');
        if(owned.patchGiStatus.state!=='ready')throw new Error('marker GI unsupported: '+JSON.stringify(owned.patchGiStatus));
        const markerDraw=async(gi:boolean)=>{
          if(gi)await wait(()=>owned.renderWithPatchGi(markerFrame,{directLights:[]}),'marker GI');
          else owned.render(markerFrame,{directLights:[]});
          await wait(()=>owned.device.queue.onSubmittedWorkDone(),'marker fence');
          const rgba=await wait(capture,'marker capture');return Array.from(rgba.slice(0,3));
        };
        const markerDirect=await markerDraw(false),markerGi=await markerDraw(true),expected=hdr?oracle:[255,255,255];
        if([markerDirect,markerGi].some(pixel=>pixel.some((v,i)=>Math.abs(v-expected[i]!)>3)))
          throw new Error('marker HDR/SDR oracle failed: '+JSON.stringify({hdr,markerDirect,markerGi,expected}));
        if(hdr) {
          await wait(()=>owned.setScene(hdrGiMarker(true)),'unsupported MASK scene');
          const readStatus=()=>owned.patchGiStatus;
          if(readStatus().state!=='unsupported')throw new Error('MASK should be unsupported by GI: '+JSON.stringify(readStatus()));
          const unsupportedReason=readStatus().reason;
          if(!unsupportedReason)throw new Error('unsupported GI must provide a reason');
          let rejected=false;try{await wait(()=>owned.renderWithPatchGi(markerFrame,{directLights:[]}),'unsupported GI');}
          catch(error){if(!(error instanceof Error)||error.message!==unsupportedReason)throw error;rejected=true;}
          if(!rejected)throw new Error('unsupported GI did not reject');
          const afterReject=await markerDraw(false);
          if(afterReject.some((v,i)=>Math.abs(v-oracle[i]!)>3))throw new Error('HDR direct changed after GI rejection: '+JSON.stringify(afterReject));
          await wait(()=>owned.setScene(patchGiShFixture()),'bounce scene');
          if(owned.patchGiStatus.state!=='ready'||owned.patchGiStatus.patchCount!==4)throw new Error('Expected four GI patches: '+JSON.stringify(owned.patchGiStatus));
          const frame={viewProjectionMatrix:new Float32Array([.45,0,0,0,0,.45,0,0,0,0,-.1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
          const sh=new Float32Array(27);sh[0]=sh[1]=sh[2]=2*Math.sqrt(Math.PI)*.12;
          const nearLight=[{kind:'point' as const,light:{position:[1.5,0,1] as const,intensity:[2,2,2] as const}}];
          const movedLight=[{kind:'point' as const,light:{position:[1.5,0,5] as const,intensity:[2,2,2] as const}}];
          const draw=async(environment:boolean,gi:boolean,lights:typeof nearLight|typeof movedLight)=>{
            await wait(()=>owned.setDiffuseEnvironmentSH(environment?sh:null),'environment');
            if(gi)await wait(()=>owned.renderWithPatchGi(frame,{directLights:lights}),'GI frame');
            else owned.render(frame,{directLights:lights});
            await wait(()=>owned.device.queue.onSubmittedWorkDone(),'bounce fence');
            const rgba=await wait(capture,'bounce capture');if(rgba[3]!==255)throw new Error('invalid alpha');
            return Array.from(rgba.slice(0,3),invertHdrByte);
          };
          const offDirect=await draw(false,false,[]),offGi=await draw(false,true,[]);
          const shDirect=await draw(true,false,[]),shGi=await draw(true,true,[]);
          const nearDirect=await draw(false,false,nearLight),nearGi=await draw(false,true,nearLight);
          const movedDirect=await draw(false,false,movedLight),movedGi=await draw(false,true,movedLight);
          const bothDirect=await draw(true,false,nearLight),bothGi=await draw(true,true,nearLight);
          const bothMovedDirect=await draw(true,false,movedLight),bothMovedGi=await draw(true,true,movedLight);
          const delta=(a:typeof offDirect,b:typeof offDirect)=>a.map((x,i)=>({value:x.value-b[i]!.value,error:x.error+b[i]!.error}));
          const near=delta(nearGi,nearDirect),moved=delta(movedGi,movedDirect),both=delta(bothGi,bothDirect),bothMoved=delta(bothMovedGi,bothMovedDirect);
          const noLight=delta(offGi,offDirect),shOnlyGi=delta(shGi,shDirect),shContribution=delta(shDirect,offDirect);
          const validZero=(d:typeof near)=>d.every(x=>Math.abs(x.value)<=x.error);
          const changed=(a:typeof near,b:typeof near)=>a.some((x,i)=>x.value-b[i]!.value>x.error+b[i]!.error);
          const results={offDirect,offGi,shDirect,shGi,near,moved,both,bothMoved,noLight,shOnlyGi,shContribution,afterReject};
          if(!validZero(noLight)||!validZero(shOnlyGi)||!shContribution.some(x=>x.value>x.error+.01))
            throw new Error('no-light or SH-only controls failed: '+JSON.stringify(results));
          if(!near.some(x=>x.value>x.error+.005)||!both.some(x=>x.value>x.error+.005)||!changed(near,moved)||!changed(both,bothMoved))
            throw new Error('moving light must change isolated GI bounce with and without SH: '+JSON.stringify(results));
          if(near.some((x,i)=>Math.abs(x.value-both[i]!.value)>x.error+both[i]!.error)||
             moved.some((x,i)=>Math.abs(x.value-bothMoved[i]!.value)>x.error+bothMoved[i]!.error))
            throw new Error('SH changed bounce beyond encoded quantization: '+JSON.stringify(results));
          reports.push({hdr,markerDirect,markerGi,expected,results,patchGi:owned.patchGiStatus});
        } else reports.push({hdr,markerDirect,markerGi,expected});
        await wait(()=>owned.dispose(),'renderer dispose');owned.device.destroy();renderer=undefined;
      }
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'GPU diagnostics');if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message='Public HDR + patch GI + SH controls.\\n'+JSON.stringify({reports,scope:'Synthetic OPAQUE/MASK scenes; PNG 8-bit inverse interval ±1.5 encoded bytes, samples above 230 rejected; SDR canvas, no HDR-display claim'},null,2);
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
