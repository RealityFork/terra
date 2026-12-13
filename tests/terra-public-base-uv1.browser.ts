import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { baseUv1Fixture, type BaseUv1Variant } from './terra-public-base-uv1-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const image = await createImageBitmap(blob);
  try {
    if (!image.width || !image.height || image.width !== canvas.width || image.height !== canvas.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas');
    scratch.width = image.width; scratch.height = image.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(image, 0, 0);
    return context.getImageData(0, 0, image.width, image.height).data;
  } finally { image.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined;
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [];
    const operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 60_000;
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
      const make=async(bloom:boolean)=>{
        const opening=createTerraStaticGlbRenderer(canvas,{textureTransform:'pbr-uv1',directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:64},outputColor:'hdr-reinhard',...(bloom?{hdrBloom:{threshold:.5,knee:0,radius:4,intensity:1}}:{})});
        try { renderer=await wait(()=>opening,'renderer setup'); }
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        const target=renderer;target.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void target.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});return target;
      };
      const focal=1/Math.tan(.5),view=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,-2,1]);
      const projection=new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]);
      const frame={viewProjectionMatrix:new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,1.9019019,2]),cameraPosition:[0,0,2] as const};
      const lights=[{kind:'directional' as const,light:{directionToLight:[0,0,1] as const,irradiance:[16,16,16] as const}}];
      const draw=async(target:TerraStaticGlbRenderer,variant:BaseUv1Variant)=>{
        await wait(()=>target.setScene(baseUv1Fixture(variant)),variant+' scene');
        if(target.activeDrawCount!==1)throw new Error('Expected one draw: '+variant);
        target.render(frame,{directLights:lights});await wait(()=>target.device.queue.onSubmittedWorkDone(),'GPU fence');return wait(capture,'capture');
      };
      const plain=await make(false), noBloom=await draw(plain,'uv1');
      await wait(()=>plain.dispose(),'plain dispose');plain.device.destroy();renderer=undefined;
      const owned=await make(true),actual=await draw(owned,'uv1'),reference=await draw(owned,'reference'),
        wrong=await draw(owned,'wrong-uv'),noTransform=await draw(owned,'no-transform');
      if(!actual.length||[reference,wrong,noTransform,noBloom].some(data=>data.length!==actual.length))throw new Error('Capture dimensions differ');
      let parityMax=0,wrongChanged=0,transformChanged=0,bloomChanged=0,min=255,max=0;
      for(let i=0;i<actual.length;i+=4){
        let w=false,t=false,b=false;
        for(let c=0;c<3;c++){
          const v=actual[i+c]!;min=Math.min(min,v);max=Math.max(max,v);
          parityMax=Math.max(parityMax,Math.abs(v-reference[i+c]!));
          if(Math.abs(v-wrong[i+c]!)>3)w=true;if(Math.abs(v-noTransform[i+c]!)>3)t=true;
          if(Math.abs(v-noBloom[i+c]!)>3)b=true;
        }
        if(w)wrongChanged++;if(t)transformChanged++;if(b)bloomChanged++;
        if(actual[i+3]!==255)throw new Error('Expected opaque capture');
      }
      if(max-min<8||parityMax>2||wrongChanged<20||transformChanged<20||bloomChanged<20)
        throw new Error('UV/bloom controls failed: '+JSON.stringify({min,max,parityMax,wrongChanged,transformChanged,bloomChanged}));
      await wait(()=>owned.setScene(baseUv1Fixture('uv1')),'restore actual scene');
      let rejected=false;try{await wait(()=>owned.setScene(baseUv1Fixture('missing-uv1')),'missing UV1');}
      catch(error){if(/timed out|deadline/i.test(String(error)))throw error;if(!/texcoord|uv1/i.test(String(error)))throw error;rejected=true;}
      if(!rejected)throw new Error('Missing selected UV1 unexpectedly accepted');
      owned.render(frame,{directLights:lights});await wait(()=>owned.device.queue.onSubmittedWorkDone(),'retained scene fence');
      const retained=await wait(capture,'retained capture');let retainedMax=0;
      for(let i=0;i<actual.length;i++)retainedMax=Math.max(retainedMax,Math.abs(actual[i]!-retained[i]!));
      if(retainedMax>2)throw new Error('Rejected scene changed current frame: '+retainedMax);
      owned.render(frame);await wait(()=>owned.device.queue.onSubmittedWorkDone(),'default frame fence');
      const defaultImage=await wait(capture,'default capture');
      const lod=await wait(()=>owned.renderWithGpuLod({viewFromWorld:view,projectionFromView:projection,cameraPosition:frame.cameraPosition,timestampSeconds:1,verticalFovRadians:1,nearPlane:.1,pixelTolerance:2}),'LOD');
      if(lod.mode!=='direct-fallback'||!/uv1|texcoord/i.test(lod.reason??''))throw new Error('Expected UV1 LOD fallback: '+JSON.stringify(lod));
      await wait(()=>owned.device.queue.onSubmittedWorkDone(),'LOD fence');const lodImage=await wait(capture,'LOD capture');
      const shadow=await wait(()=>owned.renderWithDirectionalShadow(frame,{direction:[0,0,1],radiance:[1,1,1]}),'shadow');
      if(shadow.mode!=='direct-fallback'||!/uv1|texcoord/i.test(shadow.reason??''))throw new Error('Expected UV1 shadow fallback: '+JSON.stringify(shadow));
      await wait(()=>owned.device.queue.onSubmittedWorkDone(),'shadow fence');const shadowImage=await wait(capture,'shadow capture');
      let lodMax=0,shadowMax=0;for(let i=0;i<defaultImage.length;i++){lodMax=Math.max(lodMax,Math.abs(defaultImage[i]!-lodImage[i]!));shadowMax=Math.max(shadowMax,Math.abs(defaultImage[i]!-shadowImage[i]!));}
      if(lodMax>2||shadowMax>2)throw new Error('Fallback parity failed: '+JSON.stringify({lodMax,shadowMax}));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU error delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({parityMax,wrongChanged,transformChanged,bloomChanged,retainedMax,lodMax,shadowMax,scope:'one synthetic OPAQUE texture and camera on SDR canvas; no general quality claim'},null,2);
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
