import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { selectedUvValidationFixture, type SelectedUvVariant } from './terra-public-selected-uv-validation-fixture.ts';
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
      const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded'});
      try{renderer=await wait(()=>opening,'renderer setup');}
      catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
      const owned=renderer;owned.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
      void owned.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
      const frame={viewProjectionMatrix:new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,.5,1]),cameraPosition:[0,0,5] as const};
      const lights=[{kind:'directional' as const,light:{directionToLight:[0,0,1] as const,irradiance:[2,2,2] as const}}];
      const draw=async()=>{
        owned.render(frame,{directLights:lights});await wait(()=>owned.device.queue.onSubmittedWorkDone(),'frame fence');return wait(capture,'capture');
      };
      const compare=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{
        if(!a.length||a.length!==b.length)throw new Error('Capture dimensions differ');
        let max=0,changed=0;for(let i=0;i<a.length;i+=4){let d=false;for(let c=0;c<3;c++){const v=Math.abs(a[i+c]!-b[i+c]!);max=Math.max(max,v);if(v>3)d=true;}if(d)changed++;}return {max,changed};
      };
      const reject=async(bytes:Uint8Array,scene:number,label:string,pattern:RegExp)=>{
        let error:unknown;try{await wait(()=>owned.setScene(bytes,scene),label);}catch(e){error=e;}
        if(!error||/timed out|deadline/i.test(String(error))||!pattern.test(String(error)))throw new Error(label+' did not reject as expected: '+String(error));
      };
      const valid=selectedUvValidationFixture('valid');
      await wait(()=>owned.setScene(valid,0),'valid selected scene');
      if(owned.activeDrawCount!==1)throw new Error('Selected scene must have one draw');
      const actual=await draw();
      await wait(()=>owned.setScene(selectedUvValidationFixture('texture-off'),0),'no texture control');
      const noTexture=await draw(),textureEffect=compare(actual,noTexture);
      if(textureEffect.changed<20)throw new Error('Selected texture is not visible: '+JSON.stringify(textureEffect));
      await wait(()=>owned.setScene(valid,0),'restore selected scene');
      await reject(valid,1,'unsupported selected UV2',/texcoord|uv/i);
      const retained=compare(actual,await draw());
      if(retained.max>2)throw new Error('UV2 rejection changed active scene: '+JSON.stringify(retained));
      const malformed:SelectedUvVariant[]=['negative-uv','bad-texture-index'];
      const malformedResults=[];
      for(const variant of malformed){
        await reject(selectedUvValidationFixture(variant),0,'malformed global '+variant,/texcoord|texture|index|invalid/i);
        const after=compare(actual,await draw());
        if(after.max>2)throw new Error('Malformed global changed active scene: '+JSON.stringify({variant,after}));
        malformedResults.push({variant,after});
      }
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU error delivery');
      if (errors.length) throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({textureEffect,retained,malformedResults,scope:'one synthetic two-scene textured GLB, one camera; no general glTF validation claim'},null,2);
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
