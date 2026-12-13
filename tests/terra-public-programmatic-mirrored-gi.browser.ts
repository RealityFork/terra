import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { programmaticMirroredGiFixture } from './terra-public-programmatic-mirrored-gi-fixture.ts';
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

const linear = (value: number) => {
  const encoded = value / 255;
  return encoded <= 0.04045 ? encoded / 12.92 : Math.pow((encoded + 0.055) / 1.055, 2.4);
};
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
      const opening = createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded', patchGi: { radius: 6, minNormalDot: -1, historyWeight: 0 } });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) {
        retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
        throw error;
      }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      await wait(() => owned.setProgrammaticScene(programmaticMirroredGiFixture()), 'scene setup');
      if (owned.patchGiStatus.state !== 'ready' || owned.patchGiStatus.patchCount !== 4)
        throw new Error('Expected real four-patch GI: ' + JSON.stringify(owned.patchGiStatus));
      const frame = { viewProjectionMatrix: new Float32Array([0.45,0,0,0, 0,0.45,0,0, 0,0,-0.1,0, 0,0,0.5,1]), cameraPosition: [0,0,5] as const };
      type Light = {kind:'point';light:{position:readonly [number,number,number];intensity:readonly [number,number,number]}} |
        {kind:'directional';light:{directionToLight:readonly [number,number,number];irradiance:readonly [number,number,number]}};
      const sh=new Float32Array(27);sh[0]=sh[1]=sh[2]=2*Math.sqrt(Math.PI)*.12;
      const draw=async(gi:boolean,lights:Light[],environment=false)=>{
        await wait(()=>owned.setDiffuseEnvironmentSH(environment?sh:null),'environment');
        if(gi)await wait(()=>owned.renderWithPatchGi(frame,{directLights:lights}),'GI');
        else owned.render(frame,{directLights:lights});
        await wait(()=>owned.device.queue.onSubmittedWorkDone(),'fence');
        const rgba=await wait(capture,'capture');
        if(rgba[3]!==255||[...rgba.slice(0,3)].some(v=>v>=250))throw new Error('Clipped or invalid center '+Array.from(rgba));
        return Array.from(rgba.slice(0,3),linear);
      };
      const point=(x:number,z:number):Light[]=>[{kind:'point',light:{position:[x,0,z],intensity:[2,2,2]}}];
      const directional=(x:number,z=1):Light[]=>[{kind:'directional',light:{directionToLight:[x,0,z],irradiance:[.5,.5,.5]}}];
      const diff=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]!);
      const close=(a:number[],b:number[],t=.015)=>a.every((v,i)=>Math.abs(v-b[i]!)<=t);
      const sample=async(sign:number)=>({
        offDirect:await draw(false,[]),offGi:await draw(true,[]),
        nearDirect:await draw(false,point(sign*1.5,1)),nearGi:await draw(true,point(sign*1.5,1)),
        movedDirect:await draw(false,point(sign*1.5,5)),movedGi:await draw(true,point(sign*1.5,5)),
        dirDirect:await draw(false,directional(sign*.5)),dirGi:await draw(true,directional(sign*.5)),
        opposite:await draw(false,directional(-sign*.5,-1)),
        shDirect:await draw(false,[],true),shGi:await draw(true,[],true),
        bothDirect:await draw(false,point(sign*1.5,1),true),bothGi:await draw(true,point(sign*1.5,1),true),
      });
      const normal=await sample(1);
      const state=owned.getProgrammaticSceneState();if(!state)throw new Error('Programmatic state unavailable');
      const matrix=(x:number)=>new Float32Array([x,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
      await wait(()=>owned.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:matrix(-1)}]}),'positive to negative');
      if(owned.patchGiStatus.state!=='ready'||owned.patchGiStatus.patchCount!==4)throw new Error('Mirrored GI unavailable: '+JSON.stringify(owned.patchGiStatus));
      const mirrored=await sample(-1);
      await wait(()=>owned.setProgrammaticScene(programmaticMirroredGiFixture(true)),'initial mirrored reinstall');
      if(owned.patchGiStatus.state!=='ready')throw new Error('Initially mirrored GI unavailable');
      const reinstalled=await sample(-1),mirrorState=owned.getProgrammaticSceneState();if(!mirrorState)throw new Error('Mirrored state unavailable');
      await wait(()=>owned.updateProgrammaticScene({sceneGeneration:mirrorState.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:matrix(1)}]}),'negative to positive');
      if(owned.patchGiStatus.state!=='ready')throw new Error('Restored positive GI unavailable');
      const restored=await sample(1);
      for(const key of Object.keys(normal) as (keyof typeof normal)[]){
        if(!close(mirrored[key],reinstalled[key]))throw new Error('Mirrored update vs reinstall mismatch '+key);
        if(!close(normal[key],restored[key]))throw new Error('Positive restore mismatch '+key);
      }
      for(const [name,value] of Object.entries({normal,mirrored})){
        const bounce=diff(value.nearGi,value.nearDirect),moved=diff(value.movedGi,value.movedDirect);
        const both=diff(value.bothGi,value.bothDirect);
        if(!close(value.offDirect,value.offGi)||Math.max(...value.offGi)>.015||
           !close(value.shDirect,value.shGi)||Math.max(...both)<.008||!close(bounce,both,.01)||
           Math.max(...bounce)<.008||Math.max(...diff(bounce,moved).map(Math.abs))<.005||
           Math.max(...diff(value.dirDirect,value.opposite).map(Math.abs))<.005)
          throw new Error(name+' light/bounce control failed '+JSON.stringify(value));
      }
      for(const key of Object.keys(normal) as (keyof typeof normal)[])if(!close(normal[key],mirrored[key]))
        throw new Error('Mirror parity failed '+key+': '+JSON.stringify({normal,mirrored}));
      const results={normal,mirrored,reinstalled,restored};
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Programmatic GI sign-changing transforms on one synthetic scene.\\n' +
        JSON.stringify({ results, patchGi: owned.patchGiStatus,
          capture: 'center pixel from browser PNG after queue completion, sRGB converted to linear' }, null, 2);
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
