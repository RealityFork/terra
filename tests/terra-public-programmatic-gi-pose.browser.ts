import { createTerraStaticGlbRenderer, estimateTerraStaticGlbRendererSceneBytes, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { snapshotTerraProgrammaticScene, estimateTerraProgrammaticUpdateWorkspaceBytes, estimateProgrammaticStagedGiWorkspaceBytes } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { programmaticGiSample } from './support/terra/fixtures/programmatic-gi-sample.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(target: HTMLCanvasElement = canvas): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => target.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== target.width || bitmap.height !== target.height) throw new Error('Invalid capture dimensions');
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
    let renderer: TerraStaticGlbRenderer | undefined, budgetRenderer: TerraStaticGlbRenderer | undefined;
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
      await wait(() => owned.setProgrammaticScene(programmaticGiSample()), 'programmatic scene setup');
      if (owned.patchGiStatus.state !== 'ready' || owned.patchGiStatus.patchCount !== 4)
        throw new Error('Expected real four-patch GI: ' + JSON.stringify(owned.patchGiStatus));
      const frame = { viewProjectionMatrix: new Float32Array([0.45,0,0,0, 0,0.45,0,0, 0,0,-0.1,0, 0,0,0.5,1]), cameraPosition: [0,0,5] as const };
      const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.12;
      const nearLight = [{ kind: 'point' as const, light: { position: [1.5,0,1] as const, intensity: [2,2,2] as const } }];
      const movedLight = [{ kind: 'point' as const, light: { position: [1.5,0,5] as const, intensity: [2,2,2] as const } }];
      const draw = async (environment: boolean, gi: boolean, lights: typeof nearLight | typeof movedLight) => {
        await wait(() => owned.setDiffuseEnvironmentSH(environment ? sh : null), 'environment update');
        if (gi) await wait(() => owned.renderWithPatchGi(frame, { directLights: lights }), 'GI frame');
        else owned.render(frame, { directLights: lights });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), 'GPU fence');
        const rgba = await wait(capture, 'canvas capture');
        if (rgba[3] !== 255) throw new Error('Invalid alpha');
        if ([...rgba.slice(0, 3)].some(value => value >= 250)) throw new Error('Center pixel is clipped: ' + Array.from(rgba));
        return Array.from(rgba.slice(0, 3), linear);
      };
      const diff=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]!);
      const close=(a:number[],b:number[],t=.012)=>a.every((v,i)=>Math.abs(v-b[i]!)<=t);
      const sample=async()=>({
        offDirect:await draw(false,false,[]),offGi:await draw(false,true,[]),
        nearDirect:await draw(false,false,nearLight),nearGi:await draw(false,true,nearLight),
        movedDirect:await draw(false,false,movedLight),movedGi:await draw(false,true,movedLight),
        shDirect:await draw(true,false,[]),shGi:await draw(true,true,[]),
        bothDirect:await draw(true,false,nearLight),bothGi:await draw(true,true,nearLight),
      });
      const original=await sample();
      const state=owned.getProgrammaticSceneState();
      if(!state||state.nodes.length!==3)throw new Error('Programmatic state missing');
      const receiver=new Float32Array(state.nodes[0]!.localMatrix),donor=new Float32Array(state.nodes[1]!.localMatrix);
      receiver[12]=.2;donor[12]=-.5;
      await wait(()=>owned.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[
        {nodeIndex:state.nodes[0]!.nodeIndex,localMatrix:receiver},{nodeIndex:state.nodes[1]!.nodeIndex,localMatrix:donor},
      ]}),'pose update');
      if(owned.patchGiStatus.state!=='ready'||owned.patchGiStatus.patchCount!==4)throw new Error('Updated GI unavailable: '+JSON.stringify(owned.patchGiStatus));
      const updated=await sample(),bounce=diff(updated.nearGi,updated.nearDirect),movedBounce=diff(updated.movedGi,updated.movedDirect);
      const originalBounce=diff(original.nearGi,original.nearDirect),bothBounce=diff(updated.bothGi,updated.bothDirect);
      if(!close(updated.offDirect,updated.offGi)||Math.max(...updated.offGi)>.015||!close(updated.shDirect,updated.shGi)||
         Math.max(...bounce)<.008||Math.max(...diff(bounce,movedBounce).map(Math.abs))<.005||
         Math.max(...bothBounce)<.008||!close(bounce,bothBounce,.01))
        throw new Error('Updated pose GI/light/SH controls failed '+JSON.stringify({updated,bounce,movedBounce,bothBounce}));
      if(Math.max(...diff(bounce,originalBounce).map(Math.abs))<.001)
        throw new Error('Pose change did not change isolated bounce '+JSON.stringify({originalBounce,bounce}));
      const afterPose=owned.getProgrammaticSceneState()!;
      for(const [label,bad] of [['singular',new Float32Array([0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1])]] as const){
        let rejected=false;try{await wait(()=>owned.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:state.nodes[1]!.nodeIndex,localMatrix:bad}]}),label);}catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;rejected=true;}
        if(!rejected||owned.patchGiStatus.state!=='ready'||owned.getProgrammaticSceneState()?.poseRevision!==afterPose.poseRevision)
          throw new Error(label+' did not preserve pose/GI');
        const after=await sample();for(const key of Object.keys(updated) as (keyof typeof updated)[])
          if(!close(updated[key],after[key]))throw new Error(label+' changed '+key);
      }
      const reference=programmaticGiSample();reference.roots[0]!.setLocalMatrix(receiver);reference.roots[1]!.setLocalMatrix(donor);
      await wait(()=>owned.setProgrammaticScene(reference),'full reinstall');
      if(owned.patchGiStatus.state!=='ready')throw new Error('Reinstalled GI unavailable');
      const reinstalled=await sample();
      for(const key of Object.keys(updated) as (keyof typeof updated)[])
        if(!close(updated[key],reinstalled[key]))throw new Error('Updated pose vs reinstall mismatch '+key+': '+JSON.stringify({updated,reinstalled}));
      // Derive a cap that admits the initial scene yet is one byte below the staged update preflight.
      const budgetInput=programmaticGiSample(),snapshot=snapshotTerraProgrammaticScene(budgetInput);
      const estimate=estimateTerraStaticGlbRendererSceneBytes(snapshot.parsed),giBytes=4*3*72;
      const reservation=snapshot.snapshotBytes+Math.max(snapshot.gpuBytes,estimate.gpuBytes)+giBytes;
      const cap=reservation+estimateTerraProgrammaticUpdateWorkspaceBytes(snapshot.updateState)+80+
        estimateProgrammaticStagedGiWorkspaceBytes(snapshot.parsed,snapshot.updateState,4)+giBytes-1;
      if(cap<=reservation)throw new Error('Budget test has no initial/update gap');
      const budgetCanvas=document.createElement('canvas');budgetCanvas.width=canvas.width;budgetCanvas.height=canvas.height;
      const budgetOpening=createTerraStaticGlbRenderer(budgetCanvas,{directLighting:'bounded',patchGi:{radius:6,minNormalDot:-1,historyWeight:0},maxSceneCpuBytes:cap});
      try{budgetRenderer=await wait(()=>budgetOpening,'budget renderer');}catch(error){
        retirements.push(()=>budgetOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;
      }
      const limited=budgetRenderer;limited.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
      void limited.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('budget device lost: '+info.message);});
      await wait(()=>limited.setProgrammaticScene(budgetInput),'budget scene');
      if(limited.patchGiStatus.state!=='ready')throw new Error('Budget initial GI unavailable '+JSON.stringify(limited.patchGiStatus));
      const budgetState=limited.getProgrammaticSceneState()!;
      const budgetFrame=async()=>{
        await wait(()=>limited.renderWithPatchGi(frame,{directLights:nearLight}),'budget GI');
        await wait(()=>limited.device.queue.onSubmittedWorkDone(),'budget fence');
        return Array.from((await wait(()=>capture(budgetCanvas),'budget capture')).slice(0,3),linear);
      };
      const budgetBefore=await budgetFrame(),budgetMatrix=new Float32Array(budgetState.nodes[0]!.localMatrix);budgetMatrix[12]=.2;
      let budgetRejected=false;try{await wait(()=>limited.updateProgrammaticScene({sceneGeneration:budgetState.sceneGeneration,nodes:[{nodeIndex:budgetState.nodes[0]!.nodeIndex,localMatrix:budgetMatrix}]}),'budget update');}
      catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;if(!/budget|limit/i.test(String(error)))throw error;budgetRejected=true;}
      if(!budgetRejected||limited.patchGiStatus.state!=='ready'||limited.getProgrammaticSceneState()?.poseRevision!==budgetState.poseRevision)
        throw new Error('Budget rejection did not preserve old GI/pose');
      const budgetAfter=await budgetFrame();if(!close(budgetBefore,budgetAfter))throw new Error('Budget rejection changed GI pixels');
      const results={original,updated,reinstalled,originalBounce,bounce,movedBounce,bothBounce,cap,budgetBefore,budgetAfter};
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Transactional programmatic GI pose update on one synthetic scene.\\n' +
        JSON.stringify({ results, patchGi: owned.patchGiStatus,
          capture: 'center pixel from browser PNG after queue completion, sRGB converted to linear' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      if (budgetRenderer) retirements.push(() => budgetRenderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => {renderer?.device.destroy();budgetRenderer?.device.destroy();});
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
