import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { combinedUv1ShadowFixture, type CombinedUv1Control } from './terra-public-uv1-lod-shadow-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(target:HTMLCanvasElement=canvas): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => target.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== target.width || bitmap.height !== target.height) throw new Error('Invalid capture dimensions');
    const scratch = document.createElement('canvas');
    scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const renderers: TerraStaticGlbRenderer[] = [];
    let status = 'fail', message = '', cleanupPending = false;
    const errors: string[] = [];
    const operations = new Set<Promise<unknown>>();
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
      const f = 1 / Math.tan(0.5), near = 0.1, far = 1000;
      const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
      const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      const directFrame = { viewProjectionMatrix: projection, cameraPosition: [0, 0, 0] as const };
      const scene = combinedUv1ShadowFixture(), images: Uint8ClampedArray[] = [], sourceShadows: Uint8ClampedArray[] = [], noCasterShadows: Uint8ClampedArray[] = [], noDirect: Uint8ClampedArray[] = [], snapshots = [], controlSummaries = [];
      const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2 * Math.sqrt(Math.PI) * 0.4;
      const light = { direction: [0.7, 0, 1] as const, radiance: [1, 1, 1] as const };
      const directLights = [{ kind: 'directional' as const, light: { directionToLight: light.direction, irradiance: light.radiance } }];
      for (const compact of [false, true]) {
        const opening = createTerraStaticGlbRenderer(canvas, {
          textureTransform: 'pbr-uv1', gpuLod: true, directionalShadow: { mapSize: 512 }, directLighting: 'bounded', ...(compact ? { gpuLodCompaction: true as const } : {}),
        });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await wait(() => opening, 'renderer setup'); }
        catch (error) {
          retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined));
          throw error;
        }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
        const referenceCanvas=document.createElement('canvas');referenceCanvas.width=canvas.width;referenceCanvas.height=canvas.height;
        const referenceOpening=createTerraStaticGlbRenderer(referenceCanvas,{
          textureTransform:'pbr-uv1',gpuLod:true,maxGpuLodBytes:1,directionalShadow:{mapSize:512},directLighting:'bounded',
        });
        let referenceRenderer:TerraStaticGlbRenderer;
        try { referenceRenderer=await wait(()=>referenceOpening,'reference renderer setup'); }
        catch(error){ retirements.push(()=>referenceOpening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error; }
        renderers.push(referenceRenderer);
        referenceRenderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void referenceRenderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('reference lost: '+info.message);});
        await wait(()=>referenceRenderer.setDiffuseEnvironmentSH(sh),'reference SH');
        const sourceFallback=async()=>{
          const result=await wait(()=>referenceRenderer.renderWithGpuLodAndDirectionalShadow({
            viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],timestampSeconds:1,
            verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001,
          },light),'source shadow fallback');
          if(result.mode!=='shadow-fallback'||result.shadowCasterGeometry!=='source')throw new Error('Expected source shadow fallback: '+JSON.stringify(result));
          await wait(()=>referenceRenderer.device.queue.onSubmittedWorkDone(),'source fallback fence');
          return wait(()=>capture(referenceCanvas),'source fallback capture');
        };
        await wait(()=>referenceRenderer.setScene(scene),'reference scene');
        await wait(() => renderer.setDiffuseEnvironmentSH(sh), 'diffuse environment');
        await wait(() => renderer.setScene(scene), 'scene setup');
        if (renderer.activeDrawCount !== 8) throw new Error('Expected original draws plus four panels');
        renderer.render(directFrame, { directLights: [] });
        await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'no-direct fence');
        noDirect.push(await wait(capture, 'no-direct capture'));
        renderer.render(directFrame, { directLights });
        await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'direct fence');
        images.push(await wait(capture, 'direct capture'));
        const referenceBaseline=await sourceFallback();
        const standalone=async(label:string)=>{
          const result=await wait(()=>renderer.renderWithDirectionalShadow(directFrame,light),label);
          if(result.mode!=='shadow')throw new Error(label+' fallback: '+JSON.stringify(result));
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),label+' fence');
          return wait(capture,label+' capture');
        };
        const sequenceBefore=await standalone('standalone before combined');
        const beforeDifference=sequenceBefore.reduce((n,v,i)=>i%4===3?n:Math.max(n,Math.abs(v-referenceBaseline[i]!)),0);
        sourceShadows.push(sequenceBefore);
        if(beforeDifference>2)throw new Error('Standalone vs budget fallback mismatch: '+beforeDifference);
        let sourceSample: typeof renderer.gpuLodDiagnostics = null;
        for(let i=0;i<120&&!sourceSample;i++){
          const result=await wait(()=>renderer.renderWithGpuLodAndDirectionalShadow({
            viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],
            timestampSeconds:i/60,verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001,
          },light),'source LOD shadow');
          if(result.mode!=='gpu-indirect-shadow'||result.shadowCasterGeometry!=='source'||result.occluderDepthMode!=='disabled'||
             (compact?result.compacted!==true:result.compacted!==undefined))throw new Error('Unexpected source mode: '+JSON.stringify(result));
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'source LOD fence');
          await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'source diagnostics');
          const candidate=renderer.gpuLodDiagnostics;
          if(candidate?.state==='available')sourceSample=candidate;
        }
        if(!sourceSample||sourceSample.state!=='available'||sourceSample.visibleInstanceCount!==8||
          sourceSample.visibleInstancesByLevel?.[0]!==8||sourceSample.visibleInstancesByLevel.slice(1).some(v=>v!==0))
          throw new Error('Source indirect missing: '+JSON.stringify(sourceSample));
        const sourceImage=await wait(capture,'source LOD shadow capture');
        const sourceDiff=sourceImage.reduce((n,v,i)=>i%4===3?n:Math.max(n,Math.abs(v-sourceShadows.at(-1)![i]!)),0);
        if(sourceDiff>2)throw new Error('Standalone shadow/source LOD parity failed: '+sourceDiff);
        const sequenceAfter=await standalone('standalone after combined');
        const afterDifference=sequenceAfter.reduce((n,v,i)=>i%4===3?n:Math.max(n,Math.abs(v-sequenceBefore[i]!)),0);
        if(afterDifference>2)throw new Error('Standalone after combined changed: '+afterDifference);
        let sample: typeof renderer.gpuLodDiagnostics = null;
        for (let frame = 1; frame <= 120 && !sample; frame++) {
          const result = await wait(() => renderer.renderWithGpuLodAndDirectionalShadow({
            viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
            timestampSeconds: frame / 60, verticalFovRadians: 1, nearPlane: near, pixelTolerance: 2000,
          }, light), 'LOD shadow frame');
          if (result.mode !== 'gpu-indirect-shadow' || result.shadowCasterGeometry !== 'source' || result.occluderDepthMode !== 'disabled' ||
              (compact ? result.compacted !== true : result.compacted !== undefined)) {
            throw new Error('Unexpected mode: ' + JSON.stringify(result));
          }
          await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'LOD fence');
          await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'diagnostic delivery');
          const next = renderer.gpuLodDiagnostics;
          sample = next?.state === 'available' && next.frameId !== undefined && sourceSample.frameId !== undefined && next.frameId > sourceSample.frameId ? next : null;
        }
        if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 8 ||
            !sample.visibleInstancesByLevel?.[0] || !sample.visibleInstancesByLevel.slice(1).some(value => value > 0) ||
            (!sample.submittedTriangleInstances || sample.submittedTriangleInstances >= (sourceSample.submittedTriangleInstances ?? 0))) throw new Error('Expected source and reduced indirect draws: ' + JSON.stringify(sample));
        snapshots.push(sample);
        images.push(await wait(capture, 'LOD capture'));
        await wait(()=>renderer.setScene(combinedUv1ShadowFixture('baseline',true)),'same-fit back-facing caster scene');
        noCasterShadows.push(await standalone('standalone back-facing caster'));
        const controls=[];
        for(const name of ['wrong-base','wrong-normal','wrong-ao','flat-normal','ao-off','no-transform'] as CombinedUv1Control[]){
          const bytes=combinedUv1ShadowFixture(name);
          await wait(()=>referenceRenderer.setScene(bytes),name+' reference scene');
          const referenceControl=await sourceFallback();
          await wait(()=>renderer.setScene(bytes),name+' LOD scene');
          const standaloneControl=await standalone(name+' standalone shadow');
          let standaloneParity=0;
          for(let i=0;i<standaloneControl.length;i++)if(i%4!==3)standaloneParity=Math.max(standaloneParity,Math.abs(standaloneControl[i]!-referenceControl[i]!));
          if(standaloneParity>2)throw new Error(name+' standalone/fallback mismatch: '+standaloneParity);
          const result=await wait(()=>renderer.renderWithGpuLodAndDirectionalShadow({
            viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],timestampSeconds:3,
            verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001,
          },light),name+' source LOD');
          if(result.mode!=='gpu-indirect-shadow'||result.shadowCasterGeometry!=='source'||
            (compact?result.compacted!==true:result.compacted!==undefined))throw new Error(name+' wrong LOD mode: '+JSON.stringify(result));
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),name+' LOD fence');
          const controlImage=await wait(capture,name+' LOD image');
          let parity=0,changed=0;
          for(let p=0;p<controlImage.length;p+=4){let delta=0;for(let c=0;c<3;c++)delta=Math.max(delta,Math.abs(controlImage[p+c]!-referenceControl[p+c]!));parity=Math.max(parity,delta);
            if([0,1,2].some(c=>Math.abs(controlImage[p+c]!-sourceImage[p+c]!)>2))changed++;}
          if(parity>2||changed<20)throw new Error(name+' failed source parity/sensitivity: '+JSON.stringify({parity,changed}));
          controls.push({name,standaloneParity,parity,changed});
        }
        controlSummaries.push({compact,controls});
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      if (snapshots[0]!.submittedTriangleInstances !== snapshots[1]!.submittedTriangleInstances ||
          JSON.stringify(snapshots[0]!.visibleInstancesByLevel) !== JSON.stringify(snapshots[1]!.visibleInstancesByLevel)) throw new Error('Indirect diagnostics disagree');
      if (images.some(data => data.length !== canvas.width * canvas.height * 4 || !data.length)) throw new Error('Capture sizes differ');
      const compare = (left: Uint8ClampedArray, right: Uint8ClampedArray) => {
        let maxRgb = 0, changedPixels = 0, sum = 0;
        for (let i = 0; i < left.length; i += 4) {
          let changed = false;
          for (let c = 0; c < 3; c++) {
            const delta = Math.abs(left[i + c]! - right[i + c]!);
            maxRgb = Math.max(maxRgb, delta); sum += delta; if (delta > 2) changed = true;
          }
          if (changed) changedPixels++;
        }
        return { maxRgb, changedPixels, meanRgb: sum / (left.length / 4 * 3) };
      };
      const panelPixels=(data:Uint8ClampedArray,cx:number,cy:number)=>{
        const bg=(canvas.width-1)*4;let count=0;
        for(let y=cy-6;y<cy+6;y++)for(let x=cx-6;x<cx+6;x++){
          const p=(y*canvas.width+x)*4;
          if([0,1,2].some(c=>Math.abs(data[p+c]!-data[bg+c]!)>3))count++;
        }return count;
      };
      const panels=sourceShadows.map(data=>({
        front:panelPixels(data,167,73),back:panelPixels(data,206,73),
        mirroredBack:panelPixels(data,167,183),singleBack:panelPixels(data,206,183),
      }));
      if(panels.some(p=>p.front<4||p.back<4||p.mirroredBack<4||p.singleBack!==0))
        throw new Error('Mixed sidedness panel ROI: '+JSON.stringify(panels));
      const parity = compare(images[1]!, images[3]!);
      if (parity.changedPixels) throw new Error('Legacy/compact LOD shadow RGB mismatch: ' + JSON.stringify(parity));
      const regionForeground = (data: Uint8ClampedArray, from: number, to: number) => {
        const background = (canvas.width - 1) * 4;
        let count = 0;
        for (let y = Math.floor(canvas.height * 0.46); y < Math.floor(canvas.height * 0.54); y++)
          for (let x = Math.floor(canvas.width * from); x < Math.floor(canvas.width * to); x++) {
            const at = (y * canvas.width + x) * 4;
            if ([0,1,2].some(c => Math.abs(data[at+c]! - data[background+c]!) > 2)) count++;
          }
        return count;
      };
      const regions = images.map(data => ({ near: regionForeground(data, 0.23, 0.26), mirroredFar: regionForeground(data, 0.56, 0.67) }));
      if (regions.some(region => region.near < 4 || region.mirroredFar < 4)) throw new Error('Missing receiver/mirrored foreground: ' + JSON.stringify(regions));
      const shadowPixels = [0, 2].map(index => {
        let count = 0;
        for (let y = Math.floor(canvas.height * 0.46); y < Math.floor(canvas.height * 0.54); y++)
          for (let x = Math.floor(canvas.width * 0.23); x < Math.floor(canvas.width * 0.26); x++) {
            const at = (y * canvas.width + x) * 4;
            if ([0,1,2].some(c => images[index]![at+c]! - images[index+1]![at+c]! > 3)) count++;
          }
        return count;
      });
      const roiDifference = (brighter: Uint8ClampedArray, darker: Uint8ClampedArray) => {
        let count = 0, maximum = 0;
        for (let y = Math.floor(canvas.height * 0.46); y < Math.floor(canvas.height * 0.54); y++)
          for (let x = Math.floor(canvas.width * 0.23); x < Math.floor(canvas.width * 0.26); x++) {
            const at = (y * canvas.width + x) * 4;
            const delta = Math.max(...[0, 1, 2].map(c => brighter[at+c]! - darker[at+c]!));
            maximum = Math.max(maximum, delta); if (delta > 3) count++;
          }
        return { count, maximum };
      };
      // The caster projects at x >= 69px; this receiver control is well left of its shadow footprint.
      const outsideControls=[0,1].map(i=>{
        let foreground=0,changed=0;const source=sourceShadows[i]!,control=noCasterShadows[i]!,bg=(canvas.width-1)*4;
        for(let y=Math.floor(canvas.height*.46);y<Math.floor(canvas.height*.54);y++)
          for(let x=Math.floor(canvas.width*.12);x<Math.floor(canvas.width*.18);x++){
            const p=(y*canvas.width+x)*4;
            if([0,1,2].some(c=>Math.abs(source[p+c]!-source[bg+c]!)>3))foreground++;
            if([0,1,2].some(c=>Math.abs(source[p+c]!-control[p+c]!)>3))changed++;
          }
        return {foreground,changed};
      });
      if(outsideControls.some(v=>v.foreground<4||v.changed))throw new Error('Outside caster footprint changed: '+JSON.stringify(outsideControls));
      const shadowControls = [0, 1].map(i => ({
        casterShadow: roiDifference(noCasterShadows[i]!, sourceShadows[i]!),
        directContribution: roiDifference(images[i * 2]!, noDirect[i]!),
        sourceShadow: roiDifference(images[i * 2]!, sourceShadows[i]!),
        combinedShadow: roiDifference(images[i * 2]!, images[i * 2 + 1]!),
      }));
      if (shadowControls.some(control => control.casterShadow.count < 4 || control.directContribution.count < 4 || control.sourceShadow.count < 4 || control.combinedShadow.count < 4))
        throw new Error('Exposed receiver ROI lacks directional contribution or shadow: ' + JSON.stringify(shadowControls));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = 'Standalone UV1 shadow then combined and back: legacy/compact actual indirect counts and RGB match; exposed receiver darkens.\\n' +
        JSON.stringify({ snapshots, regions, shadowPixels, shadowControls, parity, controlSummaries, directVsLegacy: compare(images[0]!, images[1]!),
          directVsCompact: compare(images[2]!, images[3]!),
          capture: 'browser canvas PNG after queue completion; not direct GPU texture readback' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) +
        (errors.length ? '\nGPU diagnostics: ' + errors.join(' | ') : '');
    } finally {
      for (const renderer of renderers) retirements.push(() => renderer.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => {
        for (const renderer of renderers) renderer.device.destroy();
      });
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => {
        message += '\nLate cleanup completed; devices released.'; publish(); button.disabled = false;
      }, error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
