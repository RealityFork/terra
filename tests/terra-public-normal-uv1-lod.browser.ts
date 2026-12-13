import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { normalUv1LodFixture } from './terra-public-normal-uv1-lod-fixture.ts';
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
      const f=1/Math.tan(.5),near=.1,far=1000;
      const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
      const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
      const frame={viewProjectionMatrix:projection,cameraPosition:[0,0,0] as const};
      // The distant default point light may be too weak for an 8-bit normal-map control.
      // Use this same bounded light for both normal-control captures; LOD parity below uses the default light on both paths.
      const controlLights=[{kind:'directional' as const,light:{directionToLight:[.4,.3,1] as const,irradiance:[4,4,4] as const}}];
      const frames:Uint8ClampedArray[]=[],reducedFrames:Uint8ClampedArray[]=[],snapshots=[];
      let normalControl:Uint8ClampedArray|undefined;
      const compare=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{
        let max=0,changed=0;
        for(let i=0;i<a.length;i+=4){let diff=false;for(let c=0;c<3;c++){const d=Math.abs(a[i+c]!-b[i+c]!);max=Math.max(max,d);if(d>2)diff=true;}if(diff)changed++;}
        return {max,changed};
      };
      const region=(image:Uint8ClampedArray,left:number,top:number)=>{
        const background=(canvas.width-1)*4;let count=0;
        for(let y=top-14;y<top+14;y++)for(let x=left-14;x<left+14;x++){
          const p=(y*canvas.width+x)*4;
          if([0,1,2].some(c=>Math.abs(image[p+c]!-image[background+c]!)>3))count++;
        }return count;
      };
      for(const compact of [false,true]){
        const opening=createTerraStaticGlbRenderer(canvas,{textureTransform:'pbr-uv1',directLighting:'bounded',gltfPunctualLights:true,gpuLod:true,
          directionalShadow:{mapSize:64},...(compact?{gpuLodCompaction:true as const}:{})});
        let renderer:TerraStaticGlbRenderer;
        try{renderer=await wait(()=>opening,'renderer setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        renderers.push(renderer);renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
        if(!compact){await wait(()=>renderer.setScene(normalUv1LodFixture({disableNormal:true})),'normal control');
          renderer.render(frame,{directLights:controlLights});await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'normal fence');normalControl=await wait(capture,'normal capture');}
        await wait(()=>renderer.setScene(normalUv1LodFixture()),'scene setup');
        if(renderer.activeDrawCount!==4)throw new Error('Expected four separated draws');
        let normalEffect:{max:number;changed:number;backChanged:number}|undefined;
        if(!compact){
          renderer.render(frame,{directLights:controlLights});await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'lit normal fence');
          const lit=await wait(capture,'lit normal capture');
          if(!normalControl)throw new Error('Missing normal negative control');
          const effect=compare(lit,normalControl);let backChanged=0;
          for(let y=75;y<103;y++)for(let x=153;x<181;x++){const p=(y*canvas.width+x)*4;if([0,1,2].some(c=>Math.abs(lit[p+c]!-normalControl![p+c]!)>2))backChanged++;}
          normalEffect={...effect,backChanged};
          if(effect.changed<20||backChanged<4)throw new Error('Normal-map negative control failed: '+JSON.stringify(normalEffect));
        }
        renderer.render(frame);await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'direct fence');const direct=await wait(capture,'direct capture');
        const regions={front:region(direct,89,89),back:region(direct,167,89),mirroredBack:region(direct,89,167),singleBack:region(direct,167,167)};
        if(regions.front<20||regions.back<20||regions.mirroredBack<20||regions.singleBack!==0)throw new Error('Sidedness ROI failed: '+JSON.stringify(regions));
        const renderLod=async(tolerance:number,previous:number|undefined)=>{
          let sample:typeof renderer.gpuLodDiagnostics=null;
          for(let i=0;i<120&&!sample;i++){
            const result=await wait(()=>renderer.renderWithGpuLod({viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],
              timestampSeconds:i/60,verticalFovRadians:1,nearPlane:near,pixelTolerance:tolerance}),'LOD frame');
            if(result.mode!=='gpu-indirect'||result.occluderDepthMode!=='disabled'||(compact?result.compacted!==true:result.compacted!==undefined))
              throw new Error('Unexpected LOD mode: '+JSON.stringify(result));
            await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'LOD fence');
            await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'sample delivery');
            const candidate=renderer.gpuLodDiagnostics;
            if(candidate?.state==='available'&&candidate.frameId!==undefined&&(previous===undefined||candidate.frameId>previous))sample=candidate;
          }
          if(!sample||sample.state!=='available'||sample.visibleInstanceCount!==4||!sample.submittedTriangleInstances)
            throw new Error('Missing actual indirect draws: '+JSON.stringify(sample));
          return sample;
        };
        const source=await renderLod(.00001,undefined);
        if(source.visibleInstancesByLevel?.[0]!==4||source.visibleInstancesByLevel.slice(1).some(v=>v!==0))throw new Error('Source-level required: '+JSON.stringify(source));
        const sourceImage=await wait(capture,'source LOD capture'),sourceParity=compare(direct,sourceImage);
        if(sourceParity.changed)throw new Error('Direct/source LOD differ: '+JSON.stringify(sourceParity));
        const reduced=await renderLod(2000,source.frameId);
        if(!reduced.visibleInstancesByLevel?.slice(1).some(v=>v>0)||(reduced.submittedTriangleInstances??Infinity)>=(source.submittedTriangleInstances??0))
          throw new Error('Reduced indirect levels not observed: '+JSON.stringify({source,reduced}));
        const reducedImage=await wait(capture,'reduced capture');
        renderer.render(frame,{directLights:controlLights});
        await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'normal baseline fence');
        const normalBaseline=await wait(capture,'normal baseline capture');
        const uvControls=[];
        for(const [name,options] of [
          ['wrong-uv',{wrongUv:true}],['flat',{disableNormal:true}],['no-transform',{noTransform:true}],
        ] as const){
          await wait(()=>renderer.setScene(normalUv1LodFixture(options)),name+' scene');
          renderer.render(frame,{directLights:controlLights});
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),name+' directional fence');
          const sensitivity=compare(normalBaseline,await wait(capture,name+' directional capture'));
          if(sensitivity.changed<20)throw new Error(name+' normal map control has no signal: '+JSON.stringify(sensitivity));
          renderer.render(frame);await wait(()=>renderer.device.queue.onSubmittedWorkDone(),name+' direct fence');
          const directControl=await wait(capture,name+' direct capture');
          const controlResult=await wait(()=>renderer.renderWithGpuLod({viewFromWorld:identity,projectionFromView:projection,
            cameraPosition:[0,0,0],timestampSeconds:4,verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001}),name+' source LOD');
          if(controlResult.mode!=='gpu-indirect'||(compact?controlResult.compacted!==true:controlResult.compacted!==undefined))
            throw new Error(name+' not indirect: '+JSON.stringify(controlResult));
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),name+' LOD fence');
          const controlLod=await wait(capture,name+' LOD capture');
          const parity=compare(directControl,controlLod);
          if(parity.changed)throw new Error(name+' direct/source LOD mismatch: '+JSON.stringify(parity));
          const lodSensitivity=compare(sourceImage,controlLod);
          if(lodSensitivity.changed<20)throw new Error(name+' source LOD normal control has no signal: '+JSON.stringify(lodSensitivity));
          uvControls.push({name,sensitivity,parity,lodSensitivity});
        }
        await wait(()=>renderer.setScene(normalUv1LodFixture()),'restore scene');
        const result=await wait(()=>renderer.renderWithGpuLodAndDirectionalShadow({viewFromWorld:identity,projectionFromView:projection,
          cameraPosition:[0,0,0],timestampSeconds:3,verticalFovRadians:1,nearPlane:near,pixelTolerance:2000},
          {direction:[0,0,1],radiance:[1,1,1]}),'combined shadow');
        if (result.mode !== 'shadow-fallback' || result.shadowCasterGeometry !== 'source' ||
            !/imported glTF lights/.test(result.reason ?? '')) {
          throw new Error('Expected source shadow fallback for imported lights: ' + JSON.stringify(result));
        }
        frames.push(sourceImage);reducedFrames.push(reducedImage);snapshots.push({compact,regions,normalEffect,source,reduced,sourceParity,uvControls,shadow:result});
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      const sourceParity=compare(frames[0]!,frames[1]!),reducedParity=compare(reducedFrames[0]!,reducedFrames[1]!);
      if(sourceParity.changed||reducedParity.changed)throw new Error('Legacy/compact mismatch: '+JSON.stringify({sourceParity,reducedParity}));
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({snapshots,sourceParity,reducedParity,scope:'one synthetic OPAQUE normal UV1 scene and camera, source parity and separate reduced indirect; not general LOD quality'},null,2);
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
