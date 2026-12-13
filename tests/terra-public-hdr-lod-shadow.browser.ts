import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { hdrLodShadowFixture } from './terra-public-hdr-lod-shadow-fixture.ts';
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
    const deadline = performance.now() + 120_000;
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
      const lodFrame={viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0] as const,
        timestampSeconds:0,verticalFovRadians:1,nearPlane:near,pixelTolerance:2000};
      const light={direction:[.7,0,1] as const,radiance:[1,1,1] as const};
      const zeroLight={direction:light.direction,radiance:[0,0,0] as const};
      const sh=new Float32Array(27);sh[0]=sh[1]=sh[2]=2*Math.sqrt(Math.PI)*.4;
      const srgb=(v:number)=>v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055;
      const expected=[1,2,4].map(v=>Math.round(255*srgb(v/(1+v))));
      const reports: unknown[]=[];
      const parityImages=new Map<string,Uint8ClampedArray[]>();
      for(const hdr of [false,true])for(const compact of [false,true]) {
        const opening=createTerraStaticGlbRenderer(canvas,{gpuLod:true,...(compact?{gpuLodCompaction:true as const}:{}),
          directLighting:'bounded',directionalShadow:{mapSize:512},textureTransform:'pbr-uv0',
          ...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
        let renderer:TerraStaticGlbRenderer;
        try{renderer=await wait(()=>opening,'renderer setup');}
        catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
        void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
        const renderLod = async (combined:boolean, useLight:typeof light|typeof zeroLight, previousSceneGeneration = -1) => {
          const prior=renderer.gpuLodDiagnostics;
          let sample:typeof renderer.gpuLodDiagnostics=null;
          for(let i=1;i<=120&&!sample;i++) {
            const result=combined?await wait(()=>renderer.renderWithGpuLodAndDirectionalShadow({...lodFrame,timestampSeconds:i/60},useLight),'combined'):
              await wait(()=>renderer.renderWithGpuLod({...lodFrame,timestampSeconds:i/60}),'LOD');
            if(result.mode!==(combined?'gpu-indirect-shadow':'gpu-indirect')||(compact?result.compacted!==true:result.compacted!==undefined)||
              (combined && (!('shadowCasterGeometry' in result)||result.shadowCasterGeometry!=='source')))
              throw new Error('unexpected LOD path: '+JSON.stringify(result));
            await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'LOD fence');
            await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'readback delivery');
            const candidate=renderer.gpuLodDiagnostics;
            if(candidate?.state==='available' && typeof candidate.frameId==='number' && (prior?.state==='available'
              ? typeof prior.frameId==='number' && candidate.sceneGeneration===prior.sceneGeneration && candidate.frameId>prior.frameId
              : candidate.sceneGeneration>previousSceneGeneration)) sample=candidate;
          }
          if(!sample||sample.state!=='available'||sample.visibleInstanceCount!==4||!sample.visibleInstancesByLevel?.[0]||
            !sample.visibleInstancesByLevel.slice(1).some(v=>v>0)||!sample.submittedTriangleInstances)
            throw new Error('missing source/reduced indirect readback: '+JSON.stringify(sample));
          return {sample,image:await wait(capture,'LOD capture')};
        };
        await wait(()=>renderer.setScene(hdrLodShadowFixture({numeric:true,back:false})),'numeric scene');
        const numericLod=await renderLod(false,zeroLight), numericCombined=await renderLod(true,zeroLight);
        const at=(Math.floor(canvas.height*.5)*canvas.width+Math.floor(canvas.width*.255))*4;
        const pixel=(image:Uint8ClampedArray)=>Array.from(image.slice(at,at+3));
        const numeric=[pixel(numericLod.image),pixel(numericCombined.image)];
        const oracle=hdr?expected:[255,255,255];
        if(numeric.some(channels=>channels.some((v,i)=>Math.abs(v-oracle[i]!)>3)))
          throw new Error('HDR/SDR numeric mismatch: '+JSON.stringify({hdr,compact,numeric,oracle}));
        await wait(()=>renderer.setDiffuseEnvironmentSH(sh),'diffuse environment');
        const shadowImages:Uint8ClampedArray[]=[];const shadowSamples=[];
        let previousGeneration=numericCombined.sample.sceneGeneration;
        for(const back of [false,true]) {
          await wait(()=>renderer.setScene(hdrLodShadowFixture({numeric:false,back})),'shadow control scene');
          if(renderer.gpuLodDiagnostics!==null)throw new Error('scene replacement retained old LOD sample');
          const out=await renderLod(true,light,previousGeneration);shadowImages.push(out.image);shadowSamples.push(out.sample);
          previousGeneration=out.sample.sceneGeneration;
        }
        if(shadowSamples[0]!.submittedTriangleInstances!==shadowSamples[1]!.submittedTriangleInstances||
           JSON.stringify(shadowSamples[0]!.visibleInstancesByLevel)!==JSON.stringify(shadowSamples[1]!.visibleInstancesByLevel))
          throw new Error('caster control changed indirect counts');
        let changed=0,outside=0;
        for(let y=Math.floor(canvas.height*.46);y<Math.floor(canvas.height*.54);y++)for(let x=0;x<canvas.width;x++) {
          const i=(y*canvas.width+x)*4;
          const delta=Math.max(...[0,1,2].map(c=>shadowImages[1]![i+c]!-shadowImages[0]![i+c]!));
          if(x>=canvas.width*.23&&x<canvas.width*.28&&delta>2)changed++;
          if(x>=canvas.width*.72&&x<canvas.width*.80&&Math.abs(delta)>2)outside++;
        }
        if(changed<4||outside>4)throw new Error('caster shadow/outside control failed: '+JSON.stringify({hdr,compact,changed,outside}));
        parityImages.set(String(hdr)+':'+String(compact),shadowImages);
        const sourceOnly=buildTerraStaticRendererEmissiveFixture({emissiveFactor:[.25,.5,1],strength:4,required:true,baseColor:[0,0,0,1]});
        await wait(()=>renderer.setScene(sourceOnly),'source-only scene');
        const sourceView=new Float32Array(identity);sourceView[14]=-3;
        const fallback=await wait(()=>renderer.renderWithGpuLodAndDirectionalShadow({...lodFrame,viewFromWorld:sourceView},zeroLight),'source shadow fallback');
        if(fallback.mode!=='shadow-fallback'||fallback.shadowCasterGeometry!=='source')throw new Error('expected source-shadow fallback: '+JSON.stringify(fallback));
        await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'fallback fence');
        const fallbackImage=await wait(capture,'fallback capture'), center=(Math.floor(canvas.height*.5)*canvas.width+Math.floor(canvas.width*.5))*4;
        const fallbackPixel=Array.from(fallbackImage.slice(center,center+3));
        if(fallbackPixel.some((v,i)=>Math.abs(v-oracle[i]!)>3))throw new Error('fallback numeric mismatch: '+JSON.stringify({fallbackPixel,oracle,fallback}));
        reports.push({hdr,compact,numeric,oracle,numericLod:numericLod.sample,numericCombined:numericCombined.sample,shadowSamples,changed,outside,fallback,fallbackPixel});
        await wait(() => renderer.dispose(), 'release canvas for next mode');
      }
      for(const hdr of [false,true])for(let variant=0;variant<2;variant++) {
        const legacy=parityImages.get(String(hdr)+':false')![variant]!,compact=parityImages.get(String(hdr)+':true')![variant]!;
        let changedPixels=0;
        for(let i=0;i<legacy.length;i+=4)if([0,1,2].some(c=>Math.abs(legacy[i+c]!-compact[i+c]!)>2))changedPixels++;
        if(changedPixels)throw new Error('legacy/compact pixel parity failed: '+JSON.stringify({hdr,variant,changedPixels}));
      }
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'diagnostic delivery');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message='HDR/SDR public LOD + source-shadow numeric and pixel controls.\\n'+
        JSON.stringify({reports,scope:'One synthetic OPAQUE scene and SDR canvas; no general quality, GI or HDR display claim'},null,2);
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
