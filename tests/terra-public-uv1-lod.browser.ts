import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { uv1LodFixture, type Uv1Control } from './terra-public-uv1-lod-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value =>
    value && value.size ? resolve(value) : reject(new Error('Canvas capture unavailable')), 'image/png'));
  const bitmap = await createImageBitmap(blob);
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width !== canvas.width || bitmap.height !== canvas.height) throw new Error('Invalid capture size');
    const scratch = document.createElement('canvas'); scratch.width = bitmap.width; scratch.height = bitmap.height;
    const context = scratch.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Readback context unavailable');
    context.drawImage(bitmap, 0, 0);
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}

button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    const renderers: TerraStaticGlbRenderer[] = [], operations = new Set<Promise<unknown>>();
    const retirements: Array<() => Promise<unknown>> = [], errors: string[] = [];
    const retirementPromises = new Map<TerraStaticGlbRenderer, Promise<void>>();
    const retire = (renderer: TerraStaticGlbRenderer): Promise<void> => {
      let promise = retirementPromises.get(renderer);
      if (!promise) {
        promise = renderer.dispose().then(() => { renderer.device.destroy(); });
        retirementPromises.set(renderer, promise);
      }
      return promise;
    };
    let status = 'fail', message = '', cleanupPending = false;
    const deadline = performance.now() + 120000;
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
      const f = 1 / Math.tan(.5), near = .1, far = 1000;
      const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
      const identity = new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
      const directFrame = { viewProjectionMatrix: projection, cameraPosition: [0,0,0] as const };
      const lodFrame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
        timestampSeconds: 1, verticalFovRadians: 1, nearPlane: near, pixelTolerance: .00001 };
      const compare = (a: Uint8ClampedArray, b: Uint8ClampedArray) => {
        if (!a.length || a.length !== b.length) throw new Error('Capture size mismatch');
        let changed = 0, max = 0;
        for (let p = 0; p < a.length; p += 4) {
          let different = false;
          for (let c = 0; c < 3; c++) { const d = Math.abs(a[p+c]! - b[p+c]!); max = Math.max(max, d); if (d > 2) different = true; }
          if (different) changed++;
        }
        return { changed, max };
      };
      const makeRenderer = async (uv1: boolean, compact: boolean, hdr: boolean) => {
        const opening = createTerraStaticGlbRenderer(canvas, { textureTransform: uv1 ? 'pbr-uv1' : 'pbr-uv0',
          directLighting: 'bounded', gltfPunctualLights: true, gpuLod: true, ...(compact ? { gpuLodCompaction: true as const } : {}),
          ...(hdr ? { outputColor: 'hdr-reinhard' as const } : {}) });
        let renderer: TerraStaticGlbRenderer;
        try { renderer = await wait(() => opening, 'renderer setup'); }
        catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
        renderers.push(renderer);
        renderer.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        void renderer.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
        const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2.1269;
        await wait(() => renderer.setDiffuseEnvironmentSH(sh), 'diffuse environment');
        return renderer;
      };
      const image = async (renderer: TerraStaticGlbRenderer) => {
        renderer.render(directFrame); await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'direct fence');
        return wait(capture, 'direct capture');
      };
      const baseline = uv1LodFixture();
      const outcomes = [], parities = [];
      for (const hdr of [false, true]) {
      const referenceRenderer = await makeRenderer(true, false, hdr);
      await wait(() => referenceRenderer.setScene(baseline), 'reference scene');
      const reference = await image(referenceRenderer);
      await wait(() => retire(referenceRenderer), 'reference retirement');
      const sourceImages: Uint8ClampedArray[] = [], reducedImages: Uint8ClampedArray[] = [];
      for (const compact of [false, true]) {
        const renderer = await makeRenderer(true, compact, hdr);
        await wait(() => renderer.setScene(baseline), 'UV0 scene under UV1 capability');
        if (renderer.activeDrawCount !== 4) throw new Error('Expected two primitives and two instances');
        const direct = await image(renderer), referenceParity = compare(reference, direct);
        if (referenceParity.changed) throw new Error('UV0/UV1-capable direct mismatch: ' + JSON.stringify(referenceParity));
        let sample: TerraStaticGlbRenderer['gpuLodDiagnostics'] = null;
        for (let i = 0; i < 120 && !sample; i++) {
          const result = await wait(() => renderer.renderWithGpuLod(lodFrame), 'LOD frame');
          if (result.mode !== 'gpu-indirect' || result.occluderDepthMode !== 'disabled' ||
              (compact ? result.compacted !== true : result.compacted !== undefined)) throw new Error('Unexpected LOD mode: ' + JSON.stringify(result));
          await wait(() => renderer.device.queue.onSubmittedWorkDone(), 'LOD fence');
          await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'diagnostic delivery');
          const candidate = renderer.gpuLodDiagnostics;
          if (candidate?.state === 'available') sample = candidate;
        }
        if (!sample || sample.state !== 'available' || sample.visibleInstanceCount !== 4 ||
            sample.visibleInstancesByLevel?.[0] !== 4 || sample.visibleInstancesByLevel.slice(1).some(n => n !== 0) ||
            !sample.submittedTriangleInstances) throw new Error('Source indirect diagnostics missing: ' + JSON.stringify(sample));
        const source = await wait(capture, 'source LOD capture'), lodParity = compare(direct, source);
        if (lodParity.changed) throw new Error('Direct/source LOD mismatch: ' + JSON.stringify(lodParity));
        sourceImages.push(source);
        const sourceId=sample.frameId, sourceTriangles=sample.submittedTriangleInstances;
        let reduced: typeof renderer.gpuLodDiagnostics = null;
        for(let i=0;i<120&&!reduced;i++){
          const result=await wait(()=>renderer.renderWithGpuLod({...lodFrame,pixelTolerance:2000,timestampSeconds:2+i/60}),'reduced frame');
          if(result.mode!=='gpu-indirect'||result.occluderDepthMode!=='disabled'||(compact?result.compacted!==true:result.compacted!==undefined))
            throw new Error('Unexpected reduced mode: '+JSON.stringify(result));
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'reduced fence');
          await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'reduced diagnostics');
          const next=renderer.gpuLodDiagnostics;
          if(next?.state==='available'&&next.frameId!==undefined&&sourceId!==undefined&&next.frameId>sourceId)reduced=next;
        }
        if(!reduced||reduced.state!=='available'||!reduced.visibleInstancesByLevel?.slice(1).some(v=>v>0)||
           (reduced.submittedTriangleInstances??Infinity)>=(sourceTriangles??0))
          throw new Error('Fresh reduced indirect missing: '+JSON.stringify({sample,reduced}));
        reducedImages.push(await wait(capture,'reduced capture'));
        const controls = [];
        for (const control of ['wrong-base','wrong-ao','no-transform','ao-off'] as Uv1Control[]) {
          await wait(() => renderer.setScene(uv1LodFixture(control)), control + ' scene');
          const controlImage = await image(renderer), effect = compare(direct, controlImage);
          if (effect.changed < 20) throw new Error(control + ' has no measurable effect: ' + JSON.stringify(effect));
          const result=await wait(()=>renderer.renderWithGpuLod(lodFrame),control+' source LOD');
          if(result.mode!=='gpu-indirect'||(compact?result.compacted!==true:result.compacted!==undefined))throw new Error(control+' did not use LOD: '+JSON.stringify(result));
          await wait(()=>renderer.device.queue.onSubmittedWorkDone(),control+' LOD fence');
          const controlLod=await wait(capture,control+' LOD capture');
          const controlParity=compare(controlImage,controlLod);
          if(controlParity.changed)throw new Error(control+' direct/source LOD mismatch: '+JSON.stringify(controlParity));
          const lodEffect=compare(source,controlLod);
          if(lodEffect.changed<20)throw new Error(control+' has no measurable effect in LOD: '+JSON.stringify(lodEffect));
          controls.push({control,effect,controlParity,lodEffect});
        }
        outcomes.push({hdr, compact, sample, reduced, referenceParity, lodParity, controls});
        await wait(() => retire(renderer), 'LOD renderer retirement');
      }
      const parity = compare(sourceImages[0]!, sourceImages[1]!);
      if (parity.changed) throw new Error('Legacy/compact source mismatch: ' + JSON.stringify({hdr, parity}));
      const reducedParity=compare(reducedImages[0]!,reducedImages[1]!);
      if(reducedParity.changed)throw new Error('Legacy/compact reduced mismatch: '+JSON.stringify(reducedParity));
      parities.push({hdr, parity, reducedParity});
      }
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status = 'pass'; message = JSON.stringify({ outcomes, parities, scope: 'one synthetic mixed UV0/UV1 OPAQUE glTF, source parity and separate reduced indirect; no general quality or performance claim' }, null, 2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) + (errors.length ? '\nGPU: ' + errors.join(' | ') : '');
    } finally {
      for (const renderer of renderers) retirements.push(() => retire(renderer));
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => {});
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { cleanupPending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = cleanupPending;
      if (timedOut) void cleanup.then(() => { message += '\nLate cleanup complete.'; publish(); button.disabled = false; },
        error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
