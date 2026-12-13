import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { shadowSidednessFixture, type ShadowSidednessVariant } from './terra-public-shadow-sidedness-fixture.ts';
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
    return context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  } finally { bitmap.close(); }
}
function linear(value: number): number {
  const c = value / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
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
      const opening = createTerraStaticGlbRenderer(canvas, { directLighting: 'bounded', directionalShadow: { mapSize: 512 } });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
      const owned = renderer;
      owned.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void owned.device.lost.then(info => errors.push('device lost: ' + info.reason + ' ' + info.message));
      const frame = { viewProjectionMatrix: new Float32Array([2/3,0,0,0, 0,2/3,0,0, 0,0,-0.5,0, 0,0,0.7,1]), cameraPosition: [0,0,5] as const };
      const light = { direction: [1.6,0,1] as const, radiance: [1,1,1] as const };
      const directLights = [{ kind:'directional' as const, light: { directionToLight: light.direction, irradiance: light.radiance } }];
      const cases: Array<{name:string; variant:ShadowSidednessVariant; left:boolean; right:boolean}> = [];
      for (const mask of [false,true]) for (const mirrored of [false,true]) for (const back of [false,true]) for (const doubleSided of [false,true]) {
        const casts = !back || doubleSided;
        const left = casts && (!mask || mirrored);
        const right = casts && (!mask || !mirrored);
        cases.push({ name: [mask?'MASK':'OPAQUE',mirrored?'mirrored':'normal',back?'back':'front',doubleSided?'double':'single'].join('/'),
          variant:{mask,mirrored,back,doubleSided},left,right });
      }
      const results = [];
      for (const item of cases) {
        await wait(() => owned.setScene(shadowSidednessFixture(item.variant)), item.name + ' scene');
        if (owned.activeDrawCount !== 3) throw new Error(item.name + ' missing draws');
        owned.render(frame, { directLights });
        await wait(() => owned.device.queue.onSubmittedWorkDone(), item.name + ' direct fence');
        const direct = await wait(capture, item.name + ' direct capture');
        const outcome = await wait(() => owned.renderWithDirectionalShadow(frame,light), item.name + ' shadow');
        if (outcome.mode !== 'shadow') throw new Error(item.name + ' fallback: ' + JSON.stringify(outcome));
        await wait(() => owned.device.queue.onSubmittedWorkDone(), item.name + ' shadow fence');
        const shadow = await wait(capture, item.name + ' shadow capture');
        // Preserve the exact caster geometry and fit bounds but discard every caster fragment.
        await wait(() => owned.setScene(shadowSidednessFixture({ ...item.variant, noCaster: true })), item.name + ' no-caster scene');
        const noCasterOutcome = await wait(() => owned.renderWithDirectionalShadow(frame, light), item.name + ' no-caster shadow');
        if (noCasterOutcome.mode !== 'shadow') throw new Error(item.name + ' no-caster fallback: ' + JSON.stringify(noCasterOutcome));
        await wait(() => owned.device.queue.onSubmittedWorkDone(), item.name + ' no-caster fence');
        const noCaster = await wait(capture, item.name + ' no-caster capture');
        const measure = (from:number,to:number) => {
          let dark=0, bright=0, max=0, selfMax=0, count=0;
          for(let y=Math.floor(canvas.height*.40); y<Math.floor(canvas.height*.60);y++)
            for(let x=Math.floor(canvas.width*from);x<Math.floor(canvas.width*to);x++) {
              const i=(y*canvas.width+x)*4, delta=linear(noCaster[i]!)-linear(shadow[i]!);
              if (linear(noCaster[i]!) > 0.03) bright++;
              if(delta>0.01) dark++; max=Math.max(max,delta);
              selfMax=Math.max(selfMax,linear(direct[i]!)-linear(noCaster[i]!)); count++;
            }
          return {dark,bright,max,selfMax,count};
        };
        const left=measure(.13,.21), right=measure(.255,.34), outside=measure(.72,.80);
        results.push({name:item.name,left,right,outside,expected:[item.left,item.right]});
        if (outside.bright < outside.count*.9 || outside.dark > outside.count*.02)
          throw new Error('Shadow control differs outside caster projection: '+JSON.stringify(results));
        for (const [region,expected] of [[left,item.left],[right,item.right]] as const) {
          if (region.bright < region.count*.9) throw new Error('Receiver not lit: '+JSON.stringify(results));
          if (expected ? region.dark < region.count*.35 : region.dark > region.count*.02)
            throw new Error('Unexpected shadow sidedness/cutout: '+JSON.stringify(results));
        }
      }
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status='pass';message='Directional source-shadow sidedness and MASK cutout controls passed.\\n'+
        JSON.stringify({results,capture:'browser canvas PNG after queue completion'},null,2);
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
