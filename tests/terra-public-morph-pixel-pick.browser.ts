import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { morphPixelPickFixture } from './terra-public-morph-pixel-pick-fixture.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const frame = { viewProjectionMatrix: new Float32Array([.9,0,0,0,0,.9,0,0,0,0,.5,0,0,0,.5,1]), cameraPosition: [0,0,5] as const };

async function pixels():Promise<Uint8ClampedArray>{
 const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(value=>value?.size?resolve(value):reject(Error('PNG unavailable')),'image/png'));
 const bitmap=await createImageBitmap(blob);try{
  if(bitmap.width!==256||bitmap.height!==256)throw Error('Canvas dimensions');
  const temp=document.createElement('canvas');temp.width=temp.height=256;const ctx=temp.getContext('2d',{willReadFrequently:true});if(!ctx)throw Error('2D unavailable');
  ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,256,256).data;
 }finally{bitmap.close();}
}
function movedPixel(before:Uint8ClampedArray,after:Uint8ClampedArray):{x:number;y:number}{
 const bg=[before[0]!,before[1]!,before[2]!];
 const different=(data:Uint8ClampedArray,x:number,y:number)=>{const i=(y*256+x)*4;return Math.max(...bg.map((v,c)=>Math.abs(v-data[i+c]!)))>12;};
 for(let y=4;y<252;y++)for(let x=4;x<252;x++){
  let stable=true;for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++)if(different(before,x+dx,y+dy)||!different(after,x+dx,y+dy))stable=false;
  if(stable)return {x,y};
 }
 throw Error('No interior pixel revealed by pose change');
}
button.addEventListener('click', () => {
  button.disabled = true; output.dataset.state = 'running'; output.textContent = 'RUNNING';
  void (async () => {
    let renderer: TerraStaticGlbRenderer | undefined, status = 'fail', message = '', pending = false;
    const errors: string[] = [], operations = new Set<Promise<unknown>>(), retirements: Array<() => Promise<unknown>> = [];
    const deadline = performance.now() + 90_000;
    const wait = async <T>(start: () => Promise<T>, label: string, ms = deadline - performance.now()): Promise<T> => {
      if (ms <= 0) throw new Error(label + ' deadline expired');
      const operation = start(); operations.add(operation);
      void operation.then(() => operations.delete(operation), () => operations.delete(operation));
      let timer = 0;
      try { return await Promise.race([operation, new Promise<never>((_, reject) => { timer = window.setTimeout(() => reject(new Error(label + ' timed out')), ms); })]); }
      finally { clearTimeout(timer); }
    };
    try {
      if (!navigator.gpu) { status = 'skip'; message = 'WebGPU unavailable'; return; }
      if (!await wait(() => navigator.gpu.requestAdapter(), 'adapter')) { status = 'skip'; message = 'No WebGPU adapter'; return; }
      const opening = createTerraStaticGlbRenderer(canvas, { morphSkinPnt: 'bounded-draws', directLighting: 'bounded' });
      try { renderer = await wait(() => opening, 'renderer setup'); }
      catch (error) { retirements.push(() => opening.then(async late => { await late.dispose(); late.device.destroy(); }, () => undefined)); throw error; }
      const target = renderer;
      target.device.addEventListener('uncapturederror', event => errors.push(event.error.message));
      void target.device.lost.then(info => { if (info.reason !== 'destroyed') errors.push('device lost: ' + info.message); });
      const pick=target.pickMorphSkinPixel.bind(target);
      const query=(x:number,y:number,label:string)=>wait(()=>pick({x,y}),label);
      const light=[{kind:'directional' as const,light:{directionToLight:[0,0,1] as const,irradiance:[4,4,4] as const}}];
      const render=async()=>{target.render(frame,{directLights:light});await wait(()=>target.device.queue.onSubmittedWorkDone(),'frame fence');return wait(pixels,'PNG capture');};
      await wait(()=>target.setScene(morphPixelPickFixture()),'overlap scene');
      if(target.activeDrawCount!==2)throw Error('Expected two overlapping draws: '+target.activeDrawCount);
      const pre=await query(128,128,'before render');if(pre.state!=='unavailable')throw Error('Unrendered pick must be unavailable '+JSON.stringify(pre));
      await wait(()=>target.setMorphSkinTime(0,{loop:false}),'pose zero');const image0=await render();
      const overlap=await query(128,128,'front overlap');if(overlap.state!=='hit'||overlap.instanceIndex!==0||overlap.nodeIndex!==0||overlap.meshIndex!==0||overlap.primitiveIndex!==0)
       throw Error('Front draw did not win depth '+JSON.stringify(overlap));
      const miss=await query(5,5,'background');if(miss.state!=='miss'||miss.frameId!==overlap.frameId)throw Error('Background must miss same frame '+JSON.stringify({overlap,miss}));
      const outside=await query(256,128,'outside viewport');if(outside.state!=='unavailable')throw Error('Out-of-viewport pixel accepted '+JSON.stringify(outside));
      await wait(()=>target.setMorphSkinTime(1,{loop:false}),'pose one');
      const dirty=await query(128,128,'unrendered pose');if(dirty.state!=='unavailable')throw Error('Unrendered pose accepted '+JSON.stringify(dirty));
      const image1=await render(),newPixel=movedPixel(image0,image1),moved=await query(newPixel.x,newPixel.y,'moved pose pixel');
      if(moved.state!=='hit'||moved.nodeIndex!==0||moved.poseRevision===overlap.poseRevision||moved.frameId===overlap.frameId)throw Error('Pose pick did not advance on animated draw '+JSON.stringify({overlap,moved,newPixel}));
      await wait(()=>target.setMorphSkinTime(0,{loop:false}),'restore pose zero');await render();
      const old=await query(newPixel.x,newPixel.y,'prior pose pixel');if(old.state!=='miss')throw Error('Moved pixel was already covered '+JSON.stringify({newPixel,old}));
      await wait(()=>target.setMorphSkinTime(1,{loop:false}),'restore pose one');await render();
      const restored=await query(newPixel.x,newPixel.y,'restored pose pixel');if(restored.state!=='hit'||restored.nodeIndex!==0)throw Error('Restored animated draw missing '+JSON.stringify(restored));
      const first=pick({x:newPixel.x,y:newPixel.y});operations.add(first);void first.then(()=>operations.delete(first),()=>operations.delete(first));
      const busy=await query(newPixel.x,newPixel.y,'parallel query');
      if(busy.state!=='unavailable'||!/pending|busy/i.test(busy.reason))throw Error('Expected single-flight unavailable '+JSON.stringify(busy));
      const firstResult=await wait(()=>first,'first query');if(firstResult.state!=='hit')throw Error('First query failed '+JSON.stringify(firstResult));
      let changedDone=false,captureBeforeChange=false;
      const oldPick=pick({x:newPixel.x,y:newPixel.y});operations.add(oldPick);
      void oldPick.then(()=>{captureBeforeChange=!changedDone;operations.delete(oldPick);},()=>operations.delete(oldPick));
      const change=target.setMorphSkinTime(.5,{loop:false});void change.then(()=>{changedDone=true;},()=>{});
      await wait(()=>change,'pose change during pick');const stale=await wait(()=>oldPick,'prior pick');
      if(stale.state!=='stale'&&!(captureBeforeChange&&stale.state==='hit'))
       throw Error('Pose change did not stale outstanding pick '+JSON.stringify({stale,captureBeforeChange}));
      await wait(()=>target.setScene(morphPixelPickFixture(true)),'reversed depth scene');
      const beforeSwapRender=await query(128,128,'new scene before render');if(beforeSwapRender.state!=='unavailable')throw Error('New scene returned old pick');
      await wait(()=>target.setMorphSkinTime(0,{loop:false}),'reverse pose zero');await render();
      const reverse=await query(128,128,'reverse depth');if(reverse.state!=='hit'||reverse.instanceIndex!==1||reverse.nodeIndex!==2||reverse.meshIndex!==0||reverse.primitiveIndex!==0)
       throw Error('Reversed depth did not choose other draw '+JSON.stringify(reverse));
      const results={pre,overlap,miss,outside,dirty,newPixel,moved,old,restored,busy,stale,captureBeforeChange,reverse};
      await wait(() => new Promise<void>(resolve => setTimeout(resolve, 0)), 'GPU diagnostics');
      if (errors.length) throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({results,scope:'one synthetic two-draw morph+skin scene, two poses and reversed depth; pixel/draw ID only, not triangle or world-position picking'},null,2);
    } catch (error) {
      status = 'fail'; message = String(error instanceof Error ? error.stack ?? error.message : error) + (errors.length ? '\n' + errors.join(' | ') : '');
    } finally {
      if (renderer) retirements.push(() => renderer!.dispose());
      const cleanup = settleLongBenchmarkCleanup([...operations], retirements, () => renderer?.device.destroy());
      let timedOut = false;
      try { await wait(() => cleanup, 'cleanup', 5000); }
      catch (error) { pending = true; timedOut = /timed out/.test(String(error)); status = 'fail'; message += '\nCleanup pending or failed: ' + String(error); }
      const publish = () => { output.dataset.state = status; output.textContent = status.toUpperCase() + ': ' + message; };
      publish(); button.disabled = pending;
      if (timedOut) void cleanup.then(() => { message += '\nLate cleanup completed.'; publish(); button.disabled = false; },
        error => { message += '\nLate cleanup failed: ' + String(error); publish(); });
    }
  })();
});
