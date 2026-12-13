import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { quantizedTangentGpuFixture } from './terra-public-quantized-tangent-fixture.ts';

const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
const output = document.querySelector<HTMLPreElement>('#result')!;
const button = document.querySelector<HTMLButtonElement>('#run')!;

async function capture(): Promise<Uint8ClampedArray> {
  const blob = await new Promise<Blob>((resolve,reject)=>canvas.toBlob(value=>value?.size?resolve(value):reject(new Error('Capture unavailable')),'image/png'));
  const bitmap=await createImageBitmap(blob);
  try {
    if(bitmap.width!==canvas.width||bitmap.height!==canvas.height||!bitmap.width||!bitmap.height) throw new Error('Capture dimensions');
    const scratch=document.createElement('canvas');scratch.width=bitmap.width;scratch.height=bitmap.height;
    const ctx=scratch.getContext('2d',{willReadFrequently:true});if(!ctx)throw new Error('Readback unavailable');
    ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,bitmap.width,bitmap.height).data;
  } finally {bitmap.close();}
}
button.addEventListener('click',()=>{
  button.disabled=true; output.dataset.state='running'; output.textContent='RUNNING';
  void (async()=>{
    const operations=new Set<Promise<unknown>>(), retirements:Array<()=>Promise<unknown>>=[], errors:string[]=[];
    const deadline=performance.now()+60000;let renderer:TerraStaticGlbRenderer|undefined, status='fail',message='';
    const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
      if(ms<=0)throw new Error(label+' deadline expired');
      const op=start();operations.add(op);void op.then(()=>operations.delete(op),()=>operations.delete(op));
      let timer=0;try{return await Promise.race([op,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(new Error(label+' timed out')),ms);})]);}
      finally{clearTimeout(timer);}
    };
    try {
      if(!navigator.gpu){status='skip';message='WebGPU unavailable';return;}
      if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='No adapter';return;}
      const opening=createTerraStaticGlbRenderer(canvas,{meshQuantization:'position-normal',textureTransform:'pbr-uv0',directLighting:'bounded'});
      try{renderer=await wait(()=>opening,'renderer');}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
      const current=renderer;
      current.device.addEventListener('uncapturederror',event=>errors.push(event.error.message));
      void current.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost '+info.reason+' '+info.message);});
      const f=1/Math.tan(.5),near=.1,far=1000;
      const frame={viewProjectionMatrix:new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]),cameraPosition:[0,0,0] as const};
      const lights=[{kind:'directional' as const,light:{directionToLight:[.4,.3,1] as const,irradiance:[4,4,4] as const}}];
      const draw=async(kind:'byte'|'short'|'float',flat=false)=>{
        await wait(()=>current.setScene(quantizedTangentGpuFixture(kind,flat)),kind+' scene');
        current.render(frame,{directLights:lights});
        await wait(()=>current.device.queue.onSubmittedWorkDone(),kind+' fence');
        return wait(capture,kind+' capture');
      };
      const reference=await draw('float'), byte=await draw('byte'), short=await draw('short'), flat=await draw('byte',true);
      if(!reference.length||[byte,short,flat].some(p=>p.length!==reference.length))throw new Error('Capture sizes');
      let foreground=0,byteMax=0,shortMax=0,changed=0,mirroredChanged=0;
      for(let p=0;p<reference.length;p+=4){
        if([0,1,2].some(c=>Math.abs(reference[p+c]!-reference[c]!)>3))foreground++;
        let delta=0;
        for(let c=0;c<3;c++){
          byteMax=Math.max(byteMax,Math.abs(byte[p+c]!-reference[p+c]!));
          shortMax=Math.max(shortMax,Math.abs(short[p+c]!-reference[p+c]!));
          delta=Math.max(delta,Math.abs(byte[p+c]!-flat[p+c]!));
        }
        if(delta>3){changed++;if((p/4)%canvas.width>=canvas.width/2)mirroredChanged++;}
      }
      if(foreground<100||byteMax>2||shortMax>2||changed<20||mirroredChanged<4)
        throw new Error('Parity or normal-map control failed: '+JSON.stringify({foreground,byteMax,shortMax,changed,mirroredChanged}));
      await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'diagnostics');
      if(errors.length)throw new Error(errors.join(' | '));
      status='pass';message=JSON.stringify({foreground,byteMax,shortMax,changed,mirroredChanged,
        capture:'canvas PNG after queue fence; FLOAT reference and flat-normal control'});
    }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
    finally {
      if(renderer)retirements.push(()=>renderer!.dispose());
      const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>renderer?.device.destroy());
      let pending=false;
      try{await wait(()=>cleanup,'cleanup',5000);}catch(error){pending=true;status='fail';message+=' Cleanup: '+String(error);}
      const publish=()=>{output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;};
      publish();button.disabled=pending;
      if(pending)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},()=>{});
    }
  })();
});
