import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';
import { programmaticSpotFixture } from './terra-public-programmatic-spot-fixture.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,out=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
type Frame={viewFromWorld:Float32Array;projectionFromView:Float32Array;cameraPosition:readonly [number,number,number];timestampSeconds:number;verticalFovRadians:number;nearPlane:number;pixelTolerance:number};
type Point={kind:'point';light:{position:readonly [number,number,number];intensity:readonly [number,number,number]}};
type Combined=TerraStaticGlbRenderer;
async function capture(target:HTMLCanvasElement):Promise<Uint8ClampedArray>{
 const blob=await new Promise<Blob>((resolve,reject)=>target.toBlob(b=>b?.size?resolve(b):reject(new Error('PNG unavailable')),'image/png'));
 const bitmap=await createImageBitmap(blob);try{
  if(bitmap.width!==target.width||bitmap.height!==target.height)throw Error('capture dimensions');
  const c=document.createElement('canvas');c.width=bitmap.width;c.height=bitmap.height;
  const ctx=c.getContext('2d',{willReadFrequently:true});if(!ctx)throw Error('2D unavailable');
  ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,c.width,c.height).data;
 }finally{bitmap.close();}
}
const linear=(v:number)=>{const x=v/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
button.addEventListener('click',()=>{
 button.disabled=true;out.dataset.state='running';out.textContent='RUNNING';
 void(async()=>{
  const pending=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[],renderers:Combined[]=[],errors:string[]=[];
  const deadline=performance.now()+120000;let state='fail',message='',cleanupPending=false;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{
   if(ms<=0)throw Error(label+' deadline expired');const op=start();pending.add(op);void op.then(()=>pending.delete(op),()=>pending.delete(op));let timer=0;
   try{return await Promise.race([op,new Promise<never>((_,reject)=>timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms))]);}finally{clearTimeout(timer);}
  };
  const maxDiff=(a:Uint8ClampedArray,b:Uint8ClampedArray)=>{let max=0,changed=0;
   for(let i=0;i<a.length;i+=4){let d=0;for(let c=0;c<3;c++)d=Math.max(d,Math.abs(a[i+c]!-b[i+c]!));max=Math.max(max,d);if(d>2)changed++;}return {max,changed};};
  const region=(image:Uint8ClampedArray,x:number)=>{const sum=[0,0,0];let n=0;
   for(let y=124;y<132;y++)for(let xx=x-4;xx<x+4;xx++){const i=(y*256+xx)*4;for(let c=0;c<3;c++)sum[c]!+=linear(image[i+c]!);n++;}return sum.map(v=>v/n);};
  const subtract=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]!);
  try{
   if(!navigator.gpu){state='skip';message='WebGPU unavailable';return;}
   if(!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){state='skip';message='No adapter';return;}
   const f=1/Math.tan(.5),near=.1,far=1000;
   const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
   const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
   const basic={viewProjectionMatrix:projection,cameraPosition:[0,0,0] as const};
   const frame:Frame={viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],timestampSeconds:0,verticalFovRadians:1,nearPlane:near,pixelTolerance:.00001};
   const options={directLighting:'bounded' as const,gpuLod:true as const};
   const make=async(target:HTMLCanvasElement,extra:Record<string,unknown>={})=>{
    const opening=createTerraStaticGlbRenderer(target,{...options,...extra});let renderer:Combined;
    try{renderer=await wait(()=>opening,'renderer') as Combined;}catch(error){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw error;}
    renderers.push(renderer);renderer.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
    void renderer.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push(info.message);});return renderer;
   };
   const image=async(renderer:Combined,target:HTMLCanvasElement)=>{await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'frame fence');return wait(()=>capture(target),'PNG');};
   const reports:unknown[]=[],images:Uint8ClampedArray[]=[];
   for(const compact of [false,true]){
    const renderer=await make(canvas,compact?{gpuLodCompaction:true}:{});
    await wait(()=>renderer.setProgrammaticScene(programmaticSpotFixture()),'spot scene');
    const scene=renderer.getProgrammaticSceneState();if(!scene||scene.lights.length!==1||scene.lights[0]!.kind!=='spot')throw Error('Spot snapshot missing');
    const spot=scene.lights[0]!,spotNode=scene.nodes.find(n=>n.nodeIndex===spot.nodeIndex);if(!spotNode)throw Error('Spot node missing');
    const draw=async()=>{renderer.render(basic);return image(renderer,canvas);};
    const roi=(data:Uint8ClampedArray)=>({left:region(data,93),right:region(data,160)});
    const narrow=await draw(),narrowRoi=roi(narrow);
    if(narrowRoi.left[0]!<.03||narrowRoi.left[0]!-narrowRoi.right[0]!<.02)throw Error('Narrow cone failed '+JSON.stringify(narrowRoi));
    const lodSource=async(reference:Uint8ClampedArray)=>{
      const prior=renderer.gpuLodDiagnostics;let sample:typeof renderer.gpuLodDiagnostics=null;
      for(let i=0;i<120&&!sample;i++){
       const result=await wait(()=>renderer.renderWithGpuLod({...frame,timestampSeconds:i/60,pixelTolerance:.00001}),'source LOD');
       if(result.mode!=='gpu-indirect'||(compact?result.compacted!==true:result.compacted===true))throw Error('LOD unavailable '+JSON.stringify(result));
       await wait(()=>renderer.device.queue.onSubmittedWorkDone(),'LOD fence');await wait(()=>new Promise<void>(r=>setTimeout(r,0)),'diagnostic');
       const next=renderer.gpuLodDiagnostics;if(next?.state==='available'&&next.frameId!==undefined&&
         (prior?.state!=='available'||next.sceneGeneration!==prior.sceneGeneration||next.frameId!==prior.frameId))sample=next;
      }
      if(!sample||sample.visibleInstanceCount!==4||sample.visibleInstancesByLevel?.[0]!==4||sample.visibleInstancesByLevel.slice(1).some(n=>n!==0))
       throw Error('Source indirect missing '+JSON.stringify(sample));
      const parity=maxDiff(reference,await image(renderer,canvas));if(parity.changed)throw Error('Spot direct/source LOD mismatch '+JSON.stringify(parity));
      return {sample,parity};
    };
    const initialLod=await lodSource(narrow);
    await wait(()=>renderer.updateProgrammaticScene({sceneGeneration:scene.sceneGeneration,lights:[{lightIndex:spot.lightIndex,intensity:0}]}),'spot off');
    const dark=await draw(),darkRoi=roi(dark);
    if(narrowRoi.left[0]!-darkRoi.left[0]!<.02)throw Error('Spot intensity off ineffective '+JSON.stringify({narrowRoi,darkRoi}));
    await wait(()=>renderer.updateProgrammaticScene({sceneGeneration:scene.sceneGeneration,lights:[{lightIndex:spot.lightIndex,intensity:30,innerConeAngle:.8,outerConeAngle:1.2}]}),'wide cone');
    const wide=await draw(),wideRoi=roi(wide);
    if(wideRoi.right[0]!-narrowRoi.right[0]!<.02)throw Error('Wide cone ineffective '+JSON.stringify({wideRoi,narrowRoi}));
    const wideLod=await lodSource(wide);
    await wait(()=>renderer.updateProgrammaticScene({sceneGeneration:scene.sceneGeneration,lights:[{lightIndex:spot.lightIndex,innerConeAngle:.1,outerConeAngle:.25}]}),'restore narrow');
    const theta=-Math.atan2(5,4),c=Math.cos(theta),sin=Math.sin(theta);
    const rotated=new Float32Array([c,0,-sin,0,0,1,0,0,sin,0,c,0,-2.5,0,-14,1]);
    await wait(()=>renderer.updateProgrammaticScene({sceneGeneration:scene.sceneGeneration,nodes:[{nodeIndex:spotNode.nodeIndex,localMatrix:rotated}]}),'rotate spot');
    const aimed=await draw(),aimedRoi=roi(aimed);
    if(aimedRoi.right[0]!<.03||aimedRoi.right[0]!-aimedRoi.left[0]!<.02)throw Error('Rotated cone failed '+JSON.stringify(aimedRoi));
    const aimedLod=await lodSource(aimed),revision=renderer.getProgrammaticSceneState()!.poseRevision;
    let invalid=false;try{await wait(()=>renderer.updateProgrammaticScene({sceneGeneration:scene.sceneGeneration,lights:[{lightIndex:spot.lightIndex,innerConeAngle:1.3,outerConeAngle:1.2}]}),'invalid cone');}
    catch(error){if(/timed out|deadline expired/.test(String(error)))throw error;invalid=true;}
    if(!invalid||renderer.getProgrammaticSceneState()?.poseRevision!==revision||maxDiff(aimed,await draw()).changed)throw Error('Invalid cone did not roll back');
    const input=programmaticSpotFixture(), authored=input.lights[0]!;
    const {innerConeAngle:_inner,outerConeAngle:_outer,...defaultSpot}=authored;
    await wait(()=>renderer.setProgrammaticScene({...input,lights:[defaultSpot]}),'default cones');
    const defaultImage=await draw(),defaultState=renderer.getProgrammaticSceneState();
    if(!defaultState||defaultState.lights.length!==1)throw Error('Default light missing');
    await wait(()=>renderer.updateProgrammaticScene({sceneGeneration:defaultState.sceneGeneration,lights:[{lightIndex:defaultState.lights[0]!.lightIndex,innerConeAngle:0,outerConeAngle:Math.PI/4}]}),'explicit defaults');
    const defaultParity=maxDiff(defaultImage,await draw());if(defaultParity.changed)throw Error('Default cones differ from glTF defaults '+JSON.stringify(defaultParity));
    images.push(aimed);reports.push({compact,initialLod,wideLod,aimedLod,narrowRoi,darkRoi,wideRoi,aimedRoi,defaultParity});
     await wait(() => renderer.dispose(), 'release canvas for next mode');
   }
   const compactParity=maxDiff(images[0]!,images[1]!);if(compactParity.changed)throw Error('Legacy/compact spot mismatch '+JSON.stringify(compactParity));
   await wait(()=>new Promise<void>(r=>setTimeout(r,0)),'GPU errors');if(errors.length)throw Error(errors.join(' | '));
   state='pass';message=JSON.stringify({reports,compactParity,
    scope:'one synthetic static spot scene, source-level LOD; PNG after fence, no general lighting/performance guarantee'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU '+errors.join(' | '):'');}
  finally{
   for(const r of renderers)retirements.push(()=>r.dispose());
   const cleanup=settleLongBenchmarkCleanup([...pending],retirements,()=>{for(const r of renderers)r.device.destroy();});
   let timedOut=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(error){state='fail';cleanupPending=true;timedOut=/timed out/.test(String(error));message+=' Cleanup '+String(error);}
   const publish=()=>{out.dataset.state=state;out.textContent=state.toUpperCase()+': '+message;};publish();button.disabled=cleanupPending;
   if(timedOut)void cleanup.then(()=>{message+=' Late cleanup complete';publish();button.disabled=false;},e=>{message+=' Late cleanup failed '+String(e);publish();});
  }
 })();
});
