import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

const canvas=document.querySelector<HTMLCanvasElement>('#canvas')!,output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
/** Same bounds/materials; reverse caster winding to remove its shadow without moving it. */
function fixture(off:boolean,alpha:number):Uint8Array {
 const positions=new Float32Array([-1.5,-1.5,0,1.5,-1.5,0,1.5,1.5,0,-1.5,1.5,0]);
 const normals=new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]);
 const indices=new Uint16Array([0,1,2,0,2,3,0,2,1,0,3,2]);
 const binary=new Uint8Array(positions.byteLength+normals.byteLength+indices.byteLength);
 binary.set(new Uint8Array(positions.buffer));binary.set(new Uint8Array(normals.buffer),positions.byteLength);
 binary.set(new Uint8Array(indices.buffer),positions.byteLength+normals.byteLength);
 const doc={asset:{version:'2.0'},buffers:[{byteLength:binary.length}],bufferViews:[
  {buffer:0,byteOffset:0,byteLength:positions.byteLength},{buffer:0,byteOffset:positions.byteLength,byteLength:normals.byteLength},
  {buffer:0,byteOffset:positions.byteLength+normals.byteLength,byteLength:indices.byteLength}],
  accessors:[{bufferView:0,componentType:5126,count:4,type:'VEC3',min:[-1.5,-1.5,0],max:[1.5,1.5,0]},
   {bufferView:1,componentType:5126,count:4,type:'VEC3'},{bufferView:2,componentType:5123,count:6,type:'SCALAR'},
   {bufferView:2,byteOffset:12,componentType:5123,count:6,type:'SCALAR'}],
  materials:[
   {pbrMetallicRoughness:{baseColorFactor:[.65,.65,.65,1],metallicFactor:0,roughnessFactor:1}},
   {alphaMode:'BLEND',pbrMetallicRoughness:{baseColorFactor:[.9,.1,.1,alpha],metallicFactor:0,roughnessFactor:1}},
   {pbrMetallicRoughness:{baseColorFactor:[.1,.4,.2,1],metallicFactor:0,roughnessFactor:1}}],
  meshes:[{primitives:[{attributes:{POSITION:0,NORMAL:1},indices:2,material:0}]},
   {primitives:[{attributes:{POSITION:0,NORMAL:1},indices:2,material:1}]},
   {primitives:[{attributes:{POSITION:0,NORMAL:1},indices:off?3:2,material:2}]}],
  nodes:[{mesh:0,translation:[0,0,-.2]},{mesh:1,translation:[0,0,.1]},
   {mesh:2,translation:[0,0,.6],scale:[.26,.20,1]}],scenes:[{nodes:[0,1,2]}],scene:0};
 const json=new TextEncoder().encode(JSON.stringify(doc)),n=Math.ceil(json.length/4)*4,b=Math.ceil(binary.length/4)*4;
 const out=new Uint8Array(28+n+b),dv=new DataView(out.buffer);
 dv.setUint32(0,0x46546c67,true);dv.setUint32(4,2,true);dv.setUint32(8,out.length,true);
 dv.setUint32(12,n,true);dv.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+n);out.set(json,20);
 dv.setUint32(20+n,b,true);dv.setUint32(24+n,0x004e4942,true);out.set(binary,28+n);return out;
}
async function capture():Promise<Uint8ClampedArray>{
 const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(b=>b?.size?resolve(b):reject(Error('PNG unavailable')),'image/png'));
 const bitmap=await createImageBitmap(blob);
 try {const c=document.createElement('canvas');c.width=bitmap.width;c.height=bitmap.height;const ctx=c.getContext('2d',{willReadFrequently:true});if(!ctx)throw Error('2D capture unavailable');ctx.drawImage(bitmap,0,0);return ctx.getImageData(0,0,c.width,c.height).data;}finally{bitmap.close();}
}
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';
 void(async()=>{let renderer:TerraStaticGlbRenderer|undefined;let status='fail',message='';const errors:string[]=[],operations=new Set<Promise<unknown>>(),retirements:Array<()=>Promise<unknown>>=[];const deadline=performance.now()+90000;
  const wait=async<T>(start:()=>Promise<T>,label:string,ms=deadline-performance.now()):Promise<T>=>{if(ms<=0)throw Error(label+' deadline');const p=start();operations.add(p);void p.then(()=>operations.delete(p),()=>operations.delete(p));let timer=0;try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timeout')),ms);})]);}finally{clearTimeout(timer);}};
  try{
   if(!navigator.gpu||!await wait(()=>navigator.gpu.requestAdapter(),'adapter')){status='skip';message='WebGPU unavailable';return;}
   const opening=createTerraStaticGlbRenderer(canvas,{directLighting:'bounded',directionalShadow:{mapSize:512}});
   try{renderer=await wait(()=>opening,'renderer');}catch(e){retirements.push(()=>opening.then(async late=>{await late.dispose();late.device.destroy();},()=>undefined));throw e;}
   const r=renderer;r.device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
   void r.device.lost.then(info=>{if(info.reason!=='destroyed')errors.push('device lost: '+info.message);});
   const frame={viewProjectionMatrix:new Float32Array([2/3,0,0,0,0,2/3,0,0,0,0,-.5,0,0,0,.7,1]),cameraPosition:[0,0,5] as const};
   const light={direction:[1.6,0,1] as const,radiance:[1,1,1] as const};
   const images:Uint8ClampedArray[]=[];
   for(const [off,alpha] of [[false,.75],[true,.75],[false,0],[true,0]] as const){
    await wait(()=>r.setScene(fixture(off,alpha)),'set scene');
    if(r.activeDrawCount!==3)throw Error('expected three color draws');
    const result=await wait(()=>r.renderWithDirectionalShadow(frame,light),'shadow');
    if(result.mode!=='shadow')throw Error('Expected actual shadow path: '+JSON.stringify(result));
    await wait(()=>r.device.queue.onSubmittedWorkDone(),'GPU fence');images.push(await wait(capture,'PNG'));
   }
   const linear=(v:number)=>{const x=v/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
   let shadowPixels=0,blendPixels=0,interactionPixels=0,outsideShadow=0,deltaMax=0;
   for(let y=Math.floor(canvas.height*.40);y<Math.floor(canvas.height*.60);y++)for(let x=0;x<canvas.width;x++){
    const i=(y*canvas.width+x)*4;
    const [on,off,zeroOn,zeroOff]=images;
    const d=linear(off![i]!)-linear(on![i]!);
    const noBlend=linear(zeroOff![i]!)-linear(zeroOn![i]!);
    const blend=Math.abs(linear(off![i]!)-linear(zeroOff![i]!));
    if(x>=canvas.width*.10&&x<canvas.width*.30){if(d>.01)shadowPixels++;if(blend>.02)blendPixels++;if(d>.01&&blend>.02&&Math.abs(d-noBlend)>.003)interactionPixels++;deltaMax=Math.max(deltaMax,d);}
    if(x>=canvas.width*.70&&x<canvas.width*.82&&d>.01)outsideShadow++;
   }
   if(shadowPixels<25||blendPixels<25||interactionPixels<15||outsideShadow>30)throw Error('Shadow/BLEND controls insufficient: '+JSON.stringify({shadowPixels,blendPixels,interactionPixels,outsideShadow,deltaMax}));
   await wait(()=>new Promise<void>(resolve=>setTimeout(resolve,0)),'diagnostics');if(errors.length)throw Error(errors.join(' | '));
   status='pass';message=JSON.stringify({shadowPixels,blendPixels,interactionPixels,outsideShadow,deltaMax,
    scope:'Synthetic static OPAQUE caster and background + BLEND receiver; same-fit reversed-winding control, alpha-zero control; SDR canvas PNG after queue fence. BLEND does not cast; no general quality claim.'},null,2);
  }catch(error){message=String(error instanceof Error?error.stack??error.message:error)+(errors.length?' GPU: '+errors.join(' | '):'');}
  finally{if(renderer)retirements.push(()=>renderer!.dispose());const cleanup=settleLongBenchmarkCleanup([...operations],retirements,()=>renderer?.device.destroy());
   let pending=false;try{await wait(()=>cleanup,'cleanup',5000);}catch(e){pending=true;status='fail';message+=' Cleanup '+String(e);}
   output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message;button.disabled=pending;
  }
 })();
};
