import {createGiLambertBaker,mergeGiAccumulations} from '../src/terra/gi/gpu-bake.ts';
import {refineSampleNoise} from '../src/terra/gi/adaptive.ts';
import {convolveCosine,evaluateIrradiance,sh9} from '../src/terra/gi/sh.ts';
import type {SurfaceSample} from '../src/terra/gi/types.ts';
const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLElement>('#result')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');device=await adapter.requestDevice();const d=device;
  d.pushErrorScope('validation');
  const point:SurfaceSample={domainId:0,uv:[.5,.5],position:[0,0,0],geometricNormal:[0,0,1],supportRadius:1,
   coefficients:new Float32Array(27),gradientU:new Float32Array(27),gradientV:new Float32Array(27),sampleCount:0};
  const below=[{id:0,materialId:0,p0:[-1,-1,-5] as const,p1:[1,-1,-5] as const,p2:[0,1,-5] as const}];
  const sky=await createGiLambertBaker(d,{triangles:below,materials:[{albedo:[.5,.5,.5]}],
   environment:[1,.5,.25],sunDirection:[0,0,1],sunIrradiance:[0,0,0]});
  const splitA=(await sky.bakeSamples([point],0,512,0))[0]!,splitB=(await sky.bakeSamples([point],512,512,0))[0]!;
  const merged=mergeGiAccumulations(splitA,splitB),whole=(await sky.bakeSamples([point],0,1024,0))[0]!;
  if(merged.coefficients.some((x,i)=>Math.abs(x-whole.coefficients[i]!)>3e-4))throw Error('sampleOffset accumulation mismatch');
  const batches=[whole];for(let i=1;i<8;i++)batches.push((await sky.bakeSamples([point],0,1024,i))[0]!);
  const avg=new Float32Array(27);for(const b of batches)for(let i=0;i<27;i++)avg[i]!+=b.coefficients[i]!/8;
  const skyE=evaluateIrradiance(avg,[0,0,1]);sky.dispose();
  for(let i=0;i<3;i++)if(Math.abs(skyE[i]!-Math.PI*[1,.5,.25][i]!)>.15)
   throw Error('constant sky irradiance mismatch: '+JSON.stringify(skyE));
  const sunOnly=await createGiLambertBaker(d,{triangles:below,materials:[{albedo:[.5,.5,.5]}],
   environment:[0,0,0],sunDirection:[0,0,1],sunIrradiance:[20,20,20]});
  const dark=(await sunOnly.bakeSamples([point],0,512,0))[0]!.coefficients;sunOnly.dispose();
  if(dark.some(x=>Math.abs(x)>1e-7))throw Error('direct analytic sun was added at root');
  const above=[
   {id:1,materialId:0,p0:[-100,-100,1] as const,p1:[100,-100,1] as const,p2:[100,100,1] as const},
   {id:2,materialId:0,p0:[-100,-100,1] as const,p1:[100,100,1] as const,p2:[-100,100,1] as const},
  ];
  const bounce=await createGiLambertBaker(d,{triangles:above,materials:[{albedo:[.5,.25,.1]}],
   environment:[0,0,0],sunDirection:[0,0,-1],sunIrradiance:[Math.PI,Math.PI,Math.PI]});
  const indirect=(await bounce.bakeSamples([point],0,8192,0))[0]!.coefficients;bounce.dispose();
  const bounceE=evaluateIrradiance(indirect,[0,0,1]);
  for(let i=0;i<3;i++)if(Math.abs(bounceE[i]!-Math.PI*[.5,.25,.1][i]!)>.18)
   throw Error('reflected analytic sun mismatch: '+JSON.stringify(bounceE));
  const albedoTexture=d.createTexture({size:[1,1,1],format:'rgba8unorm-srgb',
   usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  d.queue.writeTexture({texture:albedoTexture},new Uint8Array([128,64,32,255]),{bytesPerRow:4},[1,1,1]);
  const uv=[[.5,.5],[.5,.5],[.5,.5]] as const;
  const textured=await createGiLambertBaker(d,{triangles:above.map(t=>({...t,gpuUv:uv})),
   materials:[{albedo:[1,1,1],baseColorLayer:0}],albedoTexture:{view:albedoTexture.createView({dimension:'2d-array'}),sampler:d.createSampler(),layers:1},
   environment:[0,0,0],sunDirection:[0,0,-1],sunIrradiance:[Math.PI,Math.PI,Math.PI]});
  const texturedE=evaluateIrradiance((await textured.bakeSamples([point],0,8192,0))[0]!.coefficients,[0,0,1]);textured.dispose();albedoTexture.destroy();
  const srgb=(x:number)=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4;
  for(let c=0;c<3;c++)if(Math.abs(texturedE[c]!-Math.PI*srgb([128,64,32][c]!/255))>.06)
   throw Error('textured albedo bounce mismatch: '+JSON.stringify(texturedE));
  const colorTexture=d.createTexture({size:[2,1,1],format:'rgba8unorm-srgb',
   usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  d.queue.writeTexture({texture:colorTexture},new Uint8Array([255,0,0,255,0,255,0,255]),{bytesPerRow:8},[2,1,1]);
  const splitUv=[
   [[0,.5],[1,.5],[1,.5]] as const,
   [[0,.5],[1,.5],[0,.5]] as const,
  ];
  const spatialColor=await createGiLambertBaker(d,{triangles:above.map((t,i)=>({...t,gpuUv:splitUv[i]!})),
   materials:[{albedo:[1,1,1],baseColorLayer:0}],albedoTexture:{view:colorTexture.createView({dimension:'2d-array'}),sampler:d.createSampler(),layers:1},
   environment:[0,0,0],sunDirection:[0,0,-1],sunIrradiance:[Math.PI,Math.PI,Math.PI]});
  const spatialE=evaluateIrradiance((await spatialColor.bakeSamples([point],0,16384,0))[0]!.coefficients,[0,0,1]);spatialColor.dispose();colorTexture.destroy();
  if(Math.abs(spatialE[0]-Math.PI/2)>.12||Math.abs(spatialE[1]-Math.PI/2)>.12||spatialE[2]>.001)
   throw Error('textured UV interpolation mismatch: '+JSON.stringify(spatialE));
  const emitter=[
   {id:3,materialId:0,p0:[-1,-1,1] as const,p1:[1,1,1] as const,p2:[1,-1,1] as const},
   {id:4,materialId:0,p0:[-1,-1,1] as const,p1:[-1,1,1] as const,p2:[1,1,1] as const},
  ];
  const emission=[1,.5,.25] as const;
  const areaLight=await createGiLambertBaker(d,{triangles:emitter,materials:[{albedo:[0,0,0],emission}],
   environment:[0,0,0],sunDirection:[0,0,1],sunIrradiance:[0,0,0]});
  const emitterSH=(await areaLight.bakeSamples([point],0,16384,0))[0]!.coefficients;areaLight.dispose();
  const emitterE=evaluateIrradiance(emitterSH,[0,0,1]),reference=new Float32Array(27);
  const grid=128,h=.9995;
  for(let y=0;y<grid;y++)for(let x=0;x<grid;x++){
   const px=-1+2*(x+.5)/grid,py=-1+2*(y+.5)/grid,r=Math.hypot(px,py,h);
   const basis=sh9([px/r,py/r,h/r]),solidAngle=(4/(grid*grid))*h/(r*r*r);
   for(let k=0;k<9;k++)for(let c=0;c<3;c++)reference[k*3+c]!+=basis[k]!*emission[c]!*solidAngle;
  }
  const referenceE=evaluateIrradiance(convolveCosine(reference),[0,0,1]);
  for(let c=0;c<3;c++)if(Math.abs(emitterE[c]!-referenceE[c]!)>.08)
   throw Error('emissive surface mismatch: '+JSON.stringify({emitterE,referenceE}));
  const blocker=[
   {id:5,materialId:1,p0:[-2,-2,.5] as const,p1:[2,-2,.5] as const,p2:[2,2,.5] as const},
   {id:6,materialId:1,p0:[-2,-2,.5] as const,p1:[2,2,.5] as const,p2:[-2,2,.5] as const},
  ];
  const blocked=await createGiLambertBaker(d,{triangles:[...emitter,...blocker],
   materials:[{albedo:[0,0,0],emission},{albedo:[0,0,0]}],environment:[0,0,0],
   sunDirection:[0,0,1],sunIrradiance:[0,0,0]});
  const shadow=(await blocked.bakeSamples([point],0,1024,0))[0]!.coefficients;blocked.dispose();
  if(shadow.some(x=>Math.abs(x)>1e-7))throw Error('occluded emitter leaked through blocker');
  const adaptive=await createGiLambertBaker(d,{triangles:below,materials:[{albedo:[.5,.5,.5]}],
   environment:[1,.5,.25],sunDirection:[0,0,1],sunIrradiance:[0,0,0]});
  const testPoint:SurfaceSample={...point,coefficients:new Float32Array(27),sampleCount:0};
  const refinement=await refineSampleNoise([testPoint],adaptive,1,{minSamples:64,maxSamples:128,relativeNoise:10});
  adaptive.dispose();
  if(testPoint.sampleCount!==64||refinement.unconverged.length)throw Error('adaptive GPU integration failed');
  const error=await d.popErrorScope();if(error)throw error;
  result.textContent='PASS: sky, sun, colored bounce, emitter, occlusion and adaptive accumulation: '+JSON.stringify({skyE,bounceE,texturedE,spatialE,emitterE,referenceE});
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{device?.destroy();button.disabled=false;}
})();};
