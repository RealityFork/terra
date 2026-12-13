import type {TerraStaticGlbRenderer,TerraStaticGlbRendererFrame} from '../../renderer/static/static-glb-renderer.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from './screen-diffuse-frame.ts';
import {createStaticTexturedScreenDiffuseSource} from '../../renderer/static/static-renderer-screen-diffuse-textured-source.ts';
import {createStaticScreenDiffuseFullscreenBounce} from '../../renderer/static/static-renderer-screen-diffuse-fullscreen-bounce.ts';
import {createScreenDiffuseCompositeOwner} from './screen-diffuse-composite-owner.ts';
import {createScreenDiffuseTemporalOwner} from './screen-diffuse-temporal-owner.ts';
import {createScreenDiffuseReprojectedTemporalOwner} from './screen-diffuse-reprojected-temporal-owner.ts';
import {createScreenDiffuseSpatialOwner} from './screen-diffuse-spatial-owner.ts';
import {createWorldGiScreenGrid} from '../world/world-gi-screen-grid-owner.ts';
import {createWorldSkyComposite} from '../world/world-gi-sky-composite.ts';
import {reuseWorldGiFrame} from '../world/world-gi-update-schedule.ts';
import {createSurfelGiCache} from '../surfel/surfel-gi-cache.ts';
import {createSurfelExtraRaySource} from '../surfel/surfel-gi-ray-source.ts';
import {createSurfelIndirectBounce} from '../surfel/surfel-gi-indirect-bounce.ts';

type Light={readonly direction:readonly [number,number,number];readonly radiance:readonly [number,number,number]};
type Trace={readonly stepLength:number;readonly thickness:number;readonly maxSteps:number;readonly sampleIndex:number;readonly sampleCount?:1|2|4};

/**
 * Experimental screen-only diffuse approximation. Preparation renders one
 * ordinary shadowed frame to discover renderer-owned layouts. It neither
 * substitutes ambient for unknown rays nor performs a world-space fallback.
 * Alpha-tested shadow-map visibility, a single cosine sample and geometric
 * screen tracing are approximations; offscreen/missing rays contribute zero
 * and are unknown. Caller must budget all renderer resources and owner overlap.
 */
export async function createScreenDiffuseGi(renderer:TerraStaticGlbRenderer,o:{
 readonly frame:TerraStaticGlbRendererFrame;readonly screenFrame:ScreenDiffuseFrame;readonly light:Light;
 readonly maxBytes:number;readonly temporalMaxFrames?:number;readonly spatialFilter?:boolean;readonly spatialFilterStep?:number;
 /** Camera-only reprojection is valid for static geometry; changed lights reset history. */
 readonly temporalReprojection?:boolean;
 /** Resolve coverage only for the independent world estimator, not conditional screen hits. */
 readonly normalizeWorldCoverage?:boolean;
 /** Reproject between independent world updates; light changes force a fresh trace. */
 readonly worldUpdateInterval?:number;
 /** False keeps collecting samples after the history reaches its length. */
 readonly freezeWhenConverged?:boolean;
 readonly surfelCache?:{readonly capacity:number;readonly cellSize:number;readonly maxSamples:number;readonly maxAge:number;readonly extraRays?:number;readonly multiBounce?:boolean;readonly closestHitPruning?:boolean};
 readonly worldSky?:{readonly gridWidth:number;readonly gridHeight:number;readonly maxBytes:number;readonly maxWork:number;readonly maxDispatches:number;readonly worldBounce?:boolean;readonly hybridScreenFirst?:boolean;readonly adaptiveCoverage?:boolean;readonly skyDonorBounce?:boolean};
}){
 if(!renderer||!o||!Number.isSafeInteger(o.temporalMaxFrames??1)||(o.temporalMaxFrames??1)<1||(o.temporalMaxFrames??1)>64)throw Error('screen diffuse GI unavailable');
 if(o.surfelCache?.multiBounce!==undefined&&typeof o.surfelCache.multiBounce!=='boolean')throw Error('invalid surfel multi-bounce option');
 if(o.surfelCache?.closestHitPruning!==undefined&&typeof o.surfelCache.closestHitPruning!=='boolean')throw Error('invalid surfel traversal option');
 if(o.surfelCache&&(!Number.isSafeInteger(o.surfelCache.extraRays??0)||(o.surfelCache.extraRays??0)<0||(o.surfelCache.extraRays??0)>4096))throw Error('invalid surfel extra ray count');
 if(o.surfelCache&&(!o.worldSky?.worldBounce||o.worldSky.hybridScreenFirst||(o.worldUpdateInterval??1)!==1))throw Error('surfel cache requires independent world rays updated each frame');
 if(o.worldSky?.hybridScreenFirst&&!o.worldSky.worldBounce)throw Error('hybrid screen fallback requires world bounce');
 if(o.worldSky?.skyDonorBounce&&(!o.worldSky.worldBounce||o.surfelCache?.multiBounce))throw Error('sky donor bounce requires world bounce and excludes cached multi-bounce');
 if(o.normalizeWorldCoverage&&(!o.worldSky?.worldBounce||o.worldSky.hybridScreenFirst))throw Error('coverage normalization requires independent world bounce');
 if(!Number.isSafeInteger(o.worldUpdateInterval??1)||(o.worldUpdateInterval??1)<1||(o.worldUpdateInterval??1)>16||
    ((o.worldUpdateInterval??1)>1&&(!o.normalizeWorldCoverage||!o.temporalReprojection||o.freezeWhenConverged!==false)))
  throw Error('world update interval requires continuous reprojected world coverage');
 if(o.freezeWhenConverged===false&&(!o.temporalReprojection||(o.temporalMaxFrames??1)<2))throw Error('continuous GI requires reprojected history');
 const screenBounceEnabled=!o.worldSky?.worldBounce||!!o.worldSky.hybridScreenFirst;
 const maxFrames=o.temporalMaxFrames??1;
 const initial=snapshotScreenDiffuseFrame(o.screenFrame);
 let layouts:{material:GPUBindGroupLayout;model:GPUBindGroupLayout;format:GPUTextureFormat;generation:number}|undefined;
 const first=await renderer.renderWithDirectionalShadow(o.frame,o.light,{encodeAfterShadow(_encoder,shadow){
  if(shadow.width!==initial.width||shadow.height!==initial.height)throw Error('screen diffuse viewport mismatch');
  layouts={material:shadow.materialLayout,model:shadow.modelLayout,format:shadow.compositeFormat,generation:shadow.sceneGeneration};
 }});
 if(first.mode!=='shadow'||!layouts)throw Error(first.reason??'screen diffuse shadow source unavailable');
 const selected=layouts,device=renderer.device;
 let closing=false,pending=false,disposal:Promise<void>|undefined;
 const current=()=>!closing&&renderer.status==='ready';
 const lost=device.lost.then(()=>{throw Error('device lost');});
 // Every promise is observed by Promise.race, including late rejection.
 const race=<T>(p:Promise<T>):Promise<T>=>Promise.race([p,lost]);
 const retire=async()=>{try{await device.queue.onSubmittedWorkDone();}catch{await device.lost;}};
 let composite:Awaited<ReturnType<typeof createScreenDiffuseCompositeOwner>>|undefined;
 let source:Awaited<ReturnType<typeof createStaticTexturedScreenDiffuseSource>>|undefined;
 let bounce:Awaited<ReturnType<typeof createStaticScreenDiffuseFullscreenBounce>>|undefined;
 let temporal:Awaited<ReturnType<typeof createScreenDiffuseTemporalOwner>>|undefined;
 let reprojected:Awaited<ReturnType<typeof createScreenDiffuseReprojectedTemporalOwner>>|undefined;
 let spatial:Awaited<ReturnType<typeof createScreenDiffuseSpatialOwner>>|undefined;
 let grid:Awaited<ReturnType<typeof createWorldGiScreenGrid>>|undefined;
 let worldSky:Awaited<ReturnType<TerraStaticGlbRenderer['createWorldSkyVisibility']>>|undefined;
 let skyComposite:Awaited<ReturnType<typeof createWorldSkyComposite>>|undefined;
 let surfel:Awaited<ReturnType<typeof createSurfelGiCache>>|undefined;
 let surfelRays:Awaited<ReturnType<typeof createSurfelExtraRaySource>>|undefined;
 let surfelBounce:Awaited<ReturnType<typeof createSurfelIndirectBounce>>|undefined;
 try{
  composite=await createScreenDiffuseCompositeOwner(device,{width:initial.width,height:initial.height,format:selected.format,
   normalizeCoverage:o.normalizeWorldCoverage,maxBytes:o.maxBytes,isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
  if(o.worldSky){
   const ranges=renderer.worldGiStatus.rangeCount;
   if(renderer.worldGiStatus.state!=='ready'||!ranges)throw Error('world sky scene BVH unavailable');
   grid=await createWorldGiScreenGrid(device,{width:o.worldSky.gridWidth,height:o.worldSky.gridHeight,rangeCount:ranges,materialCount:1,
    sampling:o.worldSky.hybridScreenFirst?'screen-misses':'all-surfaces',jitter:o.normalizeWorldCoverage,maxBytes:o.worldSky.maxBytes,maxWork:o.worldSky.maxWork,maxDispatches:o.worldSky.maxDispatches,
    isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
   if(o.surfelCache?.extraRays)surfelRays=await createSurfelExtraRaySource(device,{gridRecords:grid.records,gridCount:grid.admission.count,
    extraCount:o.surfelCache.extraRays,capacity:o.surfelCache.capacity,maxBytes:o.worldSky.maxBytes,isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
   const records=surfelRays?.records??grid.records,recordCount=surfelRays?.count??grid.admission.count;
   worldSky=await renderer.createWorldSkyVisibility(records,recordCount,{maxBytes:o.worldSky.maxBytes,maxDispatches:o.worldSky.maxDispatches,worldBounce:o.worldSky.worldBounce,closestHitPruning:o.surfelCache?.closestHitPruning,skyDonorBounce:o.worldSky.skyDonorBounce});
   skyComposite=await createWorldSkyComposite(device,{width:initial.width,height:initial.height,gridWidth:o.worldSky.gridWidth,gridHeight:o.worldSky.gridHeight,
    depth:composite.depth,normal:composite.normal,screen:composite.indirect,albedo:composite.albedo,records,replaceScreenBounce:o.worldSky.worldBounce&&!o.worldSky.hybridScreenFirst,hybridMissOnly:o.worldSky.hybridScreenFirst,adaptiveCoverage:o.worldSky.adaptiveCoverage,maxBytes:o.worldSky.maxBytes,isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
   if(o.surfelCache)surfel=await createSurfelGiCache(device,{width:initial.width,height:initial.height,recordCount,records,
    depth:composite.depth,normal:composite.normal,albedo:composite.albedo,fallback:skyComposite.output,...o.surfelCache,
    maxBytes:o.maxBytes-composite.bytes,isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
   if(o.surfelCache?.multiBounce&&surfel)surfelBounce=await createSurfelIndirectBounce(device,{records,primary:worldSky.primaryStates,cache:surfel.debugCache,
    count:recordCount,capacity:o.surfelCache.capacity,cellSize:o.surfelCache.cellSize,maxAge:o.surfelCache.maxAge,maxBytes:o.maxBytes,
    isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
   if(grid.admission.bytes+worldSky.bytes+skyComposite.bytes+(surfelRays?.bytes??0)>o.worldSky.maxBytes)throw Error('world sky aggregate budget exceeded');
  }
  if(o.spatialFilter)spatial=await createScreenDiffuseSpatialOwner(device,{width:initial.width,height:initial.height,input:surfel?.output??skyComposite?.output??composite.indirect,
   depth:composite.depth,normal:composite.normal,step:o.spatialFilterStep,maxBytes:o.maxBytes-composite.bytes,isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
  const temporalInput=spatial?.output??surfel?.output??skyComposite?.output??composite.indirect;
  if(maxFrames>1&&o.temporalReprojection)reprojected=await createScreenDiffuseReprojectedTemporalOwner(device,{width:initial.width,height:initial.height,
   input:temporalInput,depth:composite.depth,normal:composite.normal,maxBytes:o.maxBytes-composite.bytes-(spatial?.bytes??0),
   isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
  else if(maxFrames>1)temporal=await createScreenDiffuseTemporalOwner(device,{width:initial.width,height:initial.height,input:temporalInput,
   maxBytes:o.maxBytes-composite.bytes-(spatial?.bytes??0),isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
  source=await createStaticTexturedScreenDiffuseSource(device,{materialLayout:selected.material,modelLayout:selected.model,
   isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
  bounce=await createStaticScreenDiffuseFullscreenBounce(device,{isCurrent:current,raceDeviceLoss:race,waitForRetirement:retire});
  if(surfel&&composite.bytes+surfel.bytes+(surfelBounce?.bytes??0)+(spatial?.bytes??0)+(temporal?.bytes??0)+(reprojected?.bytes??0)>o.maxBytes)throw Error('surfel GI aggregate budget exceeded');
  if(!current())throw Error('screen diffuse preparation stale');
  const c=composite,s=source,b=bounce,t=temporal,r=reprojected,filter=spatial,g=grid,w=worldSky,sky=skyComposite;
  let signature:string|undefined,lightingSignature:string|undefined,accumulated=0,sampleFrame=0,frameSequence=0;
  return {
   debugExtraRayRecords:surfelRays?.records,debugExtraRayOffset:g?.admission.count??0,debugExtraRayCount:surfelRays?surfelRays.count-(g?.admission.count??0):0,
   debugSurfelCache:surfel?.debugCache,debugSurfelCapacity:o.surfelCache?.capacity??0,
   bytes:c.bytes+(t?.bytes??0)+(r?.bytes??0)+(filter?.bytes??0)+(g?.admission.bytes??0)+(w?.bytes??0)+(sky?.bytes??0)+(surfel?.bytes??0)+(surfelRays?.bytes??0)+(surfelBounce?.bytes??0),
   async render(frame:TerraStaticGlbRendererFrame,screen:ScreenDiffuseFrame,light:Light,trace:Trace,skyLight?:{readonly upper:readonly [number,number,number];readonly lower:readonly [number,number,number]}){
    if(!current()||pending||!!w!==!!skyLight)throw Error('screen diffuse frame unavailable');
    if(o.worldSky?.hybridScreenFirst&&(trace.sampleCount??1)!==1)throw Error('hybrid fallback requires one screen sample');
    const camera=snapshotScreenDiffuseFrame(screen);
    if(camera.width!==c.width||camera.height!==c.height||frame.viewProjectionMatrix.length!==16||
       Array.from(camera.viewProjection).some((v,i)=>v!==Math.fround(frame.viewProjectionMatrix[i]!)))
     throw Error('screen diffuse viewport or camera changed; reprepare if resized');
    const nextSignature=JSON.stringify([Array.from(camera.view),Array.from(camera.projection),Array.from(camera.inverseView),
      Array.from(camera.inverseProjection),Array.from(camera.viewProjection),light.direction,light.radiance,
      trace.stepLength,trace.thickness,trace.maxSteps,trace.sampleIndex,trace.sampleCount??1,skyLight]);
    const nextLightingSignature=JSON.stringify([light.direction,light.radiance,trace.stepLength,trace.thickness,trace.maxSteps,trace.sampleIndex,trace.sampleCount??1,skyLight]);
    const count=(t||r)&&nextSignature===signature?Math.min(accumulated,maxFrames):0;
    const frozen=!!(t||r)&&count>=maxFrames&&o.freezeWhenConverged!==false;
    const sampleIndex=(trace.sampleIndex+(r?sampleFrame:count)*(trace.sampleCount??1))>>>0;
    const reuseOnly=reuseWorldGiFrame(o.worldUpdateInterval??1,frameSequence,lightingSignature,nextLightingSignature);
    pending=true;
    let frameToken:ReturnType<typeof c.begin>|undefined;
    let sourceToken:ReturnType<typeof s.encode>|undefined;
    let bounceToken:ReturnType<typeof b.encode>|undefined;
    let temporalToken:ReturnType<NonNullable<typeof t>['encode']>|undefined;
    let reprojectedToken:ReturnType<NonNullable<typeof r>['encode']>|undefined;
    let filterToken:ReturnType<NonNullable<typeof filter>['encode']>|undefined;
    let gridToken:ReturnType<NonNullable<typeof g>['encode']>|undefined;
    let worldToken:ReturnType<NonNullable<typeof w>['encode']>|undefined;
    let skyToken:ReturnType<NonNullable<typeof sky>['encode']>|undefined;
    let surfelToken:ReturnType<NonNullable<typeof surfel>['encode']>|undefined;
    let surfelRayToken:ReturnType<NonNullable<typeof surfelRays>['encode']>|undefined;
    let surfelBounceToken:ReturnType<NonNullable<typeof surfelBounce>['encode']>|undefined;
    let drawView:GPUTextureView|undefined;
    let drew=false;
    try{
     const result=await renderer.renderWithDirectionalShadow(frame,light,{
      encodeAfterShadow(encoder,shadow){
       if(shadow.sceneGeneration!==selected.generation||shadow.materialLayout!==selected.material||
          shadow.modelLayout!==selected.model||shadow.compositeFormat!==selected.format||
          shadow.width!==camera.width||shadow.height!==camera.height)
        throw Error('screen diffuse scene or format changed');
       const revision=Object.freeze({sceneGeneration:shadow.sceneGeneration,frameRevision:shadow.frameRevision});
       frameToken=c.begin(revision);
       if(frozen){drawView=(r??t)?.currentView;if(!drawView)throw Error('screen temporal history unavailable');return;}
       sourceToken=s.encode(encoder,frameToken.attachments,revision,camera,{
        depth:shadow.depthView,sampler:shadow.comparisonSampler,lightViewProjection:shadow.lightViewProjection,
        bias:shadow.receiverBias,direction:shadow.direction as [number,number,number],irradiance:shadow.radiance as [number,number,number],
       },shadow.draws.map(draw=>({vertex:draw.vertex,index:draw.index,indexCount:draw.indexCount,
        material:draw.materialGroup,model:draw.modelGroup,mirrored:draw.mirrored,doubleSided:draw.doubleSided})));
       // Hybrid traces grid representatives for screen misses. Reconstruction
       // onto neighbouring pixels is approximate, not their exact matching ray.
       if(screenBounceEnabled)bounceToken=b.encode(encoder,camera,{depth:frameToken.attachments.depth,normal:frameToken.attachments.normal,
        source:frameToken.attachments.source,albedo:frameToken.attachments.albedo,output:frameToken.indirect},
        {...trace,sampleIndex});
       if(!reuseOnly&&g&&w&&sky&&skyLight){
        gridToken=g.encode(encoder,camera,{depth:frameToken.attachments.depth,normal:frameToken.attachments.normal,
         albedo:frameToken.attachments.albedo,screen:frameToken.indirect},sampleIndex);
        if(surfelRays&&surfel)surfelRayToken=surfelRays.encode(encoder,surfel.debugCache);
        worldToken=w.encode(encoder,o.worldSky?.worldBounce?{...skyLight,sun:light}:skyLight,sampleIndex);
        if(surfelBounce&&surfel&&nextLightingSignature===lightingSignature&&surfel.frameIndex>0)surfelBounceToken=surfelBounce.encode(encoder,surfel.frameIndex);
        skyToken=sky.encode(encoder,camera);drawView=sky.output;
        if(surfel){surfelToken=surfel.encode(encoder,camera,nextLightingSignature!==lightingSignature);drawView=surfel.output;}
       }
       if(filter&&!reuseOnly){filterToken=filter.encode(encoder);drawView=filter.output;}
       if(t){temporalToken=t.encode(encoder,count);drawView=temporalToken.view;}
       if(r){reprojectedToken=r.encode(encoder,camera,nextLightingSignature!==lightingSignature,maxFrames,reuseOnly);drawView=reprojectedToken.view;}
      },
      drawIndirect(pass){if(!frameToken||(!frozen&&(!sourceToken||(screenBounceEnabled&&!bounceToken))))throw Error('screen diffuse source unavailable');
       frameToken.draw(pass,drawView);drew=true;},
     });
     if(result.mode!=='shadow'||!frameToken||(!frozen&&(!sourceToken||(screenBounceEnabled&&!bounceToken)))||!drew)
      throw Error(result.reason??'screen diffuse frame unavailable');
     sourceToken?.submitted();bounceToken?.submitted();gridToken?.submitted();surfelRayToken?.submitted();worldToken?.submitted();surfelBounceToken?.submitted();skyToken?.submitted();surfelToken?.submitted();filterToken?.submitted();temporalToken?.submitted();reprojectedToken?.submitted();frameToken.submitted();
     signature=nextSignature;lightingSignature=nextLightingSignature;if(!frozen&&!reuseOnly)sampleFrame=(sampleFrame+1)>>>0;
     frameSequence=(frameSequence+1)>>>0;
     accumulated=(frozen||reuseOnly)?count:((t||r)?Math.min(count+1,maxFrames):1);
     return {mode:'screen-diffuse' as const,visibility:'screen-space-approximate' as const,
      misses:'unknown' as const,samplesPerPixel:trace.sampleCount??1,accumulatedFrames:accumulated};
    }catch(error){try{reprojectedToken?.cancel();}catch{}try{temporalToken?.cancel();}catch{}try{filterToken?.cancel();}catch{}try{surfelToken?.cancel();}catch{}try{surfelBounceToken?.cancel();}catch{}try{surfelRayToken?.cancel();}catch{}try{skyToken?.cancel();}catch{}try{worldToken?.cancel();}catch{}try{gridToken?.cancel();}catch{}try{bounceToken?.cancel();}catch{}try{sourceToken?.cancel();}catch{}try{frameToken?.cancel();}catch{}throw error;}
    finally{pending=false;}
   },
   resetHistory(){
    if(!current()||pending)throw Error('screen diffuse frame pending or unavailable');
    signature=undefined;lightingSignature=undefined;accumulated=0;sampleFrame=0;frameSequence=0;
   },
   dispose(){
    if(pending)throw Error('screen diffuse frame pending');
    closing=true;return disposal??=(async()=>{await Promise.all([s.dispose(),b.dispose(),c.dispose(),t?.dispose(),r?.dispose(),filter?.dispose(),surfelBounce?.dispose(),surfel?.dispose(),surfelRays?.dispose(),sky?.dispose(),w?.dispose(),g?.dispose()]);})();
   },
  };
 }catch(error){closing=true;await Promise.allSettled([source?.dispose(),bounce?.dispose(),temporal?.dispose(),reprojected?.dispose(),spatial?.dispose(),surfelBounce?.dispose(),surfel?.dispose(),surfelRays?.dispose(),skyComposite?.dispose(),worldSky?.dispose(),grid?.dispose(),composite?.dispose()]);throw error;}
}
