import {assessBatchNoise,controlNormals,DEFAULT_BAKE_CONFIG} from './bake.ts';
import {assertSH9,type SH9,type SurfaceSample,type Vec3} from './types.ts';

export interface AdaptiveBakeResult {
 samples:readonly SurfaceSample[];
 /** Samples that reached maxSamples without meeting the noise threshold. */
 unconverged:readonly SurfaceSample[];
}
export interface IndependentBatchBaker {
 bakeSamples(samples:readonly SurfaceSample[],offset:number,count:number,batch:number):
  Promise<readonly {coefficients:SH9;sampleOffset:number;sampleCount:number;batch:number}[]>;
}

/** Adaptive ray counts across eight independent scrambles. Counts refer to the
 * sum of all eight batches. Rejects malformed backend results rather than
 * silently using incomplete or wrongly ordered lighting data. */
export async function refineSampleNoise(
 samples:readonly SurfaceSample[],baker:IndependentBatchBaker,energyScale:number,
 options:{minSamples?:number;maxSamples?:number;relativeNoise?:number;absoluteNoise?:number;
  shadingNormal?:(sample:SurfaceSample)=>Vec3;signal?:AbortSignal}={},
):Promise<AdaptiveBakeResult>{
 const min=options.minSamples??DEFAULT_BAKE_CONFIG.minSamples,max=options.maxSamples??DEFAULT_BAKE_CONFIG.maxSamples;
 const relative=options.relativeNoise??DEFAULT_BAKE_CONFIG.relativeNoise,absolute=options.absoluteNoise??DEFAULT_BAKE_CONFIG.absoluteNoise;
 if(!Number.isSafeInteger(min)||!Number.isSafeInteger(max)||min<8||max<min||min%8!==0||max%8!==0||
  !Number.isFinite(energyScale)||energyScale<=0||!Number.isFinite(relative)||relative<0||!Number.isFinite(absolute)||absolute<0)
  throw new RangeError('invalid adaptive sample settings');
 if(new Set(samples).size!==samples.length)throw new Error('duplicate GI sample');
 if(samples.some(s=>s.sampleCount!==0))throw new Error('adaptive refinement requires fresh samples');
 type State={sample:SurfaceSample;batches:SH9[];perBatch:number;done:boolean};
 const state:State[]=samples.map(sample=>({sample,batches:Array.from({length:8},()=>new Float32Array(27)),perBatch:0,done:false}));
 const unconverged:SurfaceSample[]=[];
 while(state.some(s=>!s.done)){
  if(options.signal?.aborted)throw new DOMException('GI bake aborted','AbortError');
  const pending=state.filter(s=>!s.done);
  // All unfinished samples double together; converged ones leave the cohort.
  const offset=pending[0]!.perBatch;
  if(pending.some(s=>s.perBatch!==offset))throw new Error('inconsistent GI batch progression');
  const next=Math.min(max/8,offset===0?min/8:offset*2),additional=next-offset;
  for(let batch=0;batch<8;batch++){
   if(options.signal?.aborted)throw new DOMException('GI bake aborted','AbortError');
   const results=await baker.bakeSamples(pending.map(s=>s.sample),offset,additional,batch);
   if(results.length!==pending.length)throw new Error('GI baker result length mismatch');
   for(let i=0;i<pending.length;i++){
    const item=results[i]!,s=pending[i]!;
    if(item.sampleOffset!==offset||item.sampleCount!==additional||item.batch!==batch)
     throw new Error('GI baker returned wrong sample range');
    assertSH9(item.coefficients);
    for(let k=0;k<27;k++)s.batches[batch]![k]=(s.batches[batch]![k]!*offset+item.coefficients[k]!*additional)/next;
   }
  }
  for(const s of pending){
   s.perBatch=next;s.sample.sampleCount=next*8;
   for(let k=0;k<27;k++)s.sample.coefficients[k]=s.batches.reduce((sum,b)=>sum+b[k]!/8,0);
   const normals=controlNormals(s.sample.geometricNormal,options.shadingNormal?.(s.sample)??s.sample.geometricNormal);
   const passes=assessBatchNoise(s.batches,normals,energyScale,relative,absolute).every(x=>x.pass);
   if(passes||next*8===max){s.done=true;if(!passes)unconverged.push(s.sample);}
  }
 }
 return {samples,unconverged};
}
