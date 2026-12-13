/** MASK classification contract used inside a closest-hit traversal.
 * Bounds are inclusive and must conservatively cover alpha after the glTF
 * base-color texture, factor and COLOR_0 multiplication for the chosen ray
 * footprint and sampling policy. Supplying validated bounds and material
 * provenance is the caller's responsibility; an unbounded or unsupported
 * material must use [0,1], not a guessed sample. No raster parity is implied. */
export type WorldGiMaskDecision='transparent'|'opaque'|'unavailable';
export function classifyWorldGiMaskAlpha(lower:number,upper:number,cutoff:number):WorldGiMaskDecision {
 if(!Number.isFinite(lower)||!Number.isFinite(upper)||!Number.isFinite(cutoff)||
    lower<0||upper>1||lower>upper||cutoff<0||cutoff>1)return 'unavailable';
 if(upper<cutoff)return 'transparent';
 if(lower>=cutoff)return 'opaque';
 return 'unavailable';
}

/** Metadata-only material uniform. The certified interval is inclusive and
 * already f32-outward-rounded. Caller must derive it from immutable scene-owned
 * texture, sampler, material, vertex colors and selected footprint; arbitrary
 * caller-supplied numbers do not establish that proof. */
export function packWorldGiMaskRange(input:{
 readonly geometryId:number;readonly materialId:number;
 readonly material: {readonly mode:'OPAQUE'}|{readonly mode:'MASK';readonly lower:number;readonly upper:number;readonly cutoff:number};
}):ArrayBuffer {
 const id=(n:number)=>Number.isSafeInteger(n)&&n>=0&&n<=0x7fffffff;
 if(!input||!id(input.geometryId)||!id(input.materialId)||!input.material||
    (input.material.mode!=='OPAQUE'&&input.material.mode!=='MASK'))throw Error('invalid MASK range');
 let lower=0,upper=1,cutoff=0;
 if(input.material.mode==='MASK'){
  ({lower,upper,cutoff}=input.material);
  if(classifyWorldGiMaskAlpha(lower,upper,cutoff)==='unavailable'&&
     (!Number.isFinite(lower)||!Number.isFinite(upper)||!Number.isFinite(cutoff)||lower<0||upper>1||lower>upper||cutoff<0||cutoff>1))
   throw Error('invalid MASK interval');
  if(![lower,upper,cutoff].every(n=>Object.is(Math.fround(n),n)))throw Error('MASK interval must be outward-rounded f32');
 }
 const bytes=new ArrayBuffer(32);
 new Uint32Array(bytes,0,4).set([input.geometryId,input.materialId,input.material.mode==='MASK'?1:0,1]);
 new Float32Array(bytes,16,4).set([lower,upper,cutoff,0]);return bytes;
}

/** WGSL status 0=transparent, 1=opaque, 2=unavailable. The containing
 * traversal must continue on 0 without changing the ray minimum/distance,
 * test every coincident candidate, accept 1 only after complete coverage, and
 * propagate 2 even if another candidate hit. Inputs must already be validated
 * finite f32; GPU compilers may assume NaN/Inf do not occur. */
export const WORLD_GI_MASK_ALPHA_INTERVAL_WGSL=/* wgsl */ `
fn terraWorldGiMaskClassify(alphaBounds:vec2<f32>,cutoff:f32)->u32 {
 if(!(alphaBounds.x>=0.0&&alphaBounds.y<=1.0&&alphaBounds.x<=alphaBounds.y&&cutoff>=0.0&&cutoff<=1.0)){return 2u;}
 if(alphaBounds.y<cutoff){return 0u;}
 if(alphaBounds.x>=cutoff){return 1u;}
 return 2u;
}
`;
