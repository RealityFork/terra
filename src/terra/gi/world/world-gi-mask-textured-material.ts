/** Builds immutable per-range shader parameters for the approximate mip-0
 * MASK path. Caller verifies material/texture/sampler provenance and supplies
 * the scene-owned baseColor view and sampler (white fallback for untextured);
 * it must keep both alive until all work retires. UV transforms/UV1 and
 * unsupported material modes must be rejected before constructing this data. */
export function packWorldGiMaskTextureParams(input:{
 readonly geometryId:number;readonly materialId:number;readonly mode:'OPAQUE'|'MASK';
 readonly factorAlpha:number;readonly cutoff:number;readonly uncertaintyBand:number;
}):ArrayBuffer{
 const id=(n:number)=>Number.isSafeInteger(n)&&n>=0&&n<=0x7fffffff;
 if(!input||!id(input.geometryId)||!id(input.materialId)||(input.mode!=='OPAQUE'&&input.mode!=='MASK')||
    ![input.factorAlpha,input.cutoff,input.uncertaintyBand].every(Number.isFinite)||
    input.factorAlpha<0||input.factorAlpha>1||input.cutoff<0||input.cutoff>1||
    input.uncertaintyBand<=0||input.uncertaintyBand>.5||
    !(Math.fround(input.uncertaintyBand)>0))throw Error('invalid approximate MASK material');
 const bytes=new ArrayBuffer(32);new Uint32Array(bytes,0,4).set([input.geometryId,input.materialId,input.mode==='MASK'?1:0,1]);
 new Float32Array(bytes,16,4).set([input.factorAlpha,input.cutoff,input.uncertaintyBand,0]);return bytes;
}
