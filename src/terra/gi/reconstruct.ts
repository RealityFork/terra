import {assertSH9,type SH9,type SurfaceDomain,type SurfaceSample,type Vec2} from './types.ts';

/** Compact-support Wendland weight, zero at and outside the support boundary. */
export function wendland(r:number):number {
 if(!Number.isFinite(r)||r<0)throw new RangeError('invalid normalized distance');
 return r>=1?0:(1-r)**4*(1+4*r);
}
function validate(sample:SurfaceSample){
 if(!sample.uv.every(Number.isFinite)||!Number.isFinite(sample.supportRadius)||sample.supportRadius<=0)throw new TypeError('invalid surface sample');
 assertSH9(sample.coefficients);assertSH9(sample.gradientU);assertSH9(sample.gradientV);
}
/** Weighted least-squares SH gradient fit. supportRadius must be twice the
 * local leaf size in domain UV. Singular neighborhoods get zero gradients. */
export function fitGradients(domain:SurfaceDomain):void {
 for(const s of domain.samples)validate(s);
 for(const a of domain.samples){
  let a00=0,a01=0,a11=0;const bu=new Float64Array(27),bv=new Float64Array(27),h=a.supportRadius;
  for(const b of domain.samples){
   if(a===b||a.domainId!==b.domainId)continue;
   const u=(b.uv[0]-a.uv[0])/h,v=(b.uv[1]-a.uv[1])/h,w=wendland(Math.hypot(u,v));if(w===0)continue;
   a00+=w*u*u;a01+=w*u*v;a11+=w*v*v;
   for(let k=0;k<27;k++){const delta=b.coefficients[k]!-a.coefficients[k]!;bu[k]!+=w*u*delta;bv[k]!+=w*v*delta;}
  }
  const det=a00*a11-a01*a01,scale=(a00+a11)**2;
  a.gradientU.fill(0);a.gradientV.fill(0);
  if(scale===0||det<=1e-10*scale)continue;
  for(let k=0;k<27;k++){
   a.gradientU[k]=(a11*bu[k]!-a01*bv[k]!)/(det*h);
   a.gradientV[k]=(a00*bv[k]!-a01*bu[k]!)/(det*h);
  }
 }
}
export class UncoveredSurfaceError extends Error {
 constructor(readonly uv:Vec2){super('No surface samples cover the requested UV; add and bake a sample');this.name='UncoveredSurfaceError';}
}
/** Reconstruct signed SH coefficients, preserving negative coefficients. */
export function reconstructSH(domain:SurfaceDomain,domainId:number,uv:Vec2):SH9 {
 if(!uv.every(Number.isFinite))throw new TypeError('invalid reconstruction UV');
 const result=new Float64Array(27);let total=0;
 for(const sample of domain.samples){
  if(sample.domainId!==domainId)continue;validate(sample);
  const du=uv[0]-sample.uv[0],dv=uv[1]-sample.uv[1],w=wendland(Math.hypot(du,dv)/sample.supportRadius);
  if(w===0)continue;total+=w;
  for(let k=0;k<27;k++)result[k]!+=w*(sample.coefficients[k]!+sample.gradientU[k]!*du+sample.gradientV[k]!*dv);
 }
 if(total===0)throw new UncoveredSurfaceError(uv);
 return Float32Array.from(result,x=>x/total);
}
