import {assertSH9,type SH9,type Vec3} from './types.ts';

export function sh9(n:Vec3):Float64Array {
 const [x,y,z]=n;
 if(!n.every(Number.isFinite))throw new TypeError('invalid SH direction');
 return new Float64Array([.2820947918,.4886025119*y,.4886025119*z,.4886025119*x,
  1.0925484306*x*y,1.0925484306*y*z,.3153915653*(3*z*z-1),1.0925484306*x*z,.5462742153*(x*x-y*y)]);
}
/** Radiance -> irradiance by Lambert cosine convolution, applied once. */
export function convolveCosine(radiance:SH9):SH9 {
 assertSH9(radiance);const out=new Float32Array(27);
 for(let k=0;k<9;k++){
  const scale=k===0?Math.PI:k<4?2*Math.PI/3:Math.PI/4;
  for(let c=0;c<3;c++)out[k*3+c]=radiance[k*3+c]!*scale;
 }
 return out;
}
export function evaluateIrradiance(coefficients:SH9,normal:Vec3):Vec3 {
 assertSH9(coefficients);
 const length=Math.hypot(...normal);
 if(!Number.isFinite(length)||length===0)throw new RangeError('invalid normal');
 const y=sh9([normal[0]/length,normal[1]/length,normal[2]/length]),out=[0,0,0];
 for(let k=0;k<9;k++)for(let c=0;c<3;c++)out[c]!+=coefficients[k*3+c]!*y[k]!;
 return [Math.max(0,out[0]!),Math.max(0,out[1]!),Math.max(0,out[2]!)];
}
/** Pack one sample for WGSL array<vec4f,9>; padding is zero. */
export function packSH9Vec4(coefficients:SH9):Float32Array {
 assertSH9(coefficients);const out=new Float32Array(36);
 for(let k=0;k<9;k++)for(let c=0;c<3;c++)out[k*4+c]=coefficients[k*3+c]!;
 return out;
}
