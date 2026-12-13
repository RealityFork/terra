/** Test-only analytic linear exposure → Reinhard → exact sRGB encoding. */
export function hdrExposureOracle(rgb:readonly number[],exposure:number):number[] {
  const srgb=(v:number)=>v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055;
  return rgb.map(value=>{const x=value*exposure;return Math.round(255*srgb(x/(1+x)));});
}
