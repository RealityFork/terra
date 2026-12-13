import {evaluateIrradiance} from './sh.ts';
import type {SH9,Vec2,Vec3} from './types.ts';

export const DEFAULT_BAKE_CONFIG=Object.freeze({initialSpacing:.5,minSpacing:.03125,
 pilotSamples:64,minSamples:256,maxSamples:16384,relativeNoise:.02,absoluteNoise:.002,
 relativeSpatialError:.05,absoluteSpatialError:.005});
function normalize(v:Vec3):Vec3 {
 const n=Math.hypot(...v);if(!Number.isFinite(n)||n<1e-12)throw new RangeError('invalid normal');
 return [v[0]/n,v[1]/n,v[2]/n];
}
const cross=(a:Vec3,b:Vec3):Vec3=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
/** Geometric, shading and eight 45-degree world-space control normals. */
export function controlNormals(geometric:Vec3,shading:Vec3):Vec3[]{
 const n=normalize(geometric),s=normalize(shading),u=normalize(cross(Math.abs(n[2])<.9?[0,0,1]:[0,1,0],n)),v=cross(n,u),out:Vec3[]=[n,s];
 for(let k=0;k<8;k++){const angle=k*Math.PI/4,a=Math.cos(angle)/Math.SQRT2,b=Math.sin(angle)/Math.SQRT2,c=1/Math.SQRT2;
  out.push([a*u[0]+b*v[0]+c*n[0],a*u[1]+b*v[1]+c*n[1],a*u[2]+b*v[2]+c*n[2]]);
 }return out;
}
/** Area-weighted luminance of already convolved irradiance samples. */
export function calculateBakeEnergyScale(samples:readonly {coefficients:SH9;normal:Vec3;worldArea:number}[]):number {
 let sum=0,area=0;
 for(const s of samples){
  if(!Number.isFinite(s.worldArea)||s.worldArea<0)throw new RangeError('invalid world area');
  const e=evaluateIrradiance(s.coefficients,s.normal);
  sum+=s.worldArea*(.2126*e[0]+.7152*e[1]+.0722*e[2]);area+=s.worldArea;
 }
 if(area<=0)throw new Error('energy scale requires positive surface area');
 return Math.max(1e-6,sum/area);
}
export interface ErrorObservation {normal:Vec3;channel:number;estimate:number;error:number;tolerance:number;pass:boolean;}
/** Eight independent equal-size batches. The caller is responsible for
 * independent scrambles and accounting for their existing sample offsets. */
export function assessBatchNoise(batches:readonly SH9[],normals:readonly Vec3[],energyScale:number,
 relative:number=DEFAULT_BAKE_CONFIG.relativeNoise,absolute:number=DEFAULT_BAKE_CONFIG.absoluteNoise):ErrorObservation[]{
 if(batches.length!==8||!normals.length||!Number.isFinite(energyScale)||energyScale<=0||
  !Number.isFinite(relative)||relative<0||!Number.isFinite(absolute)||absolute<0)throw new RangeError('invalid noise assessment inputs');
 const out:ErrorObservation[]=[];
 for(const normal of normals){
  const values=batches.map(b=>evaluateIrradiance(b,normal));
  for(let channel=0;channel<3;channel++){
   const mean=values.reduce((s,v)=>s+v[channel]!,0)/8;
   const variance=values.reduce((s,v)=>s+(v[channel]!-mean)**2,0)/7;
   const error=2.365*Math.sqrt(variance)/Math.sqrt(8),tolerance=Math.max(relative*Math.abs(mean),absolute*energyScale);
   out.push({normal,channel,estimate:mean,error,tolerance,pass:error<=tolerance});
  }
 }return out;
}
export function assessSpatialError(reconstructed:SH9,control:SH9,normals:readonly Vec3[],energyScale:number,
 relative:number=DEFAULT_BAKE_CONFIG.relativeSpatialError,absolute:number=DEFAULT_BAKE_CONFIG.absoluteSpatialError):ErrorObservation[]{
 if(!normals.length||!Number.isFinite(energyScale)||energyScale<=0||
  !Number.isFinite(relative)||relative<0||!Number.isFinite(absolute)||absolute<0)throw new RangeError('invalid spatial assessment inputs');
 const out:ErrorObservation[]=[];
 for(const normal of normals){const a=evaluateIrradiance(reconstructed,normal),b=evaluateIrradiance(control,normal);
  for(let channel=0;channel<3;channel++){const error=Math.abs(a[channel]!-b[channel]!),tolerance=Math.max(relative*Math.abs(b[channel]!),absolute*energyScale);
   out.push({normal,channel,estimate:b[channel]!,error,tolerance,pass:error<=tolerance});}
 }return out;
}
/** Clip triangle against a UV cell. A thin triangle passing through a cell is
 * detected even when none of the rectangle's corners lie inside the triangle. */
export function intersectTriangleCell(triangle:readonly [Vec2,Vec2,Vec2],min:Vec2,max:Vec2):{polygon:Vec2[];interior:Vec2;area:number}|null{
 if(![...triangle.flat(),...min,...max].every(Number.isFinite)||min[0]>=max[0]||min[1]>=max[1])throw new RangeError('invalid UV intersection input');
 let polygon:Vec2[]=[...triangle];
 for(const [axis,bound,greater] of [[0,min[0],true],[0,max[0],false],[1,min[1],true],[1,max[1],false]] as const){
  const input=polygon;polygon=[];if(!input.length)break;
  let a=input[input.length-1]!,aInside=greater?a[axis]>=bound:a[axis]<=bound;
  for(const b of input){const bInside=greater?b[axis]>=bound:b[axis]<=bound;
   if(aInside!==bInside){const t=(bound-a[axis])/(b[axis]-a[axis]);polygon.push([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]);}
   if(bInside)polygon.push(b);a=b;aInside=bInside;
  }
 }
 if(polygon.length<3)return null;
 let twice=0,cx=0,cy=0;for(let i=0;i<polygon.length;i++){const a=polygon[i]!,b=polygon[(i+1)%polygon.length]!,t=a[0]*b[1]-b[0]*a[1];twice+=t;cx+=(a[0]+b[0])*t;cy+=(a[1]+b[1])*t;}
 if(Math.abs(twice)<1e-18)return null;
 return {polygon,interior:[cx/(3*twice),cy/(3*twice)],area:Math.abs(twice)/2};
}
