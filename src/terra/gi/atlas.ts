import {worldAreaJacobian} from './geometry.ts';
import {reconstructSH} from './reconstruct.ts';
import {assertSH9,type Patch,type SH9,type SurfaceDomain,type Vec2,type WorldTriangle} from './types.ts';

type Rect={minUV:Vec2;maxUV:Vec2};
function clip(poly:Vec2[],axis:0|1,bound:number,keepGreater:boolean):Vec2[]{
 const out:Vec2[]=[];if(!poly.length)return out;
 const inside=(p:Vec2)=>keepGreater?p[axis]>=bound:p[axis]<=bound;
 let a=poly[poly.length-1]!,ain=inside(a);
 for(const b of poly){const bin=inside(b);
  if(ain!==bin){const t=(bound-a[axis])/(b[axis]-a[axis]);out.push([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]);}
  if(bin)out.push(b);a=b;ain=bin;
 }return out;
}
function clipRect(poly:Vec2[],r:Rect):Vec2[]{
 for(const [axis,bound,greater] of [[0,r.minUV[0],true],[0,r.maxUV[0],false],[1,r.minUV[1],true],[1,r.maxUV[1],false]] as const)
  poly=clip(poly,axis,bound,greater);
 return poly;
}
function leaves(node:SurfaceDomain['quadtree']):Rect[]{
 if(!node.active)return [];
 return node.children?node.children.flatMap(leaves):[node];
}
const uvArea=(a:Vec2,b:Vec2,c:Vec2)=>Math.abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))*.5;

/** Shared domain-grid world-area integral. Missing surface cells return null;
 * uncovered surface samples throw rather than being invented or made black. */
export function createFilteredDomain(domainId:number,domain:SurfaceDomain,triangles:ReadonlyMap<number,WorldTriangle>){
 if(domain.uvTriangles.length!==domain.triangles.length*6)throw new TypeError('invalid domain UV triangles');
 const cache=new Map<string,SH9|null>(),active=leaves(domain.quadtree);
 function getFilteredCell(level:number,x:number,y:number):SH9|null {
  if(!Number.isInteger(level)||level<0||level>24||!Number.isInteger(x)||!Number.isInteger(y))throw new RangeError('invalid domain cell');
  const key=level+':'+x+':'+y;if(cache.has(key))return cache.get(key)?.slice()??null;
  const r=2**level;
  if(x<0||y<0||x>=r||y>=r){cache.set(key,null);return null;}
  const cell:Rect={minUV:[x/r,y/r],maxUV:[(x+1)/r,(y+1)/r]};
  const sum=new Float64Array(27);let area=0;
  for(const leaf of active){
   const rect:Rect={minUV:[Math.max(cell.minUV[0],leaf.minUV[0]),Math.max(cell.minUV[1],leaf.minUV[1])],
    maxUV:[Math.min(cell.maxUV[0],leaf.maxUV[0]),Math.min(cell.maxUV[1],leaf.maxUV[1])]};
   if(rect.minUV[0]>=rect.maxUV[0]||rect.minUV[1]>=rect.maxUV[1])continue;
   for(let i=0;i<domain.triangles.length;i++){
    const id=domain.triangles[i]!,tri=triangles.get(id);if(!tri)throw Error('domain references missing triangle');
    const v=domain.uvTriangles,o=i*6,a:Vec2=[v[o]!,v[o+1]!],b:Vec2=[v[o+2]!,v[o+3]!],c:Vec2=[v[o+4]!,v[o+5]!];
    const polygon=clipRect([a,b,c],rect);if(polygon.length<3)continue;
    const jacobian=worldAreaJacobian(tri,a,b,c);
    for(let j=1;j+1<polygon.length;j++){
     const p=polygon[0]!,q=polygon[j]!,s=polygon[j+1]!,weight=uvArea(p,q,s)*jacobian;
     if(weight<=1e-18)continue;
     const points:Vec2[]=[[ (4*p[0]+q[0]+s[0])/6,(4*p[1]+q[1]+s[1])/6],
      [(p[0]+4*q[0]+s[0])/6,(p[1]+4*q[1]+s[1])/6],
      [(p[0]+q[0]+4*s[0])/6,(p[1]+q[1]+4*s[1])/6]];
     for(const uv of points){const sh=reconstructSH(domain,domainId,uv);for(let k=0;k<27;k++)sum[k]!+=sh[k]!*weight/3;}
     area+=weight;
    }
   }
  }
  const result=area>0?Float32Array.from(sum,v=>v/area):null;cache.set(key,result);
  return result?.slice()??null;
 }
 return {getFilteredCell,clear(){cache.clear();}};
}
export interface MipRect {globalLevel:number;gridMinX:number;gridMinY:number;width:number;height:number;}
export function patchMipRect(patch:Patch,mip:number):MipRect{
 if(!Number.isInteger(patch.baseLevel)||patch.baseLevel<0||patch.baseLevel>24||patch.mipCount!==patch.baseLevel+1||
  !Number.isInteger(mip)||mip<0||mip>=patch.mipCount||!patch.minUV.every(Number.isFinite)||!patch.maxUV.every(Number.isFinite)||
  patch.minUV[0]<0||patch.minUV[1]<0||patch.maxUV[0]>1||patch.maxUV[1]>1||
  patch.minUV[0]>=patch.maxUV[0]||patch.minUV[1]>=patch.maxUV[1])throw new RangeError('invalid patch/mip');
 const globalLevel=patch.baseLevel-mip,r=2**globalLevel;
 const gridMinX=Math.floor(patch.minUV[0]*r),gridMinY=Math.floor(patch.minUV[1]*r);
 return {globalLevel,gridMinX,gridMinY,width:Math.max(1,Math.ceil(patch.maxUV[0]*r)-gridMinX),height:Math.max(1,Math.ceil(patch.maxUV[1]*r)-gridMinY)};
}
export function coefficientScale(samples:Iterable<SH9>):number{
 let largest=0;for(const s of samples){assertSH9(s);for(const v of s)largest=Math.max(largest,Math.abs(v));}
 return largest===0?1:2**Math.ceil(Math.log2(largest/16384));
}
/** IEEE 754 binary32 to binary16, round to nearest even. */
export function floatToHalf(value:number):number {
 if(!Number.isFinite(value))throw new RangeError('cannot encode non-finite coefficient');
 const f=new Float32Array([value]),bits=new Uint32Array(f.buffer)[0]!,sign=(bits>>>16)&0x8000;
 const exponent=(bits>>>23)&255,mantissa=bits&0x7fffff;
 if(exponent===0)return sign;
 const e=exponent-127;
 if(e>15)throw new RangeError('half coefficient overflow');
 if(e< -25)return sign;
 const round=(v:number,shift:number)=>{const base=v>>>shift,rest=v&((1<<shift)-1),half=1<<(shift-1);return base+(rest>half||(rest===half&&(base&1)!==0)?1:0);};
 if(e< -14)return sign|round(mantissa|0x800000,-e-1);
 let m=round(mantissa,13),h=e+15;if(m===1024){m=0;h++;}
 if(h>=31)throw new RangeError('half coefficient overflow');
 return sign|(h<<10)|m;
}
/** Decode a finite IEEE 754 binary16 value. */
export function halfToFloat(bits: number): number {
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) throw new RangeError('Non-finite half-float value');
  const value = exponent === 0 ? fraction * 2 ** -24 : (1024 + fraction) * 2 ** (exponent - 25);
  return bits & 0x8000 ? -value : value;
}

/** Seven layers, RGBA per texel: scalar k*3+channel maps to layer/element. */
export function encodeSH9Layers(coefficients:SH9,scale:number):Uint16Array {
 assertSH9(coefficients);if(!Number.isFinite(scale)||scale<=0)throw new RangeError('invalid coefficient scale');
 const out=new Uint16Array(28);for(let i=0;i<27;i++)out[i]=floatToHalf(coefficients[i]!/scale);
 return out;
}
