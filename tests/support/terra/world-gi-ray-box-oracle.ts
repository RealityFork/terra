/** Exact CPU diagnostic of a world-space ray against the AABB of one triangle
 * under f32 translation-only model. All arithmetic is dyadic BigInt/rational.
 * true proves a strict box miss; false means unresolved (including grazing).
 * This is not a GPU error-envelope proof or a general affine transform test. */
export function exactWorldGiTranslationRayBoxMiss(origin:readonly number[],ray:readonly number[],translation:readonly number[],
 p0:readonly number[],p1:readonly number[],p2:readonly number[],minDistance:number,maxDistance:number):boolean {
 const vectors=[origin,ray,translation,p0,p1,p2];
 if(vectors.some(v=>!Array.isArray(v)||v.length!==3||v.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x)))||
    !Number.isFinite(minDistance)||!Number.isFinite(maxDistance)||!Object.is(Math.fround(minDistance),minDistance)||
    !Object.is(Math.fround(maxDistance),maxDistance)||minDistance<0||maxDistance<=minDistance)
  throw Error('ray-box oracle requires finite f32 inputs and valid range');
 const view=new DataView(new ArrayBuffer(4));
 const integer=(x:number)=>{view.setFloat32(0,x,true);const bits=view.getUint32(0,true),exp=(bits>>>23)&255,frac=bits&0x7fffff;
  const magnitude=exp===0?BigInt(frac):(BigInt(frac|0x800000)<<BigInt(exp-1));return bits>>>31?-magnitude:magnitude;};
 type Ratio={n:bigint;d:bigint};
 const compare=(a:Ratio,b:Ratio)=>{const delta=a.n*b.d-b.n*a.d;return delta<0n?-1:delta>0n?1:0;};
 const scale=1n<<149n;
 let near:Ratio={n:integer(minDistance),d:scale},far:Ratio={n:integer(maxDistance),d:scale};
 for(let i=0;i<3;i++){
  const o=integer(origin[i]!),d=integer(ray[i]!),t=integer(translation[i]!);
  const values=[integer(p0[i]!)+t,integer(p1[i]!)+t,integer(p2[i]!)+t];
  const min=values.reduce((a,b)=>a<b?a:b),max=values.reduce((a,b)=>a>b?a:b);
  if(d===0n){if(o<min||o>max)return true;continue;}
  const a:Ratio=d>0n?{n:min-o,d}:{n:o-max,d:-d};
  const b:Ratio=d>0n?{n:max-o,d}:{n:o-min,d:-d};
  if(compare(a,near)>0)near=a;if(compare(b,far)<0)far=b;
  if(compare(near,far)>0)return true;
 }
 return false;
}
