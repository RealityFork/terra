/** Exact diagnostic reference for translation-only instances and a world ray
 * whose component is exactly f32 zero. This does not prove GPU arithmetic or
 * general affine transforms; false means unresolved, not an intersection. */
export function exactWorldGiTranslationAxisMiss(origin:readonly number[],ray:readonly number[],translation:readonly number[],
 p0:readonly number[],p1:readonly number[],p2:readonly number[]):boolean {
 const vectors=[origin,ray,translation,p0,p1,p2];
 if(vectors.some(v=>!Array.isArray(v)||v.length!==3||v.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x))))
  throw Error('axis oracle requires finite f32 vectors');
 const view=new DataView(new ArrayBuffer(4));
 const integer=(x:number)=>{view.setFloat32(0,x,true);const bits=view.getUint32(0,true),exp=(bits>>>23)&255,frac=bits&0x7fffff;
  const magnitude=exp===0?BigInt(frac):(BigInt(frac|0x800000)<<BigInt(exp-1));return bits>>>31?-magnitude:magnitude;};
 for(let axis=0;axis<3;axis++){
  if(ray[axis]!==0)continue;
  const o=integer(origin[axis]!),t=integer(translation[axis]!);
  const vertices=[integer(p0[axis]!)+t,integer(p1[axis]!)+t,integer(p2[axis]!)+t];
  const min=vertices.reduce((a,b)=>a<b?a:b),max=vertices.reduce((a,b)=>a>b?a:b);
  if(o<min||o>max)return true;
 }
 return false;
}
