/** Diagnostic CPU predicate over the exact values represented by f32 inputs.
 * It does not model GPU transform rounding, WGSL reassociation/FTZ, triangle
 * coverage or scene traversal. Capture the actual local ray and vertices first. */
export function exactWorldGiDeterminantSign(p0:readonly number[],p1:readonly number[],p2:readonly number[],ray:readonly number[]): -1|0|1 {
 const values=[p0,p1,p2,ray];
 if(values.some(v=>!Array.isArray(v)||v.length!==3||v.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x))))
  throw Error('determinant oracle requires finite f32 vectors');
 const bytes=new ArrayBuffer(4),view=new DataView(bytes);
 // Every finite f32 is an integer multiple of 2^-149. Keep the common scale;
 // the triple product is then exact up to the positive common factor 2^-447.
 const integer=(x:number)=>{
  view.setFloat32(0,x,true);const bits=view.getUint32(0,true),exp=(bits>>>23)&255,frac=bits&0x7fffff;
  const magnitude=exp===0?BigInt(frac):(BigInt(frac|0x800000)<<BigInt(exp-1));
  return (bits>>>31)?-magnitude:magnitude;
 };
 const a=p0.map(integer),b=p1.map(integer),c=p2.map(integer),d=ray.map(integer);
 const e1=b.map((x,i)=>x-a[i]!),e2=c.map((x,i)=>x-a[i]!);
 const determinant=e1[0]!*(d[1]!*e2[2]!-d[2]!*e2[1]!)
  +e1[1]!*(d[2]!*e2[0]!-d[0]!*e2[2]!)
  +e1[2]!*(d[0]!*e2[1]!-d[1]!*e2[0]!);
 return determinant<0n?-1:determinant>0n?1:0;
}
