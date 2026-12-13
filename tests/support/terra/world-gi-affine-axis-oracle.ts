/** Exact dyadic oracle for strict world-axis separation of a f32 ray and
 * f32 affine triangle. A false result means unresolved, not a hit. No GPU
 * rounding or BVH bounds are assumed or verified here. */
export function exactWorldGiAffineAxisMiss(origin:readonly number[],ray:readonly number[],model:readonly number[],
 p0:readonly number[],p1:readonly number[],p2:readonly number[]):boolean {
 const vectors=[origin,ray,p0,p1,p2];
 if(vectors.some(v=>!Array.isArray(v)||v.length!==3||v.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x)))||
    !Array.isArray(model)||model.length!==16||model.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x))||
    model[3]!==0||model[7]!==0||model[11]!==0||model[15]!==1)throw Error('affine axis oracle requires finite f32 affine inputs');
 const view=new DataView(new ArrayBuffer(4));
 const integer=(x:number)=>{view.setFloat32(0,x,true);const bits=view.getUint32(0,true),exp=(bits>>>23)&255,frac=bits&0x7fffff;
  const magnitude=exp===0?BigInt(frac):(BigInt(frac|0x800000)<<BigInt(exp-1));return bits>>>31?-magnitude:magnitude;};
 const scale=1n<<149n,vertices=[p0,p1,p2];
 for(let axis=0;axis<3;axis++){
  if(ray[axis]!==0)continue;
  const o=integer(origin[axis]!)*scale;
  const coords=vertices.map(p=>integer(model[axis]!)*integer(p[0]!)+integer(model[4+axis]!)*integer(p[1]!)+
   integer(model[8+axis]!)*integer(p[2]!)+integer(model[12+axis]!)*scale);
  const min=coords.reduce((a,b)=>a<b?a:b),max=coords.reduce((a,b)=>a>b?a:b);
  if(o<min||o>max)return true;
 }
 return false;
}
