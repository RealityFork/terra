/** Exact CPU diagnostic: a world ray with exactly one nonzero f32 direction
 * projects to a point in the other two axes. Strict mixed edge signs prove
 * that point lies outside the f32-affine triangle projection, even if it is
 * degenerate. False means unresolved; this is not a GPU error-bound proof. */
export function exactWorldGiAffineProjectedMiss(origin:readonly number[],ray:readonly number[],model:readonly number[],
 p0:readonly number[],p1:readonly number[],p2:readonly number[]):boolean {
 const vectors=[origin,ray,p0,p1,p2];
 if(vectors.some(v=>!Array.isArray(v)||v.length!==3||v.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x)))||
    !Array.isArray(model)||model.length!==16||model.some(x=>!Number.isFinite(x)||!Object.is(Math.fround(x),x))||
    model[3]!==0||model[7]!==0||model[11]!==0||model[15]!==1)throw Error('projection oracle requires finite f32 affine inputs');
 const axes=[0,1,2].filter(i=>ray[i]===0);if(axes.length<2)return false;
 const [u,v]=axes,view=new DataView(new ArrayBuffer(4));
 const integer=(x:number)=>{view.setFloat32(0,x,true);const bits=view.getUint32(0,true),exp=(bits>>>23)&255,frac=bits&0x7fffff;
  const magnitude=exp===0?BigInt(frac):(BigInt(frac|0x800000)<<BigInt(exp-1));return bits>>>31?-magnitude:magnitude;};
 const scale=1n<<149n;
 const coordinate=(p:readonly number[],axis:number)=>integer(model[axis]!)*integer(p[0]!)+integer(model[4+axis]!)*integer(p[1]!)+
  integer(model[8+axis]!)*integer(p[2]!)+integer(model[12+axis]!)*scale;
 const points=[p0,p1,p2].map(p=>[coordinate(p,u!),coordinate(p,v!)]),a=integer(origin[u!]!)*scale,b=integer(origin[v!]!)*scale;
 const signs=points.map((p,i)=>{const next=points[(i+1)%3]!;return (next[0]!-p[0]!)*(b-p[1]!)-(next[1]!-p[1]!)*(a-p[0]!);});
 return signs.some(x=>x<0n)&&signs.some(x=>x>0n);
}
