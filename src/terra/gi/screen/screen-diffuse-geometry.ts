import type {StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';

/** Nonuniform scale and shear can amplify local normal mismatch. */
export function validateScreenDiffuseUniformModel(model:ArrayLike<number>):void {
 if(!model||model.length!==16||Array.from(model).some(v=>!Number.isFinite(v)||Math.abs(v)>=1e4)||
    Math.abs(model[3]!)>1e-6||Math.abs(model[7]!)>1e-6||Math.abs(model[11]!)>1e-6||Math.abs(model[15]!-1)>1e-6)
  throw new RangeError('screen GI model unsupported');
 const cols=[0,1,2].map(i=>[model[4*i]!,model[4*i+1]!,model[4*i+2]!]);
 const dot=(a:number[],b:number[])=>a[0]!*b[0]!+a[1]!*b[1]!+a[2]!*b[2]!;
 const scale=dot(cols[0]!,cols[0]!);
 if(!(scale>1e-8)||scale>1e8)throw new RangeError('screen GI model scale unsupported');
 for(let i=0;i<3;i++)for(let j=0;j<3;j++){
  if(Math.abs(dot(cols[i]!,cols[j]!)-(i===j?scale:0))>scale*1e-5)
   throw new RangeError('screen GI requires uniform orthogonal model');
 }
}

/**
 * Narrow parity gate for world-BVH geometric normals versus the interpolated
 * prepass normals. Validates every indexed triangle before any GPU dispatch.
 * This does not validate materials, transforms, coverage or scene revisions.
 */
export function validateScreenDiffuseFlatNormals(primitives:readonly StaticPrimitive[]):void {
 let triangles=0;
 if(!Array.isArray(primitives)||!primitives.length)throw new RangeError('screen GI geometry unavailable');
 for(const primitive of primitives) {
  const {positions,normals,indices}=primitive;
  if(!(positions instanceof Float32Array)||!(normals instanceof Float32Array)||!(indices instanceof Uint32Array)||
     !positions.length||positions.length%3||normals.length!==positions.length||!indices.length||indices.length%3||
     (triangles+=indices.length/3)>128)throw new RangeError('screen GI geometry unsupported');
  for(let i=0;i<indices.length;i+=3){
   const ids=[indices[i]!,indices[i+1]!,indices[i+2]!];
   if(ids.some(id=>id>=positions.length/3))throw new RangeError('screen GI index invalid');
   const p=ids.map(id=>[positions[id*3]!,positions[id*3+1]!,positions[id*3+2]!]);
   if(p.some(v=>v.some(n=>!Number.isFinite(n)||Math.abs(n)>=1e4)))throw new RangeError('screen GI position invalid');
   const a=p[0]!,b=p[1]!,c=p[2]!;
   const ab=[b[0]!-a[0]!,b[1]!-a[1]!,b[2]!-a[2]!],ac=[c[0]!-a[0]!,c[1]!-a[1]!,c[2]!-a[2]!];
   const n=[ab[1]!*ac[2]!-ab[2]!*ac[1]!,ab[2]!*ac[0]!-ab[0]!*ac[2]!,ab[0]!*ac[1]!-ab[1]!*ac[0]!];
   const len=Math.hypot(...n);
   if(!Number.isFinite(len)||len<1e-8)throw new RangeError('screen GI degenerate triangle');
   for(const id of ids){
    const v=[normals[id*3]!,normals[id*3+1]!,normals[id*3+2]!],vlen=Math.hypot(...v);
    if(!v.every(Number.isFinite)||!(vlen>1e-8)||Math.abs(vlen-1)>1e-4||
       (n[0]!*v[0]!+n[1]!*v[1]!+n[2]!*v[2]!)/(len*vlen)<.999999)
     throw new RangeError('screen GI requires flat geometric normals');
   }
  }
 }
}
