/**
 * Camera data needed by the experimental screen-first path. This is an internal
 * admission seam, not a public renderer API. All matrices are column-major.
 */
export interface ScreenDiffuseFrame {
 readonly width:number; readonly height:number;
 readonly view:ArrayLike<number>; readonly inverseView:ArrayLike<number>;
 readonly projection:ArrayLike<number>; readonly inverseProjection:ArrayLike<number>;
 readonly viewProjection:ArrayLike<number>;
}
function copy(value:ArrayLike<number>):Float32Array {
 if(!value||value.length!==16)throw new RangeError('screen camera matrix must contain 16 values');
 const result=new Float32Array(16);
 for(let i=0;i<16;i++){
  const n=value[i];
  if(typeof n!=='number'||!Number.isFinite(n)||!Number.isFinite(Math.fround(n))||Math.abs(n)>=1e10)
   throw new RangeError('invalid screen camera matrix');
  result[i]=n;
 }
 return result;
}
function product(a:Float32Array,b:Float32Array):number[] {
 return Array.from({length:16},(_,i)=>{
  const row=i%4,col=Math.floor(i/4);
  let n=0;for(let k=0;k<4;k++)n+=a[k*4+row]!*b[col*4+k]!;
  return n;
 });
}
function close(a:ArrayLike<number>,b:ArrayLike<number>):boolean {
 for(let i=0;i<16;i++)if(Math.abs(a[i]!-b[i]!)>1e-4*Math.max(1,Math.abs(b[i]!)))return false;
 return true;
}
const IDENTITY=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
/** Copies matrices before checking inverses, rigid view and the VP relationship. */
export function snapshotScreenDiffuseFrame(frame:ScreenDiffuseFrame) {
 if(!frame||!Number.isSafeInteger(frame.width)||!Number.isSafeInteger(frame.height)||
    frame.width<1||frame.height<1||frame.width*frame.height>4_194_304)throw new RangeError('invalid screen viewport');
 const view=copy(frame.view),inverseView=copy(frame.inverseView),projection=copy(frame.projection),
  inverseProjection=copy(frame.inverseProjection),viewProjection=copy(frame.viewProjection);
 if(!close(product(view,inverseView),IDENTITY)||!close(product(inverseView,view),IDENTITY)||
    !close(product(projection,inverseProjection),IDENTITY)||!close(product(inverseProjection,projection),IDENTITY)||
    !close(product(projection,view),viewProjection))throw new RangeError('screen camera matrices disagree');
 if(Math.abs(view[3]!)>1e-5||Math.abs(view[7]!)>1e-5||Math.abs(view[11]!)>1e-5||Math.abs(view[15]!-1)>1e-5)
  throw new RangeError('screen view must be affine');
 for(let i=0;i<3;i++)for(let j=0;j<3;j++){
  let dot=0;for(let k=0;k<3;k++)dot+=view[i*4+k]!*view[j*4+k]!;
  if(Math.abs(dot-(i===j?1:0))>1e-4)throw new RangeError('screen view must be rigid');
 }
 return {width:frame.width,height:frame.height,view,inverseView,projection,inverseProjection,viewProjection};
}
