export type vec3=Float32Array;
export type mat4=Float32Array;
export const vec3={
 fromValues:(x:number,y:number,z:number)=>new Float32Array([x,y,z]),
 create:()=>new Float32Array(3),
 set:(a:vec3,x:number,y:number,z:number)=>{a[0]=x;a[1]=y;a[2]=z;return a},
 add:(o:vec3,a:vec3,b:vec3)=>{for(let i=0;i<3;i++)o[i]=a[i]+b[i];return o},
 scaleAndAdd:(o:vec3,a:vec3,b:vec3,s:number)=>{for(let i=0;i<3;i++)o[i]=a[i]+b[i]*s;return o},
 distance:(a:vec3,b:vec3)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
};
// Four finite Float32 values per column and their total always fit in a JavaScript number.
// A non-finite element propagates through the sum, including opposite infinities.
export function hasFiniteMat4Values(matrix: Float32Array, offset = 0): boolean {
  const a = matrix[offset]! + matrix[offset + 1]! + matrix[offset + 2]! + matrix[offset + 3]!;
  const b = matrix[offset + 4]! + matrix[offset + 5]! + matrix[offset + 6]! + matrix[offset + 7]!;
  const c = matrix[offset + 8]! + matrix[offset + 9]! + matrix[offset + 10]! + matrix[offset + 11]!;
  const d = matrix[offset + 12]! + matrix[offset + 13]! + matrix[offset + 14]! + matrix[offset + 15]!;
  return Number.isFinite((a + b) + (c + d));
}

// Each accumulated sum has Float32 precision, as in the original matrix storage.
function dot4(a0: number, a1: number, a2: number, a3: number,
  b0: number, b1: number, b2: number, b3: number): number {
  let sum = Math.fround(0 + a0 * b0);
  sum = Math.fround(sum + a1 * b1);
  sum = Math.fround(sum + a2 * b2);
  return sum + a3 * b3;
}

function multiply(out: mat4, left: mat4, right: mat4): mat4 {
  if (out.length < 16) throw new RangeError('Matrix output must hold 16 values');
  const a00 = left[0]!, a01 = left[4]!, a02 = left[8]!, a03 = left[12]!;
  const a10 = left[1]!, a11 = left[5]!, a12 = left[9]!, a13 = left[13]!;
  const a20 = left[2]!, a21 = left[6]!, a22 = left[10]!, a23 = left[14]!;
  const a30 = left[3]!, a31 = left[7]!, a32 = left[11]!, a33 = left[15]!;

  // Read each column before writing it. Relative offsets give a safe direction even when two
  // SharedArrayBuffer wrappers address the same storage. Disjoint views work in either direction.
  const distance = out.byteOffset - right.byteOffset;
  const backwards = distance > 0 && distance < 16 * Float32Array.BYTES_PER_ELEMENT;
  const step = backwards ? -4 : 4;
  for (let column = backwards ? 12 : 0; column >= 0 && column < 16; column += step) {
    const b0 = right[column]!, b1 = right[column + 1]!, b2 = right[column + 2]!, b3 = right[column + 3]!;
    out[column] = dot4(a00, a01, a02, a03, b0, b1, b2, b3);
    out[column + 1] = dot4(a10, a11, a12, a13, b0, b1, b2, b3);
    out[column + 2] = dot4(a20, a21, a22, a23, b0, b1, b2, b3);
    out[column + 3] = dot4(a30, a31, a32, a33, b0, b1, b2, b3);
  }
  return out;
}

export const mat4={
 create:()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),
 perspectiveZO:(o:mat4,fov:number,aspect:number,near:number,far:number)=>{o.fill(0);const f=1/Math.tan(fov/2);o[0]=f/aspect;o[5]=f;o[10]=far/(near-far);o[11]=-1;o[14]=far*near/(near-far);return o},
 lookAt:(o:mat4,eye:vec3,center:vec3,up:number[])=>{
  let zx=eye[0]-center[0],zy=eye[1]-center[1],zz=eye[2]-center[2];let d=Math.hypot(zx,zy,zz);zx/=d;zy/=d;zz/=d;
  let xx=up[1]*zz-up[2]*zy,xy=up[2]*zx-up[0]*zz,xz=up[0]*zy-up[1]*zx;d=Math.hypot(xx,xy,xz);xx/=d;xy/=d;xz/=d;
  const yx=zy*xz-zz*xy,yy=zz*xx-zx*xz,yz=zx*xy-zy*xx;
  o.set([xx,yx,zx,0,xy,yy,zy,0,xz,yz,zz,0,-(xx*eye[0]+xy*eye[1]+xz*eye[2]),-(yx*eye[0]+yy*eye[1]+yz*eye[2]),-(zx*eye[0]+zy*eye[1]+zz*eye[2]),1]);return o;
 },
 multiply
};
