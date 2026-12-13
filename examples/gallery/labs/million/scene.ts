import {mat4,vec3} from '../engine-lab.ts';

export const SIDE=100, CHUNK_SIDE=10, CHUNKS_PER_AXIS=SIDE/CHUNK_SIDE;
export const INSTANCES_PER_CHUNK=CHUNK_SIDE**3, TOTAL=SIDE**3;
export const SPACING=6, FAR=100, NEAR=.2, FOV=Math.PI/3, BENCH_SECONDS=30;
export type Chunk={id:number; center:[number,number,number]; radius:number; matrices:Float32Array<ArrayBuffer>};
export type MeshData={positions:Float32Array; normals:Float32Array; indices:Uint16Array; triangles:number};

function curve(t:number):[number,number,number]{
 const r=(2+.55*Math.cos(3*t))*.65;
 return [r*Math.cos(2*t),.55*.65*Math.sin(3*t),r*Math.sin(2*t)];
}
function norm(x:number,y:number,z:number):[number,number,number]{
 const d=Math.hypot(x,y,z)||1;return [x/d,y/d,z/d];
}
// A fluted, intertwined sculpture: the ridges are actual geometry.
function sculptedPoint(t:number,angle:number):[number,number,number]{
 const p=curve(t),q=curve(t+.001),tangent=norm(q[0]-p[0],q[1]-p[1],q[2]-p[2]);
 const a=norm(-tangent[2],0,tangent[0]);
 const b=norm(tangent[1]*a[2]-tangent[2]*a[1],tangent[2]*a[0]-tangent[0]*a[2],tangent[0]*a[1]-tangent[1]*a[0]);
 const c=Math.cos(angle),s=Math.sin(angle);
 const radius=.24*(1+.22*Math.cos(11*t+5*angle)+.12*Math.cos(22*t-3*angle)+.055*Math.cos(33*t+11*angle));
 return [p[0]+radius*(a[0]*c+b[0]*s),p[1]+radius*(a[1]*c+b[1]*s),p[2]+radius*(a[2]*c+b[2]*s)];
}
export function makeMesh(rings=288,sides=64):MeshData{
 const positions=new Float32Array(rings*sides*3),normals=new Float32Array(rings*sides*3);
 const indices=new Uint16Array(rings*sides*6);
 for(let i=0;i<rings;i++){
  const t=i*Math.PI*2/rings;
  for(let j=0;j<sides;j++){
   const angle=j*Math.PI*2/sides,point=sculptedPoint(t,angle),along=sculptedPoint(t+.0001,angle),around=sculptedPoint(t,angle+.0001);
   const x=along[0]-point[0],y=along[1]-point[1],z=along[2]-point[2];
   const ax=around[0]-point[0],ay=around[1]-point[1],az=around[2]-point[2];
   let n=norm(y*az-z*ay,z*ax-x*az,x*ay-y*ax);
   const center=curve(t);if(n[0]*(point[0]-center[0])+n[1]*(point[1]-center[1])+n[2]*(point[2]-center[2])<0)n=n.map(v=>-v) as [number,number,number];
   const offset=(i*sides+j)*3;normals.set(n,offset);positions.set(point,offset);
   const next=((i+1)%rings)*sides+j,across=i*sides+(j+1)%sides,diag=((i+1)%rings)*sides+(j+1)%sides,k=(i*sides+j)*6;
   indices.set([i*sides+j,across,next,across,diag,next],k);
  }
 }
 return {positions,normals,indices,triangles:indices.length/3};
}
function hash(n:number):number{
 n=Math.imul(n^(n>>>16),0x45d9f3b);n=Math.imul(n^(n>>>16),0x45d9f3b);return ((n^(n>>>16))>>>0)/4294967296;
}
export function makeChunk(id:number):Chunk{
 if(!Number.isInteger(id)||id<0||id>=CHUNKS_PER_AXIS**3)throw Error('Invalid chunk id');
 const cx=id%CHUNKS_PER_AXIS,cy=Math.floor(id/CHUNKS_PER_AXIS)%CHUNKS_PER_AXIS,cz=Math.floor(id/(CHUNKS_PER_AXIS**2));
 const matrices=new Float32Array(INSTANCES_PER_CHUNK*16);
 let i=0;
 for(let z=0;z<CHUNK_SIDE;z++)for(let y=0;y<CHUNK_SIDE;y++)for(let x=0;x<CHUNK_SIDE;x++){
  const gx=cx*CHUNK_SIDE+x,gy=cy*CHUNK_SIDE+y,gz=cz*CHUNK_SIDE+z;
  const seed=gx+SIDE*(gy+SIDE*gz),a=hash(seed)*Math.PI*2,scale=.7+hash(seed+1234567)*.35;
  const jitter=(k:number)=>(hash(seed+k)-.5)*1.25;
  const px=(gx-(SIDE-1)/2)*SPACING+jitter(21),py=(gy-(SIDE-1)/2)*SPACING+jitter(37),pz=(gz-(SIDE-1)/2)*SPACING+jitter(63);
  const c=Math.cos(a)*scale,s=Math.sin(a)*scale,o=i++*16;
  matrices.set([c,0,s,0,0,scale,0,0,-s,0,c,0,px,py,pz,1],o);
 }
 const coord=(c:number)=>(c*CHUNK_SIDE+(CHUNK_SIDE-1)/2-(SIDE-1)/2)*SPACING;
 return {id,center:[coord(cx),coord(cy),coord(cz)],radius:Math.sqrt(3)*((CHUNK_SIDE-1)*SPACING/2+.625)+2.5,matrices};
}
export function cameraAt(seconds:number){
 const t=(seconds%BENCH_SECONDS)/BENCH_SECONDS,z=260-520*t;
 const eye=vec3.fromValues(5*Math.sin(t*Math.PI*4),4*Math.sin(t*Math.PI*2+.7),z);
 const target=vec3.fromValues(eye[0]+3*Math.sin(t*Math.PI*4+.5),eye[1]+2*Math.sin(t*Math.PI*3),z-18);
 const forward=vec3.fromValues(target[0]-eye[0],target[1]-eye[1],target[2]-eye[2]);
 const l=Math.hypot(...forward);for(let i=0;i<3;i++)forward[i]/=l;
 return {eye,target,forward};
}
export function viewProjection(eye:Float32Array,target:Float32Array,aspect:number):Float32Array {
 const proj=mat4.create(),view=mat4.create(),vp=mat4.create();
 mat4.perspectiveZO(proj,FOV,aspect,NEAR,FAR);mat4.lookAt(view,eye,target,[0,1,0]);mat4.multiply(vp,proj,view);
 return vp;
}
export function frustumPlanes(eye:Float32Array,target:Float32Array,aspect:number):number[][]{
 const vp=viewProjection(eye,target,aspect);
 const r=(n:number)=>[vp[n],vp[n+4],vp[n+8],vp[n+12]];
 const a=r(0),b=r(1),c=r(2),d=r(3),add=(x:number[],y:number[],s=1)=>x.map((v,i)=>v+s*y[i]);
 return [add(d,a),add(d,a,-1),add(d,b),add(d,b,-1),c,add(d,c,-1)].map(p=>{const n=Math.hypot(p[0],p[1],p[2]);return p.map(x=>x/n);});
}
export function visibleChunks(chunks:Chunk[],eye:Float32Array,target:Float32Array,aspect:number):number[]{
 const planes=frustumPlanes(eye,target,aspect);
 const out:number[]=[];
 for(const ch of chunks){if(planes.every(p=>p[0]*ch.center[0]+p[1]*ch.center[1]+p[2]*ch.center[2]+p[3]>=-ch.radius))out.push(ch.id);}
 return out;
}
