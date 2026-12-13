import { mat4 } from '../engine-lab.ts';
import { invertWebGpuViewProjection } from '@realityfork/terra/render';
import type { V3 } from '../common.ts';

const plans: readonly V3[] = [[53,15,43],[22,14,65],[40,19,-52]];
const targetHeight=11.6;
export function createShipCamera(canvas: HTMLCanvasElement, signal: AbortSignal, onOrbit: () => void) {
  const offsets=[...plans[0]!] as [number,number,number];
  let plan: number | undefined;
  let dragged: {id:number;x:number;y:number} | undefined;
  canvas.addEventListener('pointerdown',event=>{
    if(event.button!==0)return;
    plan=undefined; onOrbit();
    dragged={id:event.pointerId,x:event.clientX,y:event.clientY};
    canvas.setPointerCapture(event.pointerId);
  },{signal});
  canvas.addEventListener('lostpointercapture',()=>{dragged=undefined;},{signal});
  canvas.addEventListener('pointermove',event=>{
    if(!dragged||event.pointerId!==dragged.id)return;
    const y=offsets[1]-targetHeight;
    const radius=Math.hypot(offsets[0],y,offsets[2]);
    const yaw=Math.atan2(offsets[0],offsets[2])-(event.clientX-dragged.x)*.006;
    const pitch=Math.max(-.10,Math.min(1.18,Math.asin(y/radius)+(event.clientY-dragged.y)*.006));
    offsets[0]=radius*Math.cos(pitch)*Math.sin(yaw);
    offsets[1]=targetHeight+radius*Math.sin(pitch);
    offsets[2]=radius*Math.cos(pitch)*Math.cos(yaw);
    dragged.x=event.clientX; dragged.y=event.clientY;
  },{signal});
  canvas.addEventListener('wheel',event=>{
    event.preventDefault();plan=undefined;onOrbit();
    const radius=Math.hypot(offsets[0],offsets[1]-targetHeight,offsets[2]);
    const newRadius=Math.max(41,Math.min(137,radius*Math.exp(Math.sign(event.deltaY)*.105)));
    const k=newRadius/radius;
    offsets[0]*=k;
    offsets[1]=targetHeight+(offsets[1]-targetHeight)*k;
    offsets[2]*=k;
  },{signal,passive:false});

  const lookAt = (eye: V3, target: V3, up: V3) =>
    mat4.lookAt(mat4.create(),new Float32Array(eye),new Float32Array(target),[...up]);
  return {
    setPlan(index: number){if(plans[index])plan=index;},
    frame(z: number, dt: number, aspect: number) {
      const narrow=aspect<.9;
      if(plan!==undefined) {
        const fixed=plans[plan]!;
        const ease=1-Math.exp(-dt*3.7);
        for(let i=0;i<3;i++)offsets[i]=offsets[i]!+(fixed[i]!-offsets[i]!)*ease;
      }
      const scale=narrow?1.41:1;
      const eye: V3=[offsets[0]*scale,Math.max(6.2,targetHeight+(offsets[1]-targetHeight)*scale),z+offsets[2]*scale];
      const target: V3=[0,targetHeight,z];
      const fov=(narrow?58:44)*Math.PI/180;
      const projection=mat4.perspectiveZO(mat4.create(),fov,aspect,.3,9000);
      // Match the original camera's -3.6 mm film shift at desktop aspect ratios.
      projection[8]=narrow?0:-3.6/(35*Math.tan(fov/2)*aspect);
      const view=lookAt(eye,target,[0,1,0]);
      const mirroredEye: V3=[eye[0],-eye[1],eye[2]];
      const mirroredView=lookAt(mirroredEye,[0,-targetHeight,z],[0,-1,0]);
      const mirrorProjection=new Float32Array(projection);
      // WebGPU depth starts at zero. Replace its near plane with the sea plane.
      const plane=[mirroredView[4]!,mirroredView[5]!,mirroredView[6]!,mirroredEye[1]+.12];
      const q=invertWebGpuViewProjection(projection);
      const farCorner=[Math.sign(plane[0]!),Math.sign(plane[1]!),1,1];
      const dot=plane.reduce((sum,value,r)=>sum+value*(q[r]!*farCorner[0]!+q[4+r]!*farCorner[1]!+q[8+r]!*farCorner[2]!+q[12+r]!),0);
      if(dot>1e-6)for(let i=0;i<4;i++)mirrorProjection[i*4+2]=plane[i]!/dot;
      return {
        view, projection, eye, clip:mat4.multiply(mat4.create(),projection,view),
        mirror:{eye:mirroredEye,clip:mat4.multiply(mat4.create(),mirrorProjection,mirroredView),
          skyClip:mat4.multiply(mat4.create(),projection,mirroredView)},
      };
    },
  };
}
