import { mat4 } from '../engine-lab.ts';
import { invertWebGpuViewProjection } from '@realityfork/terra/render';
import type { V3 } from '../common.ts';

// Horizontal offset from the ship, lens height, look-at height and film shift.
const shots = [
  { x:53, z:43, height:15, target:11.6, shift:-.14 },
  { x:22, z:65, height:14, target:11.6, shift:-.14 },
  { x:40, z:-52, height:19, target:11.6, shift:-.14 },
  { x:54, z:43, height:1.88, target:8.1, shift:.14 },
] as const;
const waterline=3;
const initial=shots[waterline];
const clamp=(v:number,lo:number,hi:number)=>Math.max(lo,Math.min(hi,v));

export function createShipCamera(canvas: HTMLCanvasElement, signal: AbortSignal, onOrbit: () => void) {
  let yaw=Math.atan2(initial.x,initial.z), distance=Math.hypot(initial.x,initial.z);
  let height:number=initial.height, targetY:number=initial.target, shift:number=initial.shift;
  let plan: number | undefined=waterline;
  let bob:number | undefined;
  let dragged: {id:number;x:number;y:number} | undefined;
  function orbit(){
    if(plan!==undefined){plan=undefined;onOrbit();}
  }
  canvas.addEventListener('pointerdown',event=>{
    if(event.button!==0)return;
    dragged={id:event.pointerId,x:event.clientX,y:event.clientY};
    canvas.setPointerCapture(event.pointerId);
  },{signal});
  canvas.addEventListener('lostpointercapture',()=>{dragged=undefined;},{signal});
  function move(radius:number,pitch:number){
    distance=radius*Math.cos(pitch);
    height=Math.max(1.45,targetY+radius*Math.sin(pitch));
  }
  canvas.addEventListener('pointermove',event=>{
    if(!dragged||event.pointerId!==dragged.id)return;
    orbit();
    yaw-=(event.clientX-dragged.x)*.006;
    const pitch=Math.atan2(height-targetY,distance)+(event.clientY-dragged.y)*.006;
    move(Math.hypot(distance,height-targetY),clamp(pitch,-.22,1.18));
    dragged.x=event.clientX; dragged.y=event.clientY;
  },{signal});
  canvas.addEventListener('wheel',event=>{
    event.preventDefault();orbit();
    const radius=Math.hypot(distance,height-targetY)*Math.exp(Math.sign(event.deltaY)*.105);
    move(clamp(radius,41,137),Math.atan2(height-targetY,distance));
  },{signal,passive:false});

  const lookAt = (eye: V3, target: V3, up: V3) =>
    mat4.lookAt(mat4.create(),new Float32Array(eye),new Float32Array(target),[...up]);
  return {
    setPlan(index: number){if(shots[index])plan=index;},
    frame(z:number, dt:number, aspect:number, time:number, heightAt:(x:number,z:number)=>number, reduced:boolean) {
      // Travel on an arc so the Bow to Stern transition cannot cross the rigging.
      if(plan!==undefined) {
        const shot=shots[plan]!;
        const ease=reduced?1:1-Math.exp(-dt*3.7);
        const delta=Math.atan2(shot.x,shot.z)-yaw;
        yaw+=Math.atan2(Math.sin(delta),Math.cos(delta))*ease;
        distance+=(Math.hypot(shot.x,shot.z)-distance)*ease;
        height+=(shot.height-height)*ease;
        targetY+=(shot.target-targetY)*ease;
        shift+=(shot.shift-shift)*ease;
      }
      const portrait=clamp((1.12-aspect)/.63,0,1);
      const low=clamp((6-height)/4,0,1);
      // Keep the low sun within the narrower horizontal field on phones.
      const sway=low*((reduced ? 0 : .033*Math.sin(time*.32)+.011*Math.sin(time*.83))-.143*portrait);
      const range=distance*(1+.40*portrait);
      const x=Math.sin(yaw+sway)*range, eyeZ=z+Math.cos(yaw+sway)*range;
      // Ride the same displaced surface as the hull. Filter across a small
      // footprint and keep clearance over an approaching crest in rough seas.
      const surface=low>0 ? heightAt(x,eyeZ) : 0;
      const mean=low>0 ? (surface*2+heightAt(x+1.6,eyeZ)+heightAt(x-1.6,eyeZ)
        +heightAt(x,eyeZ+1.6)+heightAt(x,eyeZ-1.6))/6 : 0;
      bob=bob===undefined||reduced ? mean : bob+(mean-bob)*(1-Math.exp(-dt*4));
      const eye:V3=[x,Math.max(.7,surface+.92,height+low*bob),eyeZ];
      const target: V3=[0,targetY,z];
      const fov=(44+14*portrait)*Math.PI/180;
      const projection=mat4.perspectiveZO(mat4.create(),fov,aspect,.25,9000);
      projection[8]=shift*(1-.79*portrait);
      const view=lookAt(eye,target,[0,1,0]);
      const mirroredEye: V3=[eye[0],-eye[1],eye[2]];
      const mirroredView=lookAt(mirroredEye,[0,-targetY,z],[0,-1,0]);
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
