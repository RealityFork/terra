import {
  createCursorWorldRay, createTerraGpuCrowd, invertWebGpuViewProjection, TERRA_CROWD_INSTANCE_FLOATS as stride,
} from '@realityfork/terra/render';
import { createTerraSceneInstancePresentation, type RenderHandle } from '@realityfork/terra';
import { addAssets, camera as makeCamera, canvasPixels, frame, renderer, transform, type V3 } from '../common.ts';
import { arenaParts, cartParts, crateParts, markerParts, ridge } from './arena.ts';
import { exhibitBytes as loadGateAsset } from '../exhibit.ts';
import { createEffects } from './effects.ts';
import { enemyCapacity } from './layout.ts';
import { bodyY, speed } from './physics.ts';
import { Enemy, Obstacle, Position, type GateSession } from './simulation.ts';

const background: V3 = [.027,.045,.062];
const sun = { direction: [-.49,.72,.48], radiance:[3.15,2.48,1.93], coverage:{center:[0,1,0],radius:25} } as const;
const fill = { kind:'directional', light:{directionToLight:[.40,.57,-.68],irradiance:[.37,.62,1.05]} } as const;
const torch = (x: number) => ({
  kind:'point', light:{position:[x,1.80,-11.35],intensity:[4.2,1.82,.52],range:4.4},
} as const);
const lights = [fill,torch(-3.04),torch(3.04)] as const;
type Pose = ReturnType<typeof makeCamera>;
interface Placement { x: number; z: number; lift: number; yaw: number }
interface PlacedProp extends Placement { handle: RenderHandle }
const zero: V3 = [0,0,0];

export async function createPresentation(canvas: HTMLCanvasElement) {
  const [landscape, runner, lod, shieldbearer, rocks] = await Promise.all([
    arenaParts(),loadGateAsset('crowd/runner.glb'),loadGateAsset('crowd/runner.indices'),
    loadGateAsset('crowd/shieldbearer.glb'),loadGateAsset('rock_moss_set_01.glb'),
  ]);
  const render = await renderer(canvas, {
    mixedScene:{ drawCapacity:980, instancing:true, gpuFrustumCulling:true },
    directionalShadow:{mapSize:1536,comparisonFilter:'linear'},
    hdrBloom:{ threshold:1.14,knee:.48,radius:5,intensity:.21 },
  });
  const disposePartial: (()=>void|Promise<void>)[] = [() => render.dispose()];
  try {
    const crowd = await createTerraGpuCrowd(render.device, [
      { glb:runner, distantIndices:new Uint32Array(lod), capacity:enemyCapacity },
      { glb:shieldbearer, capacity:1 },
    ]);
    disposePartial.push(()=>crowd.dispose());
    const effects = createEffects(render.device);
    disposePartial.push(()=>effects.dispose());
    const [assets,stoneAsset]=await Promise.all([
      addAssets(render,[landscape,cartParts(),crateParts(),markerParts()]),
      render.loadSceneAsset('ridge',{kind:'glb',bytes:rocks}),
    ]);
    const [arenaAsset,cartAsset,crateAsset,markerAsset]=assets;
    const instances=createTerraSceneInstancePresentation(render);
    instances.create('gatehouse',{asset:arenaAsset!,worldMatrix:transform(zero)});
    const marker=instances.create('aim-marker',{asset:markerAsset!,worldMatrix:transform(zero)});
    ridge.forEach(({position,scale,yaw},id)=>instances.create('ridge-'+id,{
      asset:stoneAsset,worldMatrix:transform(position,scale,yaw),
    }));
    instances.flush();
    let lastMarker: Placement | undefined;
    const enemies = new Float32Array(enemyCapacity*stride);
    const guard = new Float32Array(stride);
    const placements = new Map<number,PlacedProp>();
    let view = makeCamera([4.8,24.3,31.6],[0,0,1.2],1.7,.90,190);
    let aimInverse = invertWebGpuViewProjection(view.clip);
    let resizing: Promise<void> | undefined, ready = false, disposed = false;
    function updateCamera(session: GateSession, seconds: number) {
      const aspect=canvas.width/canvas.height;
      const wide=Math.max(1,.94/aspect);
      const sway=session.shake*Math.sin(seconds*72);
      const focusX=session.player.x*.18, focusZ=session.player.z*.12+1.4;
      const eye: V3=[focusX+3.9+sway,24.3*wide,focusZ+30.8*wide];
      view=makeCamera(eye,[focusX,0,focusZ],aspect,.92,180);
      aimInverse=invertWebGpuViewProjection(view.clip);
    }

    function packCrowd(session: GateSession) {
      const { world }=session;
      const focal=view.projection[5]! * canvas.height/2;
      let near=0,far=0;
      for(const entity of world.query(Enemy, Position)) {
        const e=world.get(entity,Enemy)!, b=world.get(entity,Position)!;
        const size=e.scale;
        const dist=Math.hypot(b.x-view.eye[0],bodyY(b)-view.eye[1],b.z-view.eye[2]);
        const detail=size*focal/Math.max(1,dist)>24;
        const offset=(detail ? near++ : enemyCapacity-1-far++)*stride;
        enemies[offset]=b.x; enemies[offset+1]=bodyY(b); enemies[offset+2]=b.z;
        enemies[offset+3]=b.yaw; enemies[offset+4]=size; enemies[offset+5]=e.phase;
        enemies[offset+6]=e.dead>0 ? 1 : speed(b)<.75 ? .8 : 0;
        enemies[offset+7]=e.dead>0 ? -.57+e.dead*.3 : 0;
        enemies[offset+8]=.92+e.tint*.07; enemies[offset+9]=.36+e.tint*.14; enemies[offset+10]=.15+e.tint*.14;
        enemies[offset+11]=0;
      }
      enemies.copyWithin(near*stride,(enemyCapacity-far)*stride);
      const p=session.player;
      guard[0]=p.x; guard[1]=bodyY(p)+.021; guard[2]=p.z; guard[3]=p.yaw; guard[4]=1.53;
      guard[6]=session.charging ? .42 : Math.max(0,1-speed(p)/2.5);
      guard[7]=session.charging ? .30 : 0; guard[8]=.09; guard[9]=.84; guard[10]=1;
      guard[11]=0;
      crowd.updateGroup(0,enemies,near,far);
      crowd.updateGroup(1,guard,1,0);
      crowd.setTime(session.stats.time);
    }

    function placeProps(session: GateSession) {
      const { world, player }=session;
      const found=new Set<number>();
      for(const entity of world.query(Obstacle,Position)) {
        const prop=world.get(entity,Obstacle)!, body=world.get(entity,Position)!;
        const { index,kind }=prop;
        found.add(index);
        const current=placements.get(index);
        if(current && current.x===body.x && current.z===body.z && current.lift===body.lift && current.yaw===body.yaw) continue;
        const worldMatrix=transform([body.x,bodyY(body),body.z],[1,1,1],body.yaw,kind==='cart' ? body.lift*.17 : body.lift*.3);
        const pose={x:body.x,z:body.z,lift:body.lift,yaw:body.yaw};
        if(current) {
          instances.update(current.handle,{worldMatrix});
          Object.assign(current,pose);
        } else {
          const handle=instances.create('prop-'+index,{asset:kind==='cart' ? cartAsset! : crateAsset!,worldMatrix});
          placements.set(index,{handle,...pose});
        }
      }
      for(const [index,current] of placements) if(!found.has(index)) {
        placements.delete(index);
        instances.remove(current.handle);
      }
      const {x,z,lift,yaw}=player;
      if(!lastMarker || lastMarker.x!==x || lastMarker.z!==z || lastMarker.lift!==lift || lastMarker.yaw!==yaw) {
        instances.update(marker,{worldMatrix:transform([x,bodyY(player)+.038,z],[1.14,1,1.14],yaw)});
        lastMarker={x,z,lift,yaw};
      }
      instances.flush();
    }

    return {
      effects, get stats() { return crowd.stats; },
      get ready() { return ready; },
      async resize() {
        if(disposed) return;
        if(resizing){await resizing; if(disposed)return;}
        const [width,height]=canvasPixels(canvas,1);
        if (ready && canvas.width===width && canvas.height===height) return;
        ready=false;
        canvas.width=width;
        canvas.height=height;
        resizing=render.prepareHdrTarget();
        try { await resizing; ready=!disposed; } finally { resizing=undefined; }
      },
      aim(x: number,y: number): readonly [number,number] | undefined {
        const rect=canvas.getBoundingClientRect();
        if(x<rect.left||y<rect.top||x>=rect.right||y>=rect.bottom) return undefined;
        const pointer=createCursorWorldRay({cursor:[x,y], viewport:{x:rect.left,y:rect.top,width:rect.width,height:rect.height},
          inverseViewProjection:aimInverse});
        if (pointer.direction[1]>=-1e-5) return undefined;
        const t=-pointer.origin[1]/pointer.direction[1];
        return [pointer.origin[0]+t*pointer.direction[0],pointer.origin[2]+t*pointer.direction[2]];
      },
      extract(session: GateSession, seconds: number) {
        if(!ready) return;
        updateCamera(session,seconds);
        packCrowd(session);
        placeProps(session);
      },
      draw() {
        if(!ready) return;
        const cameraRight: V3 = [view.view[0]!,view.view[4]!,view.view[8]!];
        const cameraUp: V3 = [view.view[1]!,view.view[5]!,view.view[9]!];
        render.render(frame(view,background),{
          crowd,directionalShadow:sun,directLights:lights,
          sprites:{worldEffects:effects.player.extract({cameraRight,cameraUp})},
        });
      },
      async dispose() {
        if(disposed) return;
        disposed=true;
        ready=false;
        await resizing?.catch(()=>undefined);
        await render.device.queue.onSubmittedWorkDone().catch(()=>undefined);
        for(const release of disposePartial.reverse()) await release();
      },
    };
  } catch(error) {
    for(const release of disposePartial.reverse()) await release();
    throw error;
  }
}
