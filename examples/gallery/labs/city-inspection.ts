import { project, type V3 } from './common.ts';
import type { CityLodTile } from './city-lod.ts';

// Camera stations in the Helsinki tileset's local east/up/south frame, metres.
const stations = [
  [0, -580, 770, 840], [5, -35, 115, 105], [10, 20, 10, -45],
  [15, 72, 5, -65], [20, 72, 5, -65], [25, -35, 115, 105], [30, -580, 770, 840],
] as const;
export const routeDuration = stations[stations.length-1]![0];
export function cityRoute(seconds: number) {
  const i = stations.findIndex(s => s[0] > seconds);
  const b = stations[i < 0 ? stations.length-1 : Math.max(1,i)]!;
  const a = stations[stations.indexOf(b)-1]!;
  const t = Math.min(1,Math.max(0,(seconds-a[0])/(b[0]-a[0])));
  const k = t*t*(3-2*t);
  const eye: V3 = [a[1]+(b[1]-a[1])*k, a[2]+(b[2]-a[2])*k, a[3]+(b[3]-a[3])*k];
  const focus: V3 = [96,4,-72];
  const dx=eye[0]-focus[0], dy=eye[1]-focus[1], dz=eye[2]-focus[2];
  return {eye,focus,yaw:Math.atan2(dx,dz),pitch:Math.atan2(dy,Math.hypot(dx,dz)),distance:Math.hypot(dx,dy,dz)};
}

export function drawCityBounds(layer: HTMLCanvasElement, canvas: HTMLCanvasElement, clip: Float32Array, tiles: readonly CityLodTile[]) {
  const w=canvas.clientWidth, h=canvas.clientHeight;
  if(layer.width!==w || layer.height!==h){layer.width=w;layer.height=h;}
  const ctx=layer.getContext('2d')!;
  ctx.clearRect(0,0,w,h);
  for(const tile of tiles){
    const corners=Array.from({length:8},(_,i)=>project(canvas,clip,[
      tile.center[0]+(i&1?1:-1)*tile.halfSize[0],tile.center[1]+(i&2?1:-1)*tile.halfSize[1],
      tile.center[2]+(i&4?1:-1)*tile.halfSize[2]]));
    ctx.strokeStyle=tile.error<2?'#96ffee':'#ffc981';
    ctx.beginPath();
    for(let i=0;i<8;i++)for(const bit of [1,2,4]){
      if(i&bit)continue;
      const a=corners[i]!,b=corners[i|bit]!;
      if(a.w<=0 || b.w<=0)continue;
      ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);
    }
    ctx.stroke();
    const label=project(canvas,clip,tile.center);
    if(label.w>0 && label.x>=0 && label.x<w && label.y>=0 && label.y<h){
      const value=tile.error.toFixed(2)+' m';
      ctx.fillStyle='#152322';
      ctx.fillRect(label.x-3,label.y-11,ctx.measureText(value).width+6,15);
      ctx.fillStyle='#fff4cf';
      ctx.fillText(value,label.x,label.y);
    }
  }
}
