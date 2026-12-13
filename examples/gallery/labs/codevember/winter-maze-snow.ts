import { cell,origin,side } from './winter-maze-lights.ts';

const subdivisions = 8;
const segments = side*subdivisions;
const stride = segments+1;
const spacing = cell/subdivisions;

function smooth(low: number, high: number, value: number) {
  const t = Math.max(0,Math.min(1,(value-low)/(high-low)));
  return t*t*(3-2*t);
}

function wallDistance(x: number, z: number, walls: Uint32Array) {
  const column = Math.floor(x), row = Math.floor(z);
  let distanceSq = 1;
  for (let dz=-1;dz<=1;dz++) for (let dx=-1;dx<=1;dx++) {
    const u = column+dx, v = row+dz;
    if (v>=0 && v<side && u>=0 && u<side && !walls[v*side+u]) continue;
    const sx = Math.max(0,u-x,x-u-1), sz = Math.max(0,v-z,z-v-1);
    distanceSq = Math.min(distanceSq,sx*sx+sz*sz);
  }
  return Math.sqrt(distanceSq)*cell;
}

export function snowTerrainVertices(walls: Uint32Array) {
  const height = new Float32Array(stride*stride);
  for (let z=0;z<stride;z++) for (let x=0;x<stride;x++) {
    const u = x*spacing-origin, v = z*spacing-origin;
    const billow = Math.sin(u*.89+v*.34)*Math.cos(v*1.12-u*.26);
    const drift = Math.sin(u*2.8+v*.51)*Math.sin(v*2.26-u*.54);
    const ripples = Math.sin(u*4.3+v*3.26)*Math.cos(v*3.1-u*1.7);
    const edge = wallDistance(x/subdivisions,z/subdivisions,walls);
    const toe = 1-smooth(.015,.63+.12*billow,edge);
    const lip = 1-smooth(.0,.32+.05*drift,edge);
    height[z*stride+x] = .032+.017*billow+.009*ripples+
      (.185+.071*billow+.055*drift)*toe+(.14+.044*drift)*lip;
  }

  const result = new Float32Array(stride*stride*6);
  for (let z=0;z<stride;z++) for (let x=0;x<stride;x++) {
    const i = z*stride+x;
    const dx = height[z*stride+Math.max(0,x-1)]!-height[z*stride+Math.min(segments,x+1)]!;
    const dz = height[Math.max(0,z-1)*stride+x]!-height[Math.min(segments,z+1)*stride+x]!;
    const invLength = 1/Math.hypot(dx,2*spacing,dz);
    result.set([x*spacing-origin,height[i]!,z*spacing-origin,
      dx*invLength,2*spacing*invLength,dz*invLength],i*6);
  }
  return result;
}

export function snowTerrainIndices(walls: Uint32Array) {
  const indices = new Uint16Array(segments*segments*6);
  let count = 0;
  for (let z=0;z<segments;z++) for (let x=0;x<segments;x++) {
    const occupied = walls[Math.floor(z/subdivisions)*side+Math.floor(x/subdivisions)];
    const u = x%subdivisions, v = z%subdivisions;
    // One strip under the hedge meets its irregular silhouette.
    if (occupied && u>0 && v>0 && u<subdivisions-1 && v<subdivisions-1) continue;
    const i = z*stride+x;
    indices.set([i,i+stride,i+1,i+1,i+stride,i+stride+1],count);
    count += 6;
  }
  return { indices, count };
}
