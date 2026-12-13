import { seeded } from './scenery.ts';
import type { V3 } from '../common.ts';

export const side = 21;
export const cell = 1.6;
export const origin = side*cell/2;
export const start = side+1;
export const exit = (side-2)*side+side-2;
const samplesPerCell = 5;
export const lightGrid = side*samplesPerCell;
export const moonHeightRange = 2.6;
export const maxLamps = 18;

export const gardenLightingPresets = [
  { name:'Moonlit lanterns', fog:[.018,.031,.064], moon:[.64,.73,-.24], sky:[.145,.25,.49], lamps:1.0 },
  { name:'Ice moon', fog:[.018,.038,.087], moon:[.58,.63,-.51], sky:[.19,.35,.72], lamps:.34 },
  { name:'Blue dawn', fog:[.16,.146,.174], moon:[.84,.36,.40], sky:[.64,.65,.78], lamps:.77 },
  { name:'Aurora', fog:[.028,.064,.10], moon:[.46,.72,-.52], sky:[.15,.32,.48], lamps:.91 },
] as const;
export const neighbors = [1,side,-1,-side] as const;

export const at = (id: number): [number,number] =>
  [(id%side+.5)*cell-origin,(Math.floor(id/side)+.5)*cell-origin];

const finishes = [
  [4.60,1.95,.54,6.1],
  [.53,1.68,3.42,5.45],
  [2.95,.55,1.19,4.5],
  [.72,2.66,1.61,5.1],
] as const;

function visible(walls: Uint32Array, x: number, z: number, toX: number, toZ: number) {
  let col = Math.floor(x), row = Math.floor(z);
  const endX = Math.floor(toX), endZ = Math.floor(toZ);
  const dx = toX-x, dz = toZ-z;
  const stepX = Math.sign(dx), stepZ = Math.sign(dz);
  const strideX = dx === 0 ? Infinity : Math.abs(1/dx);
  const strideZ = dz === 0 ? Infinity : Math.abs(1/dz);
  let edgeX = dx === 0 ? Infinity : Math.abs((col+(stepX>0?1:0)-x)/dx);
  let edgeZ = dz === 0 ? Infinity : Math.abs((row+(stepZ>0?1:0)-z)/dz);
  while (col !== endX || row !== endZ) {
    if (edgeX < edgeZ) { col += stepX; edgeX += strideX; }
    else { row += stepZ; edgeZ += strideZ; }
    if (walls[row*side+col]) return false;
  }
  return true;
}

function moonShadowHeight(walls: Uint32Array, x: number, z: number, direction: V3) {
  let col = Math.floor(x), row = Math.floor(z);
  const dx = direction[0]/cell, dz = direction[2]/cell;
  const stepX = Math.sign(dx), stepZ = Math.sign(dz);
  const spanX = dx===0 ? Infinity : Math.abs(1/dx);
  const spanZ = dz===0 ? Infinity : Math.abs(1/dz);
  let edgeX = dx===0 ? Infinity : (col+Number(dx>0)-x)/dx;
  let edgeZ = dz===0 ? Infinity : (row+Number(dz>0)-z)/dz;

  // With a constant hedge height, the nearest crossed wall sets the
  // minimum height from which this point can see the moon.
  const hedgeHeight = 2.26;
  const limit = hedgeHeight/direction[1];
  while (Math.min(edgeX,edgeZ)<limit) {
    const crossing = Math.min(edgeX,edgeZ);
    if (edgeX<edgeZ) { col += stepX; edgeX += spanX; }
    else { row += stepZ; edgeZ += spanZ; }
    if (col<0 || row<0 || col>=side || row>=side || walls[row*side+col]) {
      return hedgeHeight-crossing*direction[1];
    }
  }
  return 0;
}

export function bakeGardenLights(walls: Uint32Array, route: readonly number[], seed: number) {
  const random = seeded(seed+933);
  const chosen = new Set([start+2,start+4,exit]);
  for (let i=6;i<route.length && chosen.size<15;i+=6+Math.floor(random()*4)) chosen.add(route[i]!);
  const fixtures = new Float32Array(maxLamps*8);
  let count = 0;
  for (const id of chosen) {
    let [x,z] = at(id);
    const position = count === 0 ? -side : neighbors.find(step=>walls[id+step] === 1) ?? -side;
    if (Math.abs(position) === side) z += Math.sign(position)*.58;
    else x += Math.sign(position)*.58;
    const style = id === exit ? 3 : count%3;
    const height = style === 1 ? .49 : style === 2 ? .65 : .56;
    fixtures.set([x,height,z,style,...finishes[style]!],count++*8);
  }

  // Pack wall occupancy and point-light visibility once per layout.
  // Five probe centers per cell keep shadow samples on the correct side of a hedge.
  const grid = new Uint32Array(side+lightGrid*lightGrid);
  const moonHorizon = new Uint8Array(lightGrid*lightGrid*4);
  for (let z=0;z<side;z++) {
    let row = 0;
    for (let x=0;x<side;x++) row |= walls[z*side+x]!<<x;
    grid[z] = row;
  }
  for (let v=0;v<lightGrid;v++) for (let u=0;u<lightGrid;u++) {
    const x = (u+.5)/samplesPerCell, z = (v+.5)/samplesPerCell;
    const pixel = v*lightGrid+u;
    const occupied = walls[Math.floor(z)*side+Math.floor(x)]!==0;
    for (let i=0;i<gardenLightingPresets.length;i++) {
      const blockedUntil = occupied ? 2.26 : moonShadowHeight(walls,x,z,gardenLightingPresets[i]!.moon);
      moonHorizon[pixel*4+i] = Math.round(blockedUntil/moonHeightRange*255);
    }
    if (occupied) continue;
    let mask = 0;
    for (let i=0;i<count;i++) {
      const lx = (fixtures[i*8]!+origin)/cell, lz = (fixtures[i*8+2]!+origin)/cell;
      const dx = (lx-x)*cell, dz = (lz-z)*cell, radius = fixtures[i*8+7]!;
      if (dx*dx+dz*dz < radius*radius && visible(walls,x,z,lx,lz)) mask |= 1<<i;
    }
    grid[side+pixel] = mask;
  }
  return { grid,fixtures,count,moonHorizon };
}

export type GardenLighting = ReturnType<typeof bakeGardenLights>;
