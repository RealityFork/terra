import { cell,origin,side } from './winter-maze-lights.ts';

const slotsPerCell = 8;
const floatsPerPrint = 8;
const padding = .20;
const stride = .42;
const stance = .086;

export function createGardenTracks(device: GPUDevice) {
  const storage = new Float32Array(4+side*side*slotsPerCell*floatsPerPrint);
  const buffer = device.createBuffer({
    label:'Frostgarden footprint tiles', size:storage.byteLength,
    usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,
  });
  const nextSlot = new Uint8Array(side*side);
  const print = new Float32Array(floatsPerPrint);
  const clock = new Float32Array(1);
  let cover = 1;
  let distanceToStep = stride*.67;
  let foot = -1;
  let hasTracks = false;

  function stamp(x: number, z: number, dx: number, dz: number) {
    print.set([x,z,dx,dz,cover,foot,0,0]);
    const left = Math.max(0,Math.floor((x-padding+origin)/cell));
    const right = Math.min(side-1,Math.floor((x+padding+origin)/cell));
    const top = Math.max(0,Math.floor((z-padding+origin)/cell));
    const bottom = Math.min(side-1,Math.floor((z+padding+origin)/cell));
    // A print straddling a cell boundary is referenced by both cells.
    for (let row=top;row<=bottom;row++) for (let col=left;col<=right;col++) {
      const tile = row*side+col;
      const slot = nextSlot[tile]!;
      const offset = (4+(tile*slotsPerCell+slot)*floatsPerPrint)*4;
      device.queue.writeBuffer(buffer,offset,print);
      nextSlot[tile] = (slot+1)%slotsPerCell;
    }
    hasTracks = true;
  }

  return {
    buffer,
    clear() {
      cover = 1;
      distanceToStep = stride*.67;
      foot = -1;
      hasTracks = false;
      clock[0] = 0;
      nextSlot.fill(0);
      device.queue.writeBuffer(buffer,0,storage);
    },
    resetStride() { distanceToStep = stride*.67; },
    advanceSnow(dt: number, snowfall: number) {
      if (dt===0 || snowfall===0) return;
      cover += dt*snowfall;
      if (hasTracks) {
        clock[0] = cover;
        device.queue.writeBuffer(buffer,0,clock);
      }
    },
    walk(x: number, z: number, dx: number, dz: number) {
      const traveled = Math.hypot(dx,dz);
      if (traveled<=1e-6) return;
      const forwardX = dx/traveled, forwardZ = dz/traveled;
      let at = distanceToStep;
      while (at<=traveled) {
        stamp(x+forwardX*at-forwardZ*foot*stance,z+forwardZ*at+forwardX*foot*stance,forwardX,forwardZ);
        foot = -foot;
        at += stride;
      }
      distanceToStep = at-traveled;
      if (hasTracks && clock[0]!==cover) {
        clock[0] = cover;
        device.queue.writeBuffer(buffer,0,clock);
      }
    },
  };
}
