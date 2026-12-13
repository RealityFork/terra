import type { TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { Vec3 } from './stage';

const { sin, cos, PI, exp, abs } = Math;

// u follows the midrib. v crosses the blade from one rolled edge to the other.
function blade(u: number, v: number): Vec3 {
  const shape = Math.max(0, sin(PI * u)) ** .69;
  const halfWidth = .006 + shape * (.38 + .29 * u);
  const lip = u ** 3;
  const rib = .052 * exp(-v*v*75);
  const fold = .21 * v*v + .09 * v * sin(5*u) + .015 * cos(v*21 + 4*u);
  const fringe = .053 * v**4 * sin(21*u + v);
  return [
    2.65*u + .14 * shape * v,
    .63*lip - .17*sin(PI*u) + shape*(fold + fringe + rib),
    halfWidth*v + .15*lip,
  ];
}

export function petalMesh(): TerraProgrammaticMesh {
  const positions: number[] = [], normals: number[] = [], indices: number[] = [], texcoords: number[] = [];
  const length = 40, width = 24;
  for (let i = 0; i <= length; i++) {
    for (let j = 0; j <= width; j++) {
      const u = i/length, v = 2*j/width - 1;
      const p = blade(u,v);
      const a = blade(Math.min(1,u+.001),v), b = blade(Math.max(0,u-.001),v);
      const c = blade(u,v+.001), d = blade(u,v-.001);
      const x = (c[1]-d[1])*(a[2]-b[2]) - (c[2]-d[2])*(a[1]-b[1]);
      const y = (c[2]-d[2])*(a[0]-b[0]) - (c[0]-d[0])*(a[2]-b[2]);
      const z = (c[0]-d[0])*(a[1]-b[1]) - (c[1]-d[1])*(a[0]-b[0]);
      const n = Math.hypot(x,y,z);
      positions.push(...p);
      normals.push(x/n,y/n,z/n);
      texcoords.push(u,j/width);
      if (i < length && j < width) {
        const k = i*(width+1) + j;
        indices.push(k,k+1,k+width+1, k+1,k+width+2,k+width+1);
      }
    }
  }
  return {
    positions: new Float32Array(positions), normals: new Float32Array(normals),
    indices: new Uint32Array(indices), texcoords: new Float32Array(texcoords),
  };
}

// A single pair of procedural RGBA maps is shared by all colour bands.
export function petalMaps() {
  const width = 256, height = 128;
  const base = new Uint8ClampedArray(width * height * 4);
  const emission = new Uint8ClampedArray(base.length);
  for (let i = 0; i < width; i++) {
    for (let j = 0; j < height; j++) {
      const u = i / (width-1), v = 2*j/(height-1)-1;
      const grain = .5 + .5*sin(i*7.37+j*3.1)*cos(j*18.1+i*.7);
      const veins = (.5+.5*cos(58*v + 5*sin(u*3+v) + u*6)) ** 7;
      const rim = abs(v)**32 + u**28;
      const rib = exp(-v*v*460);
      const dye = (.24 + .76*u**.86) * (1.-.16*veins+.12*grain);
      const offset = (j*width + i)*4;
      base.set([255*dye, 225*dye**1.8, 255*dye**1.3,255],offset);
      const light = 210*rim + 59*rib + 54*veins*u + 115*u**6;
      emission.set([light, .76*light, .39*light,255],offset);
    }
  }
  return { baseColor: { width,height,pixels: base }, emissive: { width,height,pixels: emission } };
}
