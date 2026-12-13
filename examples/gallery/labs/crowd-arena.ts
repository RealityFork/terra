import { createTerraPlane, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { V3 } from './common.ts';

const ground = createTerraPlane();
function surface(color: V3, roughnessFactor: number, metallicFactor = 0, emissiveFactor?: V3) {
  return { pbrMetallicRoughness: { baseColorFactor: [...color, 1], roughnessFactor, metallicFactor }, emissiveFactor };
}

function part(mesh: TerraProgrammaticMesh, material: ReturnType<typeof surface>, p: V3, scale: V3) {
  const matrix = new Float32Array([scale[0],0,0,0, 0,scale[1],0,0, 0,0,scale[2],0, p[0],p[1],p[2],1]);
  return { mesh, material, matrix };
}

export const background: V3 = [0.019, 0.027, 0.041];
export const arenaLights = [
  { kind: 'directional', light: { directionToLight: [-0.55, 0.73, 0.40], irradiance: [2.7, 2.33, 1.9] } },
  { kind: 'directional', light: { directionToLight: [0.63, 0.32, -0.71], irradiance: [0.47, 0.7, 1.08] } },
] as const;

function annulus(inner: number, outer: number, start = 0, end = 2 * Math.PI): TerraProgrammaticMesh {
  const segments = Math.ceil((end - start) * 24);
  const positions = new Float32Array((segments + 1) * 6);
  const normals = new Float32Array(positions.length);
  const indices = new Uint32Array(segments * 6);
  for (let i = 0; i <= segments; i++) {
    const angle = start + (end - start) * i / segments;
    const x = Math.sin(angle), z = Math.cos(angle);
    positions.set([x * inner, 0, z * inner, x * outer, 0, z * outer], i * 6);
    normals.set([0, 1, 0, 0, 1, 0], i * 6);
    const first = i * 2;
    if (i < segments) indices.set([first, first+1, first+3, first, first+3, first+2], i * 6);
  }
  return { positions, normals, indices };
}

export function arena() {
  const floor = surface([0.076, 0.087, 0.102], 0.94);
  const edge = surface([0.18, 0.15, 0.118], 0.74, 0.18);
  const ring = surface([0.205, 0.192, 0.158], 0.8, 0.12, [0.026, 0.017, 0.008]);
  const inner = surface([0.125, 0.114, 0.101], 0.97);
  const surround = surface([0.039, 0.046, 0.06], 0.98);
  const pieces = [part(ground, surround, [0, -0.55, 0], [320, 1, 320])];
  const bands = [
    [0.02, 9.82, floor], [9.82, 10.02, ring], [10.02, 11.2, inner], [11.2, 11.30, edge],
    [11.30, 23.9, inner], [23.9, 24.06, edge], [24.06, 50.8, inner], [50.8, 51.3, edge],
  ] as const;
  for (const [start, end, material] of bands) pieces.push(part(annulus(start, end), material, [0, 0, 0], [1, 1, 1]));
  const sectors: readonly V3[] = [[0.52, 0.15, 0.075], [0.09, 0.37, 0.53], [0.10, 0.43, 0.25], [0.46, 0.30, 0.09]];
  for (let i = 0; i < sectors.length; i++) {
    const angle = i * Math.PI / 2;
    const material = surface(sectors[i]!, 0.70, 0.18);
    const sectorBand = annulus(47.8, 48.3, angle - 0.60, angle + 0.60);
    const marker = annulus(10.95, 11.18, angle - 0.12, angle + 0.12);
    pieces.push(part(sectorBand, material, [0, 0.085, 0], [1, 1, 1]), part(marker, material, [0, 0.085, 0], [1, 1, 1]));
  }
  return pieces;
}
