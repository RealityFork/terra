import { Node, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { Scene, Vec3 } from './stage';

const tau = Math.PI * 2;
const { sin, cos } = Math;

function unit(x: number, y: number, z: number): Vec3 {
  const scale = 1 / Math.hypot(x, y, z);
  return [x * scale, y * scale, z * scale];
}

// Wrap a bundle of individual wires around a closed trefoil.
function wire(phase: number, spread: number, radius: number): TerraProgrammaticMesh {
  const steps = 400, sides = 10;
  const positions = [], normals = [], indices = [];
  for (let i = 0; i < steps; i++) {
    const t = tau * i / steps;
    const x = sin(t) + 2 * sin(2 * t), y = cos(t) - 2 * cos(2 * t) + 0.48;
    const z = -1.16 * sin(3 * t);
    const [tx, ty, tz] = unit(cos(t) + 4 * cos(2 * t), -sin(t) + 4 * sin(2 * t), -3.48 * cos(3 * t));
    const [a, b] = unit(-ty, tx, 0);
    const twist = phase + 3 * t + 0.45 * sin(4 * t);
    for (let j = 0; j < sides; j++) {
      const u = tau * j / sides;
      const r = spread * cos(twist) + radius * cos(u);
      const s = spread * sin(twist) + radius * sin(u);
      positions.push(x + a * r - b * tz * s, y + b * r + a * tz * s, z + (tx * b - ty * a) * s);
      normals.push(a * cos(u) - b * tz * sin(u), b * cos(u) + a * tz * sin(u), (tx * b - ty * a) * sin(u));
      const p = i * sides + j, q = i * sides + (j + 1) % sides;
      const next = (i + 1) % steps * sides;
      const m = next + j, n = next + (j + 1) % sides;
      indices.push(p, q, m, q, n, m);
    }
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

export function createScene(): Scene {
  const colors = [
    [1, 0.64, 0.28], [1, 0.26, 0.034], [1, 0.058, 0.009],
    [0.86, 0.021, 0.065], [0.45, 0.043, 0.42], [0.27, 0.085, 0.84],
    [0.62, 0.22, 0.72], [1, 0.39, 0.31],
  ];
  const root = new Node('trefoil');
  const groups = Array.from({ length: 28 }, (_, i) => {
    const strand = new Node('wire-' + i);
    root.add(strand);
    const halo = i >= 24;
    return {
      mesh: wire(tau * i / (halo ? 4 : 24), halo ? 0.84 : 0.58, halo ? 0.014 : 0.079),
      material: {
        baseColorFactor: [...colors[Math.floor(i / 3) % colors.length], 1],
        metallicFactor: 0.42, roughnessFactor: 0.31,
        emissiveFactor: halo ? [0.6, 0.17, 0.03] : [0.018, 0.002, 0.005],
      },
      nodes: [strand],
    };
  });
  const key: Vec3 = [-0.6, 0.8, 0.6];
  return {
    control: {
      label: 'Light angle', initial: 50,
      set(value) {
        const a = (value - 50) * tau / 100;
        key[0] = 0.8 * sin(a) - 0.6 * cos(a);
        key[1] = 0.8 * cos(a) + 0.6 * sin(a);
      },
    },
    groups, distance: 9.8, yaw: -0.29, pitch: 0.23,
    lights: [
      [key, [5.4, 4.7, 4.4]], [[0.8, 0.25, -0.5], [6.8, 2.5, 1.4]],
      [[-0.5, -0.7, -0.6], [2.4, 1.5, 5.2]], [[0.3, -0.25, 1], [1.1, 0.62, 0.72]],
    ],
    update(t) {
      const angle = -0.19 + t * 0.085;
      root.setLocalTRS(0, 0, 0, 0, 0, sin(angle), cos(angle));
    },
  };
}
