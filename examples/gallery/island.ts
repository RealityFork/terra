import { createTerraSphere, Node } from '@realityfork/terra/render';
import type { Scene, Vec3 } from './stage';

// Store the static triangles of each paint colour in a single mesh.
function paint(groups: Scene['groups'], color: Vec3, glow = 0) {
  const positions: number[] = [], normals: number[] = [], indices: number[] = [];
  function triangle(a: Vec3, b: Vec3, c: Vec3) {
    const x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2];
    const u = c[0] - a[0], v = c[1] - a[1], w = c[2] - a[2];
    const nx = y * w - z * v, ny = z * u - x * w, nz = x * v - y * u;
    const length = Math.hypot(nx, ny, nz);
    if (!length) return;
    for (const point of [a, b, c]) {
      positions.push(...point);
      normals.push(nx / length, ny / length, nz / length);
      indices.push(indices.length);
    }
  }
  return {
    // XZ sections, with an optional taper towards the top.
    column(x: number, y: number, z: number, r: number, top: number, h: number, sides = 12, phase = 0) {
      function point(i: number, height: number, radius: number): Vec3 {
        const a = i * Math.PI * 2 / sides + phase;
        return [x + radius * Math.cos(a), y + height, z + radius * Math.sin(a)];
      }
      for (let i = 0; i < sides; i++) {
        const a = point(i, 0, r), b = point(i + 1, 0, r);
        const c = point(i, h, top), d = point(i + 1, h, top);
        triangle(a, c, b);
        triangle(c, d, b);
        triangle([x, y + h, z], d, c);
        triangle([x, y, z], a, b);
      }
    },
    finish() {
      groups.push({
        mesh: { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) },
        nodes: [new Node('surface')],
        material: {
          baseColorFactor: [...color, 1], roughnessFactor: 0.79,
          emissiveFactor: color.map(c => c * glow),
        },
      });
    },
  };
}

export function createScene(): Scene {
  const groups: Scene['groups'] = [];
  const water = paint(groups, [0.025, 0.41, 0.53]);
  const rock = paint(groups, [0.19, 0.13, 0.19]);
  const grass = paint(groups, [0.55, 0.71, 0.18]);
  const pine = paint(groups, [0.045, 0.34, 0.16]);
  const white = paint(groups, [0.96, 0.85, 0.68]);
  const red = paint(groups, [0.94, 0.073, 0.028]);
  const metal = paint(groups, [0.052, 0.043, 0.09]);
  const glass = paint(groups, [1, 0.54, 0.09], 1);

  water.column(0, -2.54, 0, 3.78, 4, 0.49, 48);
  rock.column(0, -2.16, 0, 2.85, 2.54, 0.91, 13);
  grass.column(0, -1.32, 0, 2.57, 2.46, 0.27, 13);
  for (let i = 0; i < 32; i++) {
    const a = 2 * Math.PI * i / 32;
    const r = 2.58 + 0.21 * Math.sin(7 * a);
    rock.column(Math.sin(a) * r, -2.1, Math.cos(a) * r, 0.56, 0.28, 0.62 + 0.31 * Math.cos(9 * a), 5, a);
  }

  // Banded tower, balcony, glowing lantern and roof.
  const x = 0.58, z = -0.56;
  for (let i = 0; i < 5; i++) {
    const r = 0.86 - i * 0.071;
    (i % 2 ? red : white).column(x, -1.05 + i * 0.577, z, r, r - 0.071, 0.577);
  }
  metal.column(x, -1.05, z + 0.77, 0.18, 0.18, 0.55, 8);
  metal.column(x, 1.835, z, 0.57, 0.87, 0.2);
  metal.column(x, 2.035, z, 0.87, 0.87, 0.06);
  glass.column(x, 2.095, z, 0.45, 0.45, 0.68);
  for (let i = 0; i < 12; i++) {
    const a = i * Math.PI / 6;
    const post = (r: number, width: number, height: number) =>
      metal.column(x + r * Math.cos(a), 2.095, z + r * Math.sin(a), width, width, height, 5);
    post(0.82, 0.022, 0.33);
    if (!(i % 2)) post(0.46, 0.04, 0.69);
  }
  red.column(x, 2.775, z, 0.72, 0.075, 0.53);
  metal.column(x, 3.305, z, 0.078, 0.02, 0.31, 8);

  // The keeper's cottage, paths, and a grove of firs.
  white.column(-0.88, -1.055, 0.53, 0.76, 0.76, 0.7, 4, Math.PI / 4);
  red.column(-0.88, -0.355, 0.53, 0.91, 0.11, 0.65, 4, Math.PI / 4);
  metal.column(-1.16, -0.12, 0.58, 0.105, 0.105, 0.37, 4);
  glass.column(-0.82, -0.88, 1.06, 0.155, 0.155, 0.29, 4, Math.PI / 4);
  glass.column(-0.34, -0.88, 0.59, 0.155, 0.155, 0.29, 4, Math.PI / 4);
  for (let i = 0; i < 6; i++) {
    white.column(0.57 - i * 0.11, -1.052, 0.52 + i * 0.31, 0.117, 0.117, 0.03, 6);
  }
  for (const [px, pz, scale] of [
    [-1.6, -1, 1.2], [-1.85, -0.3, 0.84], [-0.88, -1.54, 0.97],
    [1.71, 0.61, 1.14], [1.91, -0.39, 0.72], [1.15, 1.42, 0.78], [-1.35, 1.48, 0.62],
  ]) {
    rock.column(px, -1.05, pz, 0.08, 0.07, 0.49 * scale, 6);
    for (let j = 0; j < 3; j++) {
      pine.column(px, -1.05 + scale * (0.25 + 0.32 * j), pz, scale * (0.45 - j * 0.074), 0, scale * 0.85, 8);
    }
  }
  for (const surface of [water, rock, grass, pine, white, red, metal, glass]) surface.finish();

  const clouds = [new Node('cloud-west'), new Node('cloud-east')];
  const puffs: Node[] = [];
  for (const cloud of clouds) {
    for (let i = -2; i <= 2; i++) {
      const puff = new Node('puff').setLocalTRS(0.34 * i, i ? 0 : 0.17, 0, 0, 0, 0, 1, 0.43 - Math.abs(i) * 0.091);
      cloud.add(puff);
      puffs.push(puff);
    }
  }
  groups.push({
    mesh: createTerraSphere({ radius: 1, segments: 14, rings: 9 }), nodes: puffs,
    material: { baseColorFactor: [1, 0.91, 0.86, 1], roughnessFactor: 0.91 },
  });
  // Slender wave crests move in concentric bands around the shore.
  const crests = Array.from({ length: 44 }, (_, i) => new Node('foam-' + i));
  const crest = createTerraSphere({ radius: 1, segments: 10, rings: 6 });
  for (let i = 0; i < crest.positions.length; i += 3) {
    crest.positions[i] *= 0.19;
    crest.positions[i + 1] *= 0.024;
    crest.positions[i + 2] *= 0.048;
    const nx = crest.normals[i] / 0.19, ny = crest.normals[i + 1] / 0.024, nz = crest.normals[i + 2] / 0.048;
    const length = Math.hypot(nx, ny, nz);
    crest.normals.set([nx / length, ny / length, nz / length], i);
  }
  groups.push({ mesh: crest, nodes: crests, material: { baseColorFactor: [0.55, 0.9, 0.94, 1], roughnessFactor: 0.4 } });

  const lamp: Vec3 = [0, 2.48, 0], intensity: Vec3 = [0, 0, 0];
  const sun: Vec3 = [0, 0, 0], fill: Vec3 = [0, 0, 0], glow: Vec3 = [0, 0, 0];
  const direction: Vec3 = [1, 1, 1];
  function daylight(percent: number) {
    const light = percent / 100;
    direction[0] = 0.72 - light * 1.4;
    direction[1] = 0.15 + light;
    intensity.splice(0, 3, 9 - 8 * light, 3.8 - 3 * light, 0.56);
    sun.splice(0, 3, 4.8 * light, 3.8 * light ** 1.3, 2.8 * light ** 1.6);
    fill.splice(0, 3, 0.19 + light, 0.34 + 1.44 * light, 1.21 + light);
    glow.splice(0, 3, 1.38 + light, 0.8 + light, 2.3);
  }
  daylight(64);
  return {
    groups, center: [0, -0.55, 0], distance: 11.6, pitch: 0.36, yaw: 0.56,
    extraLights: [
      { kind: 'point', light: { position: lamp, intensity } },
      { kind: 'point', light: { position: [-0.51, -0.53, 1.53], intensity: [0.95, 0.43, 0.12] } },
    ],
    lights: [[direction, sun], [[1, 0.65, -0.42], fill], [[-0.8, 0.45, -1], glow]],
    control: { label: 'Daylight', initial: 64, set: daylight },
    update(t) {
      lamp[0] = x + Math.sin(t) * 1.16;
      lamp[2] = z + Math.cos(t) * 1.16;
      for (let i = 0; i < crests.length; i++) {
        const a = i * 2.39996 + t * 0.046;
        const r = 3.5 + 0.31 * Math.cos(5.3 * i + t);
        crests[i].setLocalTRS(r * Math.sin(a), -2.046, r * Math.cos(a), 0,
          Math.sin(a / 2), 0, Math.cos(a / 2), 0.77 + 0.4 * Math.sin(i + t * 2.5));
      }
      clouds[0].setLocalTRS(-2.61 + 0.42 * Math.sin(t * 0.46), 1.56, -1.12, 0, 0, 0, 1);
      clouds[1].setLocalTRS(2.24, 0.7, -1.7 + 0.6 * Math.cos(t * 0.46), 0, 0, 0, 1, 0.66);
    },
  };
}
