import { createTerraSphere, Node, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { Scene } from './stage';

// The bundled model is procedural. Opening a local GLB replaces it in stage.ts.
function ring(radius: number, gauge: number): TerraProgrammaticMesh {
  const segments = 144, sides = 16, tau = Math.PI * 2;
  const positions = [], normals = [], indices = [];
  for (let i = 0; i < segments; i++) {
    const x = Math.cos(tau * i / segments), y = Math.sin(tau * i / segments);
    for (let j = 0; j < sides; j++) {
      const c = Math.cos(tau * j / sides), s = Math.sin(tau * j / sides);
      const r = radius + gauge * c;
      positions.push(r * x, r * y, gauge * s);
      normals.push(c * x, c * y, s);
      const a = i * sides + j, b = i * sides + (j + 1) % sides;
      const next = ((i + 1) % segments) * sides;
      const d = next + j, e = next + (j + 1) % sides;
      indices.push(a, d, b, d, e, b);
    }
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

export function createScene(): Scene {
  const brass = {
    baseColorFactor: [1, 0.51, 0.15, 1], metallicFactor: 0.65, roughnessFactor: 0.32,
    emissiveFactor: [0.048, 0.018, 0.003],
  };
  const enamel = {
    baseColorFactor: [0.008, 0.48, 0.57, 1], metallicFactor: 0.43, roughnessFactor: 0.26,
    emissiveFactor: [0.001, 0.025, 0.038],
  };
  const hub = new Node('core');
  const groups: Scene['groups'] = [
    { mesh: createTerraSphere({ radius: 1.07, segments: 72, rings: 48 }), nodes: [hub], material: enamel },
  ];
  const studs: Node[] = [], gems: Node[] = [];
  const hoops = Array.from({ length: 5 }, (_, i) => {
    const radius = 1.38 + i * 0.54;
    const hoop = new Node('orbit-' + i);
    groups.push({ mesh: ring(radius, i === 4 ? 0.1 : 0.065), nodes: [hoop], material: brass });
    const details = [];
    for (const z of [-0.16, 0.16]) {
      const rail = new Node('rim').setLocalTRS(0, 0, z, 0, 0, 0, 1);
      hoop.add(rail);
      details.push(rail);
    }
    groups.push({ mesh: ring(radius, 0.021), nodes: details, material: brass });
    const count = (i + 2) * 12;
    for (let j = 0; j < count; j++) {
      const a = Math.PI * 2 * j / count;
      const large = j % 12 === 0;
      const stud = new Node('stud').setLocalTRS(Math.cos(a) * radius, Math.sin(a) * radius, 0,
        0, 0, 0, 1, large ? 0.205 : 0.086);
      hoop.add(stud);
      (large ? gems : studs).push(stud);
    }
    return hoop;
  });
  const sphere = createTerraSphere({ radius: 1, segments: 20, rings: 12 });
  groups.push({ mesh: sphere, nodes: studs, material: brass }, { mesh: sphere, nodes: gems, material: enamel });
  return {
    groups, distance: 9.6, yaw: 0.18, pitch: 0.17,
    lights: [
      [[-0.8, 0.75, 0.6], [6.8, 5.2, 4.5]], [[0.35, -0.5, 0.4], [1.5, 1.42, 1.5]],
      [[0.7, 0.6, -0.58], [3.7, 5.3, 5.9]], [[-0.65, -0.65, -0.62], [1.2, 2.4, 3.2]],
    ],
    update(t) {
      for (const [i, hoop] of hoops.entries()) {
        const a = (0.62 + i * 1.31 + t * (i % 2 ? -0.4 : 0.47)) / 2;
        const b = (0.42 + i * 0.52 + t * 0.24) / 2;
        const s = Math.sin(a), c = Math.cos(a), u = Math.sin(b), v = Math.cos(b);
        hoop.setLocalTRS(0, 0, 0, s * v, s * u, c * u, c * v);
      }
    },
  };
}
