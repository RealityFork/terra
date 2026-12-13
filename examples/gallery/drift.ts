import { createTerraSphere, Node, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { Scene } from './stage';

// Preserve shared vertices for simplification. Recompute normals from the displaced surface.
function meteorite(): TerraProgrammaticMesh {
  const { positions, indices } = createTerraSphere({ radius: 1, segments: 72, rings: 48 });
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    let r = 1;
    for (const f of [3, 7, 13, 23, 41]) {
      r += 0.8 * Math.sin(f * x + 3 * z) * Math.cos(f * y - 2 * x) * Math.sin(f * z - y) / f;
    }
    const crater = Math.hypot(x - 0.36, y - 0.38, z - 0.85);
    r -= 0.22 * Math.exp(-14 * crater * crater) - 0.07 * Math.exp(-150 * (crater - 0.31) ** 2);
    positions.set([1.13 * x * r, y * r, z * r * 0.89], i);
  }
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = [indices[i] * 3, indices[i + 1] * 3, indices[i + 2] * 3];
    for (let j = 0; j < 3; j++) {
      const u = (j + 1) % 3, v = (j + 2) % 3;
      const n = (positions[b + u] - positions[a + u]) * (positions[c + v] - positions[a + v])
        - (positions[b + v] - positions[a + v]) * (positions[c + u] - positions[a + u]);
      normals[a + j] += n;
      normals[b + j] += n;
      normals[c + j] += n;
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
    for (let j = 0; j < 3; j++) normals[i + j] = len ? normals[i + j] / len : positions[i + j];
  }
  return { positions, normals, indices };
}

export function createScene(): Scene {
  let seed = 1988;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const belt = new Node('orbit'), core = new Node('core');
  const nodes = [core];
  for (let i = 1; i < 2048; i++) {
    const a = random() * Math.PI * 2, r = 4 + random() ** 2 * 15;
    const spin = random() * Math.PI, scale = 0.025 + 0.41 * random() ** 7;
    const rock = new Node('rock-' + i);
    rock.setLocalTRS(r * Math.sin(a), (random() - 0.5) * 2.6, r * Math.cos(a),
      0, Math.sin(spin), 0, Math.cos(spin), scale);
    belt.add(rock);
    nodes.push(rock);
  }
  let inclination = 0.16;
  return {
    control: { label: 'Orbit tilt', initial: 40, set(value) { inclination = value / 250; } },
    groups: [{ nodes, mesh: meteorite(), material: {
      baseColorFactor: [0.24, 0.25, 0.26, 1], roughnessFactor: 0.65, metallicFactor: 0.22,
    } }],
    distance: 9.6, yaw: 0.12, pitch: 0.38, lod: true,
    lights: [
      [[-0.8, 0.6, 0.07], [5.4, 3.1, 1.86]], [[0.35, 0.16, -0.5], [1.9, 4.7, 8.6]],
      [[0.3, -0.7, -0.65], [5.4, 1.1, 0.4]], [[0, 0.1, 1], [0.12, 0.14, 0.17]],
    ],
    update(t) {
      const a = t * 0.05, b = inclination;
      belt.setLocalTRS(0, 0, 0, -Math.sin(b) * Math.sin(a), Math.cos(b) * Math.sin(a),
        Math.sin(b) * Math.cos(a), Math.cos(b) * Math.cos(a));
      core.setLocalTRS(0, 0, 0, 0, Math.sin(-t * 0.13), 0, Math.cos(-t * 0.13), 2.3);
    },
  };
}
