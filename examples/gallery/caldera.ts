import { createTerraSphere, Node, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { Scene, Vec3 } from './stage';
import type { Landscape } from './caldera-landscape';

const { sin, cos, PI } = Math;
const tau = PI * 2;

async function prepareLandscape(signal?: AbortSignal): Promise<Landscape> {
  signal?.throwIfAborted();
  if (typeof Worker === 'undefined') {
    const { generateLandscape } = await import('./caldera-landscape');
    signal?.throwIfAborted();
    return generateLandscape();
  }
  const worker = new Worker(new URL('./caldera.worker.ts', import.meta.url), { type: 'module', name: 'Caldera' });
  let cancel: () => void;
  try {
    return await new Promise<Landscape>((resolve, reject) => {
      cancel = () => reject(signal?.reason);
      signal?.addEventListener('abort', cancel, { once: true });
      worker.onmessage = event => resolve(event.data);
      worker.onerror = event => reject(new Error(event.message || 'Caldera terrain generation failed'));
      worker.onmessageerror = () => reject(new Error('Could not receive the generated landscape'));
    });
  } finally {
    signal?.removeEventListener('abort', cancel!);
    worker.terminate();
  }
}

function peaks(radius: number, level: number): TerraProgrammaticMesh {
  const positions = [], normals = [], indices = [];
  for (let i = 0; i <= 240; i++) {
    const a = i * tau / 240;
    const h = level + 1.6 * sin(7 * a + level) + 0.94 * cos(15 * a) + 0.53 * sin(39 * a + radius) + 0.28 * cos(93 * a);
    for (const y of [-10, h]) {
      positions.push(radius * sin(a), y, radius * cos(a));
      normals.push(-sin(a), 0, -cos(a));
    }
    const p = i * 2;
    if (i) indices.push(p - 2, p - 1, p, p, p - 1, p + 1);
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

export async function createScene(signal?: AbortSignal): Promise<Scene> {
  const { mesh, lava, basalt, dusk, particles, paths } = await prepareLandscape(signal);
  const groups: Scene['groups'] = [];
  groups.push({
    mesh, nodes: [new Node('basalt')],
    material: {
      baseColorFactor: [1, 1, 1, 1], roughnessFactor: 0.88, emissiveFactor: [1, 1, 1],
      textures: { baseColor: basalt, emissive: lava },
    },
  });
  groups.push({
    mesh: createTerraSphere({ radius: 90, segments: 96, rings: 64 }), nodes: [new Node('sky')],
    material: { baseColorFactor: [0, 0, 0, 1], emissiveFactor: [1, 1, 1], textures: { emissive: dusk }, doubleSided: true },
  });
  for (const [radius, level, r, g, b] of [[39, 3.6, 0.22, 0.061, 0.13], [22, 0.8, 0.057, 0.025, 0.073]]) {
    groups.push({
      mesh: peaks(radius, level), nodes: [new Node('ridge')],
      material: { baseColorFactor: [0, 0, 0, 1], emissiveFactor: [r, g, b], doubleSided: true },
    });
  }
  groups.push({
    mesh: createTerraSphere({ radius: 4.1, segments: 64, rings: 32 }),
    nodes: [new Node('moon').setLocalTRS(-17.2, 10.1, -48, 0, 0, 0, 1)],
    material: { baseColorFactor: [0, 0, 0, 1], emissiveFactor: [1, 0.76, 0.53] },
  });
  const jet = [0, 1.93, 0] as Vec3, fire = [0, 0, 0] as Vec3;
  const sparks = particles.map((data, i) => ({ node: new Node('cinder-' + i), ...data }));
  const bead = createTerraSphere({ radius: 1, segments: 5, rings: 3 });
  for (let i = 0; i < 3; i++) {
    groups.push({
      mesh: bead, nodes: sparks.slice(i * 240, (i + 1) * 240).map(s => s.node),
      material: { baseColorFactor: [0.6, 0.06, 0, 1], emissiveFactor: [1, 0.07 + i * 0.27, i * 0.06] },
    });
  }
  const streams = paths.map((path, i) => ({
    path, nodes: Array.from({ length: 18 }, (_, j) => new Node('melt-' + i + '-' + j)),
  }));
  groups.push({
    mesh: bead, nodes: streams.flatMap(s => s.nodes),
    material: { baseColorFactor: [1, 0.28, 0.02, 1], emissiveFactor: [1, 0.54, 0.044] },
  });
  let strength = 0.7;
  return {
    groups, center: [0, 0.77, 0], distance: 11.6, pitch: 0.14, yaw: 0.09,
    orbit: { minPitch: 0.08, minZoom: 0.46, maxZoom: 1.3, maxPortraitScale: 1.3 },
    bloom: { threshold: 0.57, knee: 0.22, radius: 6, intensity: 1.5 },
    control: { label: 'Eruption', initial: 70, set(value) { strength = value / 100; } },
    lights: [[[-1, 0.6, -0.75], [7, 3.1, 5]], [[0.35, 0.57, 0.1], [1.01, 1.12, 2.73]]],
    extraLights: [{ kind: 'point', light: { position: jet, intensity: fire } }],
    update(t) {
      const pulse = strength * (1 + 0.13 * sin(t * 4.2) + 0.11 * sin(t * 10));
      fire[0] = 76 * pulse;
      fire[1] = 6 * pulse;
      fire[2] = 0.4 * pulse;
      for (const [i, { path, nodes }] of streams.entries()) {
        for (const [j, node] of nodes.entries()) {
          const u = (t * 13 + i * 6.37 + j * 6.667) % 120, k = Math.floor(u);
          const f = u - k, a = path[k], b = path[k + 1];
          node.setLocalTRS(
            a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f,
            0, 0, 0, 1, 0.001 + 0.035 * strength * sin(PI * u / 120),
          );
        }
      }
      for (const spark of sparks) {
        const f = (spark.phase + t / (0.74 + spark.height * 0.27)) % 1;
        const radius = spark.reach * (0.12 + f * strength);
        const h = 1.45 + f * (4 * pulse * spark.height * (1 - f) - f * 0.8);
        const size = 0.001 + 0.045 * strength * (1 - 0.82 * f);
        spark.node.setLocalTRS(sin(spark.angle) * radius, h, cos(spark.angle) * radius, 0, 0, 0, 1, size);
      }
    },
  };
}
