import { createTerraSphere, Node } from '@realityfork/terra/render';
import type { Scene } from './stage';

// The idle wave is a deterministic preview. A selected track supplies real FFT bins.
export function createScene(): Scene {
  const count = 128, rows = 22;
  const mesh = createTerraSphere({ radius: 1, segments: 12, rings: 8 });
  const groups = [
    [0.26, 0.006, 0.82], [0.51, 0.004, 0.68], [0.76, 0.006, 0.38],
    [0.92, 0.01, 0.085], [1, 0.07, 0.018], [1, 0.35, 0.045], [1, 0.72, 0.28],
  ].map(color => ({
    mesh, nodes: [] as Node[],
    material: {
      baseColorFactor: [...color, 1], metallicFactor: 0.28, roughnessFactor: 0.38,
      emissiveFactor: color.map(c => c * 0.48),
    },
  }));
  const spokes = Array.from({ length: count }, (_, i) => {
    const angle = 2 * Math.PI * i / count;
    const frequency = 55 * 240 ** (Math.min(i, count - i) * 2 / count);
    const nodes = Array.from({ length: rows }, (_, j) => {
      const node = new Node('light-' + i + '-' + j);
      groups[Math.floor(j * groups.length / rows)].nodes.push(node);
      return node;
    });
    return { angle, frequency, nodes };
  });
  let gain = 1;
  return {
    groups, distance: 12.3, yaw: -0.3, pitch: 0.82,
    lights: [
      [[0.35, 0.85, 0.5], [2.4, 2.4, 3.8]], [[-0.8, 0.6, -0.1], [3.1, 1.4, 2.4]],
    ],
    control: { label: 'Gain', initial: 50, set(value) { gain = value / 50; } },
    update(t, spectrum) {
      for (const { angle, nodes, frequency } of spokes) {
        const a = angle + t * 0.2;
        const level = spectrum
          ? spectrum.bins[Math.min(spectrum.bins.length - 1, Math.round(frequency / spectrum.binHz))] / 255
          : 0.51 + 0.29 * Math.sin(6 * angle + 3 * t) + 0.17 * Math.cos(11 * angle - t * 2);
        const amplitude = Math.min(1.3, gain * level);
        const x = Math.sin(a), z = Math.cos(a);
        for (let j = 0; j < rows; j++) {
          const u = j / (rows - 1);
          const radius = 1.55 + u * (1.7 + amplitude * 1.6);
          const height = 0.36 * Math.cos(5 * angle - 2 * t) + u * u * amplitude * 1.86 - 0.38;
          const size = 0.032 + 0.04 * u + 0.02 * amplitude;
          nodes[j].setLocalTRS(x * radius, height, z * radius, 0, 0, 0, 1, size);
        }
      }
    },
  };
}
