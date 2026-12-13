import { createTerraBox, Node } from '@realityfork/terra/render';
import type { Scene } from './stage';

export function createScene(): Scene {
  const size = 64;
  const mesh = createTerraBox({ width: 0.145, depth: 0.145, height: 1.55 });
  const colors = [
    [0.012, 0.01, 0.12], [0.04, 0.012, 0.45], [0.065, 0.055, 0.94],
    [0.035, 0.26, 1], [0.005, 0.72, 0.94], [0.3, 0.98, 1],
  ];
  const groups = colors.map(color => ({
    mesh, nodes: [] as Node[],
    material: { baseColorFactor: [...color, 1], roughnessFactor: 0.29, metallicFactor: 0.33 },
  }));
  const columns = Array.from({ length: size * size }, (_, i) => {
    const x = (i % size - 31.5) * 0.18, z = (Math.floor(i / size) - 31.5) * 0.18;
    const phase = 1.04 * x + 1.65 * Math.cos(0.82 * z + 0.23 * x);
    const node = new Node('column-' + i);
    const band = Math.floor(2.98 * (1 + Math.cos(phase)));
    groups[band].nodes.push(node);
    return { x, z, phase, node };
  });
  let height = 1;
  return {
    control: { label: 'Wave height', initial: 50, set(value) { height = value / 50; } },
    groups, distance: 12.8, yaw: 0.61, pitch: 0.55,
    lights: [
      [[-0.7, 0.86, 0.15], [2.4, 3.2, 4.7]], [[0.35, 0.32, -0.5], [2.7, 2.2, 4.2]],
      [[1, -0.3, 0.3], [0.72, 0.45, 2.7]],
    ],
    update(t) {
      for (const { x, z, phase, node } of columns) {
        const y = Math.cos(phase + t) + 0.44 * Math.sin(z * 1.22 - t * 1.4) + 0.4 * Math.cos(z - x * 0.4 + t * 0.6);
        node.setLocalTRS(x, y * height, z, 0, 0, 0, 1);
      }
    },
  };
}
