import { TerraWorldHierarchy, type TerraWorldNode } from '@realityfork/terra/render';

export function inspectWorldCut() {
  const nodes: TerraWorldNode[] = [
    { address: { level: 1, x: 0, z: 0 }, bounds: { min: [0, 0, 0], max: [20, 4, 20] },
      geometricError: 2, visual: 'coarse', children: ['0/0/0', '0/1/0'] },
    { address: { level: 0, x: 0, z: 0 }, bounds: { min: [0, 0, 0], max: [10, 4, 10] },
      geometricError: 0, visual: 'west' },
    { address: { level: 0, x: 1, z: 0 }, bounds: { min: [10, 0, 0], max: [20, 4, 10] },
      geometricError: 0, visual: 'east' },
  ];
  const hierarchy = new TerraWorldHierarchy(nodes, '1/0/0');
  const ready = new Set(['coarse', 'west']);
  const quality = { mergePx: 2, splitPx: 4 };

  function select(viewHeight: number) {
    const selection = hierarchy.select({ kind: 'orthographic', viewHeight, heightPx: 1000 }, quality);
    return {
      desired: selection.desired.map(node => node.visual),
      drawn: selection.buildRenderCut(id => ready.has(id)).map(node => node.visual),
    };
  }

  const far = select(2000);
  const nearPending = select(100);
  ready.add('east');
  const nearReady = select(100);
  const retreat = select(2000);
  return { far, nearPending, nearReady, retreat };
}
