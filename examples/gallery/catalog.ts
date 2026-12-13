import type { Scene } from './stage';

export type GalleryEntry = {
  id: string;
  title: string;
  detail: string;
  category: 'Simulation' | 'Geometry' | 'Worlds' | 'Local files';
  keywords: string;
  input?: 'audio' | 'model';
  sources?: readonly string[];
  load(): Promise<{ createScene(signal?: AbortSignal): Scene | Promise<Scene> }>;
};

export const scenes: GalleryEntry[] = [
  {
    id: 'solar', title: 'Solar Knot', category: 'Geometry', detail: '28 strands · Procedural geometry',
    keywords: 'trefoil wire metallic light material', load: () => import('./solar'),
  },
  {
    id: 'caldera', title: 'Caldera', category: 'Worlds', detail: 'Volcanic terrain · HDR bloom',
    keywords: 'volcano lava eruption particles lighting texture worker', load: () => import('./caldera'),
    sources: ['caldera-landscape.ts', 'caldera.worker.ts'],
  },
  {
    id: 'spiral', title: 'Spiral Atlas', category: 'Simulation', detail: '32,768 stars · Galactic flythrough',
    keywords: 'galaxy nebula compute WGSL instancing GPU pose stream HDR bloom', load: () => import('./spiral'),
    sources: ['galaxy.ts', 'atmosphere.ts'],
  },
  {
    id: 'cascade', title: 'Cascade', category: 'Simulation', detail: 'Pegboard game · Fixed timestep',
    keywords: 'runtime physics collisions play arcade ball', load: () => import('./cascade'),
  },
  {
    id: 'wave', title: 'Phase Shift', category: 'Geometry', detail: '4,096 columns · Instancing',
    keywords: 'wave interference grid', load: () => import('./wave'),
  },
  {
    id: 'island', title: 'Beacon Bay', category: 'Worlds', detail: 'Day and night · Dynamic lighting',
    keywords: 'island lighthouse diorama point light', load: () => import('./island'),
  },
  {
    id: 'pulse', title: 'Pulse Rings', category: 'Local files', detail: 'Audio spectrum · Open music',
    keywords: 'FFT track analyser visualizer', input: 'audio', load: () => import('./pulse'),
  },
  {
    id: 'drift', title: 'Drift Field', category: 'Worlds', detail: '2,048 meteorites · GPU LOD',
    keywords: 'space asteroid frustum culling level of detail', load: () => import('./drift'),
  },
  {
    id: 'bloom', title: 'Bloom', category: 'Geometry', detail: '180 petals · Night bloom',
    keywords: 'flower plant procedural mesh Fibonacci spiral pollen', load: () => import('./bloom'),
    sources: ['petal.ts', 'garden.ts', 'atmosphere.ts'],
  },
  {
    id: 'studio', title: 'Orrery', category: 'Local files', detail: 'Model viewer · Open GLB',
    keywords: 'gltf inspect upload studio', input: 'model', load: () => import('./studio'),
  },
];
