import { createTerraPbrMaterial, type TerraProgrammaticTexture } from '@realityfork/terra/render';
import { box, ground, part, surface, type V3 } from './common.ts';

export const modelCredit = {
  text: 'Marble Bust by Rico Cilliers and Lion Head by Tina · CC0',
  href: 'https://polyhaven.com/models',
};
export const floorCredit = {
  text: 'Cobblestone 05 by Rob Tuytel · CC0',
  href: 'https://polyhaven.com/a/cobblestone_05',
};
export const galleryDark: V3 = [0.018, 0.037, 0.046];
export const galleryLight = [
  { kind: 'directional', light: { directionToLight: [-0.59, 0.74, 0.32], irradiance: [3.5, 2.66, 1.84] } },
  { kind: 'directional', light: { directionToLight: [0.42, 0.40, -0.81], irradiance: [0.58, 1.18, 1.46] } },
] as const;
const characters = import.meta.glob<string>('../assets/crowd/*.{glb,indices}', {
  eager: true, import: 'default', query: '?url&no-inline',
});
export const exhibitUrl = (name: string) => characters['../assets/' + name] ?? './exhibits/' + name;

export async function exhibitBytes(name: string) {
  const response = await fetch(exhibitUrl(name));
  if (!response.ok) throw new Error('Could not load ' + name);
  return response.arrayBuffer();
}

export async function galleryTexture(name: string, maxSide = Infinity,
  load: (name: string) => Promise<ArrayBuffer> = exhibitBytes): Promise<TerraProgrammaticTexture> {
  const image = await createImageBitmap(new Blob([await load(name)]));
  try {
    const scale = Math.min(1,maxSide/Math.max(image.width,image.height));
    const width=Math.round(image.width*scale), height=Math.round(image.height*scale);
    const canvas = new OffscreenCanvas(width,height);
    const context = canvas.getContext('2d')!;
    context.imageSmoothingQuality='high';
    context.drawImage(image,0,0,width,height);
    return { width, height,
      pixels: context.getImageData(0,0,width,height).data,
      filter: 'linear', wrapU: 'repeat', wrapV: 'repeat' };
  } finally { image.close(); }
}

export async function exhibitionFloor(width = 12, depth = 18, center: V3 = [0, 0, -3], finish: 'stone' | 'meadow' = 'stone') {
  const limit=finish==='meadow'?192:768;
  const [baseColor, normal] = await Promise.all([galleryTexture(finish+'-base.jpg',limit), galleryTexture(finish+'-normal.jpg',limit)]);
  const texcoords = ground.texcoords!.map((value, index) => value * (index % 2 ? depth : width) / (finish === 'stone' ? 2.5 : 4));
  const mesh = { ...ground, texcoords };
  const material = createTerraPbrMaterial({
    baseColorFactor: finish === 'stone' ? [0.49,0.55,0.59,1] : [0.76,0.79,0.55,1],
    roughnessFactor: 0.87, textures: { baseColor, normal }, normalScale: finish === 'stone' ? 0.66 : 0.39, doubleSided: true,
  });
  return part(mesh, material, center, [width, 1, depth]);
}
export const plinthTop = surface([0.30, 0.34, 0.35], 0.64);
export const plinthBody = surface([0.075, 0.11, 0.12], 0.67);
export const brass = surface([0.60, 0.32, 0.097], 0.32, 0.55);
export function displayPlinth(x: number, z: number, height = 0.79) {
  return [
    part(box, plinthBody, [x, height*0.5, z], [0.98, height, 0.98]),
    part(box, plinthTop, [x, height+0.025, z], [1.05, 0.05, 1.05]),
    part(box, brass, [x, height-0.04, z], [0.992, 0.016, 0.992]),
  ];
}
