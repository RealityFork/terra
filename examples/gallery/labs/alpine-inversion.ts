import { createTerraTerrainClipmap, createTerraTerrainDraw, type TerraTerrainDraw } from '@realityfork/terra/render';
import { frame, orbit, renderer, size, type V3 } from './common.ts';
import { elevationProfile } from './elevation-profile.ts';
import { galleryTexture } from './exhibit.ts';
import type { View } from './ui.ts';

// Mapzen Terrarium zoom 13, tiles 4274–4277 east and 2893–2898 south.
const spacing = 2 * Math.PI * 6378137 * Math.cos(46.568 * Math.PI / 180) / (8192 * 256);
const sky: V3 = [0.34, 0.48, 0.68];
const mist: V3 = [0.42, 0.54, 0.63];
const sun = { direction: [0.68, 0.64, -0.36], radiance: [4.5, 4.04, 3.46] };
const credit = { text: 'Lauterbrunnen elevation · Mapzen Terrain Tiles', href: 'https://registry.opendata.aws/terrain-tiles/' };

export async function mountAlpineInversion(view: View) {
  const { canvas } = view;
  const elevation = await galleryTexture('alpine-elevation.png');
  const render = await renderer(canvas);
  const sampler = createTerraTerrainClipmap({ gridOrigin: [0, 0, 0], cells: 112, levels: 5, spacing,
    domain: { minX: -512, minZ: -704, maxX: 512, maxZ: 832 } });
  function groundHeight(x:number,z:number){
    const u = Math.min(elevation.width - 1, x + 512);
    const v = Math.min(elevation.height - 1, z + 704);
    const i = 4 * (v * elevation.width + u);
    return elevation.pixels[i]! * 256 + elevation.pixels[i + 1]! + elevation.pixels[i + 2]! / 256 - 32768;
  }
  const mesh = sampler.update([0,0,-1450],0,(_level,x,z)=>groundHeight(x,z));
  const terrain = createTerraTerrainDraw(render.device, { capacity: sampler.capacity, baseColor: [0.22, 0.232, 0.21],
    strata: { scale: 115, color: [0.265, 0.254, 0.224] } });
  terrain.setMesh(mesh);
  const density = view.range('Fog density', 0, 100, 42, 1);
  const ceiling = view.range('Fog ceiling (m)', 1000, 3200, 1770, 10);
  const profile=elevationProfile('West–east section · central valley');
  ceiling.closest('label')!.after(profile.figure);
  const heights=Array.from({length:225},(_,i)=>groundHeight(-448+i*4,0));
  const refreshProfile=()=>profile.update(heights,896*spacing,ceiling.valueAsNumber,density.valueAsNumber/100);
  density.addEventListener('input',refreshProfile);
  ceiling.addEventListener('input',refreshProfile);
  refreshProfile();
  const pose = orbit(canvas, [-260, 1640, 1730], 5300, 3.08, 0.12);
  const atmosphere: TerraTerrainDraw = {
    get gpuBytes() { return terrain.gpuBytes; },
    setMesh: value => terrain.setMesh(value),
    dispose: () => terrain.dispose(),
    encode(pass, input) {
      const topHeight = ceiling.valueAsNumber;
      return terrain.encode(pass, { ...input, sun, fog: {
        color: mist, density: density.valueAsNumber * 0.00007,
        layer: { baseHeight: topHeight - 550, topHeight },
      } });
    },
  };
  view.hint('Drag to orbit. Scroll to zoom. Raise the fog ceiling to see the saddles disappear before the summits.', credit);
  view.run(async () => {
    const resize = size(canvas, render, 1.22);
    if (resize) await resize;
    render.render(frame(pose(undefined, false, 0.76), sky), { terrain: atmosphere });
  }, () => { profile.dispose(); void atmosphere.dispose(); render.dispose(); });
}
