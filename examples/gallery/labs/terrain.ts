import { buildIndexedMeshBvh, createTerraTerrainClipmap, createTerraTerrainDraw, intersectIndexedMeshBvh,
  type TerraTerrainDraw } from '@realityfork/terra/render';
import { addAssets, box, colors, daylight, frame, orbit, part, ray, renderer, size, sphere, surface, transform, type V3 } from './common.ts';
import type { View } from './ui.ts';
import { elevationProfile } from './elevation-profile.ts';
import { galleryTexture } from './exhibit.ts';

const metersPerPixel = 2 * Math.PI * 6378137 * Math.cos(36.095*Math.PI/180) / (8192*256);
const source = { text: 'Grand Canyon elevation · Mapzen Terrain Tiles / USGS', href: 'https://registry.opendata.aws/terrain-tiles/' };

export async function mountTerrainRaycast(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { mixedScene: { drawCapacity: 32 } });
  const tile = await galleryTexture('canyon-elevation.png');
  function height(x: number,z: number) {
    const pixel=(Math.min(255,Math.max(0,z+128))*tile.width+Math.min(255,Math.max(0,x+128)))*4;
    return tile.pixels[pixel]!*256+tile.pixels[pixel+1]!+tile.pixels[pixel+2]!/256-32768;
  }
  const sampler = createTerraTerrainClipmap({ gridOrigin: [0,0,0], spacing: metersPerPixel, cells: 64, levels: 3,
    domain: { minX: -128, minZ: -128, maxX: 128, maxZ: 128 } });
  const mesh = sampler.update([0, 0, 0], 0, (_level, x, z) => height(x,z))!;
  const terrain = createTerraTerrainDraw(render.device, { capacity: sampler.capacity, baseColor: [0.30, 0.154, 0.079],
    strata: { scale: 23, color: [0.65, 0.38, 0.21] } });
  terrain.setMesh(mesh);
  const haze: V3 = [0.35, 0.54, 0.67];
  const sun = { direction: [-0.72, 0.53, 0.34], radiance: [4.38, 3.88, 3.27] };

  const wrapped: TerraTerrainDraw = {
    get gpuBytes() { return terrain.gpuBytes; },
    setMesh: value => terrain.setMesh(value),
    dispose: () => terrain.dispose(),
    encode: (pass, frame) => terrain.encode(pass, { ...frame, sun }),
  };
  const pose = orbit(canvas, [-300, 1220, -160], 2050, 0.19, 0.53);
  const readout = view.output();
  readout.value = 'Click the terrain to place a survey pin.';
  view.hint('Click a ridge to inspect it. Choose Measure from pin, then click a second point to sample the ground between them. Drag to orbit.', source);
  let cursor: {x:number;y:number} | undefined;
  let pinned: V3 | undefined;
  let origin:V3|undefined;
  const profile=elevationProfile('Ground profile · A to B');
  profile.figure.hidden=true;
  readout.after(profile.figure);
  let rayHeight=-Infinity;
  const positions = new Float32Array(mesh.vertices.length / 2);
  for (let i = 0; i < positions.length; i += 3) {
    positions[i] = mesh.vertices[i*2]! + mesh.origin[0];
    positions[i+1] = mesh.vertices[i*2+1]! + mesh.origin[1];
    rayHeight=Math.max(rayHeight,positions[i+1]!+1);
    positions[i+2] = mesh.vertices[i*2+2]! + mesh.origin[2];
  }
  const bvh = buildIndexedMeshBvh(positions, mesh.indices);
  let pressed: {x:number;y:number}|undefined;
  canvas.addEventListener('pointerdown', e => { if(e.isPrimary && e.button===0)pressed = { x:e.clientX, y:e.clientY }; });
  canvas.addEventListener('pointercancel',()=>{pressed=undefined;});
  canvas.addEventListener('pointerup', e => {
    if (pressed && Math.hypot(e.clientX-pressed.x,e.clientY-pressed.y)<5) cursor={x:e.clientX,y:e.clientY};
    pressed = undefined;
  });
  const assets = await addAssets(render,[colors.rust,colors.glass].map(tint=>[
    part(box,surface(colors.gold),[0,18,0],[3.2,36,3.2]),
    part(sphere,surface(tint,.48,0,[.12,.06,.02]),[0,37,0],[15,15,15])]));
  type Pin=ReturnType<typeof render.applySceneInstanceChanges>[number];
  let pin:Pin|undefined, startPin:Pin|undefined;
  const measure=view.button('Measure from pin',()=>{
    if(!pinned)return;
    origin=pinned;
    if(startPin)render.applySceneInstanceChanges({removes:[startPin]});
    [startPin]=render.applySceneInstanceChanges({creates:[{id:'survey-start',asset:assets[1]!,worldMatrix:transform(origin)}]});
    if(pin)render.applySceneInstanceChanges({removes:[pin]});
    pin=undefined;pinned=undefined;
    measure.disabled=true;profile.figure.hidden=true;
    readout.value='Start marked in teal. Pick the other end of the survey.';
  });
  measure.disabled=true;
  view.button('Clear pin',()=>{
    const removes=[pin,startPin].filter((handle):handle is Pin=>handle!==undefined);
    if(removes.length)render.applySceneInstanceChanges({removes});
    pin=startPin=undefined;origin=pinned=undefined;
    profile.figure.hidden=true;measure.disabled=true;
    readout.value='Click the terrain to place a survey pin.';
  });
  function survey(a:V3,b:V3){
    const dx=b[0]-a[0], dz=b[2]-a[2], run=Math.hypot(dx,dz), rise=b[1]-a[1];
    const heights=Array.from({length:97},(_,i)=>{
      if(i===0)return a[1];
      if(i===96)return b[1];
      return intersectIndexedMeshBvh(bvh,[a[0]+dx*i/96,rayHeight,a[2]+dz*i/96],[0,-1,0])?.point[1];
    });
    profile.figure.hidden=false;profile.update(heights,run);
    const grade=run>.1?(100*rise/run).toFixed(1)+'%':'—';
    readout.value='A → B · '+run.toFixed(1)+' m horizontal · '+(rise>=0?'+':'')+rise.toFixed(1)+' m elevation · '+grade+' grade';
  }
  view.run(async () => {
    const resize = size(canvas, render);
    if (resize) await resize;
    const current = pose();
    if (cursor) {
      const pointer = ray(canvas, current, cursor.x, cursor.y);
      cursor = undefined;
      const hit = intersectIndexedMeshBvh(bvh, pointer.origin, pointer.direction);
      if (hit) {
        pinned = hit.point;
        const normal = [0,0,0];
        for (let k = 0; k < 3; k++) {
          const vertex = mesh.indices[hit.triangleIndex*3+k]!;
          for (let axis=0;axis<3;axis++) normal[axis]! += mesh.vertices[vertex*6+3+axis]! * hit.barycentric[k]!;
        }
        const length = Math.hypot(...normal);
        readout.value = `Elevation ${pinned[1].toFixed(2)} m · normal ${normal.map(n=>(n/length).toFixed(2)).join(', ')}`;
        measure.disabled=false;
        if(origin)survey(origin,pinned);
        if (pin) render.applySceneInstanceChanges({ updates: [{handle:pin,worldMatrix:transform(pinned)}] });
        else [pin] = render.applySceneInstanceChanges({ creates: [{id:'survey-pin',asset:assets[0]!,worldMatrix:transform(pinned)}] });
      }
    }
    render.render(frame(current,haze),{directLights:daylight,terrain:wrapped});
  },()=>{profile.dispose();void terrain.dispose();render.dispose();});
}
