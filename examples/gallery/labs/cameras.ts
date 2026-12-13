import type { TerraRenderTarget } from '@realityfork/terra/render';
import { addAssets, box, camera, canvasPixels, frame, orbit, part, renderer, sdrFrame, size, surface, transform, type V3 } from './common.ts';
import { displayPlinth, exhibitBytes, exhibitionFloor, galleryDark, galleryLight, modelCredit } from './exhibit.ts';
import { bindRunPreset } from './run-history.ts';
import { createCameraTiming } from './camera-timing.ts';
import type { View } from './ui.ts';

const positions = [[-1.64, 0.84, 1.5], [0.12, 0.84, -1.20], [1.85, 0.84, -3.9]] as const;
const hallColor = surface([0.15, 0.24, 0.25], 0.86);
const floorStripe = surface([0.62, 0.41, 0.16], 0.47, 0.35);
const target: V3 = [0.15, 1.13, -0.8];
const panels = [
  { name: 'Overview', eye: [3.5, 3.3, 5.1], center: [0, 0.9, -1.2], fov: 0.78 },
  { name: 'Profile', eye: [1.55, 1.88, 1.36], center: [-1.64,1.57,1.50], fov: 0.62 },
  { name: 'Portrait', eye: [0.1, 1.99, 1.0], center: [-0.03, 1.62, -1.2], fov: 0.60 },
  { name: 'Plan', eye: [1.32, 8, 1.1], center: [0.1, 0, -1.4], fov: 0.80 },
] as const;

export async function mountCameras(view: View, array: boolean) {
  const { canvas, overlay } = view;
  const render = await renderer(canvas, { mixedScene: { drawCapacity: 64 }, ...(array ? { outputColor: undefined, hdrEdgeAa: undefined } : { directionalShadow: { mapSize: 1536, comparisonFilter: 'linear' } }) });
  const [bust, lion, floor] = await Promise.all([exhibitBytes('marble_bust_01.glb'), exhibitBytes('lion_head.glb'), exhibitionFloor()]);
  const [hall] = await addAssets(render, [[floor,
    part(box, hallColor, [0, 3.2, -6.35], [15, 6.4, 0.17]),
    ...[-4, -2, 0, 2, 4].map(x => part(box, floorStripe, [x, 0.78, -6.22], [0.015, 1.56, 0.017])),
    ...positions.flatMap(([x,,z]) => displayPlinth(x,z)),
  ]]);
  const marble = await render.loadSceneAsset('marble', { kind: 'glb', bytes: bust });
  const sculptedLion = await render.loadSceneAsset('lion', { kind: 'glb', bytes: lion });
  const handles = render.applySceneInstanceChanges({ creates: [
    { id: 'room', asset: hall! },
    ...positions.map((p, index) => ({
      id: 'study-' + index, asset: index === 1 && array ? sculptedLion : marble,
      worldMatrix: transform(p, [2.1,2.1,2.1], -0.16),
    })),
  ] });
  const projection = array ? undefined : view.choice('Projection', ['Perspective', 'Orthographic']);
  const fov = array ? undefined : view.range('Vertical field of view (°)', 28, 72, 48, 1);
  const resolution = array ? view.choice('Secondary resolution', ['100%', '75%', '50%', '25%']) : undefined;
  const refresh = array ? view.choice('Secondary refresh', ['Every frame','30 Hz','15 Hz','5 Hz']) : undefined;
  if(resolution && refresh){
    bindRunPreset(resolution,'scale',Array.from(resolution.options,o=>o.value));
    bindRunPreset(refresh,'rate',Array.from(refresh.options,o=>o.value));
  }
  const timing = array ? createCameraTiming(view) : undefined;
  const onVisibility = () => { if (document.hidden) timing?.interrupt(); };
  if (array) document.addEventListener('visibilitychange',onVisibility);
  const notes = view.output();
  notes.value = array ? 'Four angles share one scene and the same rotation.' : 'The three busts are the same height. Compare their size from the same viewpoint.';
  view.hint(array ? 'Overview stays at full resolution and updates every frame. Compare the other three views at lower settings.' : 'Drag to orbit. Scroll to zoom.', modelCredit);
  const orbitPose = orbit(canvas, target, 8.3, 0.12, 0.34);
  let targets: TerraRenderTarget[] = [];
  let width = 0, height = 0, secondaryScale = 0, nextRefresh = 0;
  let lastRate = '';
  if (array) for (const [index, panel] of panels.entries()) {
    const label = document.createElement('span');
    label.className = 'viewport-tag';
    label.textContent = panel.name;
    label.style.left = (index%2*50+2) + '%';
    label.style.top = (Math.floor(index/2)*50+2) + '%';
    overlay.append(label);
  }
  view.run(async time => {
    if (!array) {
      const resize = size(canvas, render);
      if (resize) await resize;
      const isOrtho = projection!.selectedIndex === 1;
      const pose = orbitPose(canvas.width/canvas.height, isOrtho, fov!.valueAsNumber*Math.PI/180);
      render.render(frame(pose, galleryDark), {
        directionalShadow: { direction: galleryLight[0].light.directionToLight, radiance: galleryLight[0].light.irradiance },
        directLights: [galleryLight[1]],
      });
      return;
    }
    const [w,h] = canvasPixels(canvas, 1.45);
    const halfW = Math.max(2, Math.floor(w/2)), halfH = Math.max(2, Math.floor(h/2));
    const scale = parseInt(resolution!.value,10)/100;
    const rate = parseInt(refresh!.value,10) || 0;
    const now = performance.now();
    const secondaryW = Math.max(1,Math.round(halfW*scale));
    const secondaryH = Math.max(1,Math.round(halfH*scale));
    const resized = w !== width || h !== height;
    if (resized || secondaryScale !== scale) {
      if (resized) {
        width = canvas.width = w; height = canvas.height = h;
        targets[0]?.dispose();
        targets[0] = render.createRenderTarget(halfW,halfH);
      }
      for (let i=1;i<panels.length;i++) {
        targets[i]?.dispose();
        targets[i] = render.createRenderTarget(secondaryW,secondaryH);
      }
      secondaryScale = scale;
      nextRefresh = 0;
    }
    if (lastRate !== refresh!.value) { lastRate = refresh!.value; nextRefresh = 0; }
    const updateSecondary = !rate || now >= nextRefresh;
    if (updateSecondary && rate) {
      const period = 1000/rate;
      nextRefresh = nextRefresh ? nextRefresh + (Math.floor((now-nextRefresh)/period)+1)*period : now+period;
    }
    const settings = secondaryW+'×'+secondaryH+' · '+refresh!.value+' · canvas '+w+'×'+h;
    timing!.frame(now,settings,secondaryW,secondaryH,rate);
    const info = 'Overview '+halfW+'×'+halfH+' · Secondary '+secondaryW+'×'+secondaryH+' · '+refresh!.value;
    if (notes.value !== info) notes.value = info;
    const angle = Math.sin(time * 0.55) * 0.44;
    render.applySceneInstanceChanges({ updates: positions.map((p,i) => ({
      handle: handles[i+1]!, worldMatrix: transform(p, [2.1,2.1,2.1], -0.16 + angle),
    })) });
    for (const [i, texture] of targets.entries()) {
      if (i && !updateSecondary) continue;
      const panel = panels[i]!;
      render.render(sdrFrame(camera(panel.eye, panel.center as V3, halfW/halfH, panel.fov)), { target: texture, directLights: galleryLight });
    }
    render.render(sdrFrame(orbitPose()), { directLights: galleryLight, sprites: { hud: targets.map((texture,i) => ({
      texture, position: [i%2*halfW, Math.floor(i/2)*halfH], size: [halfW,halfH],
    })) } });
  }, () => { timing?.dispose(); document.removeEventListener('visibilitychange',onVisibility); targets.forEach(texture => texture.dispose()); void render.dispose(); });
}
