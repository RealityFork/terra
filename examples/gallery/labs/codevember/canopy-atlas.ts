import { camera, frame, renderer, size, type V3 } from '../common.ts';
import type { View } from '../ui.ts';
import type { Vec3 } from './scenery.ts';
import { createCanopyDraw } from './canopy-atlas-cache.ts';

const places = [
  { name: 'River bends', center: [30, 54, 240], radius: 1080, azimuth: 3.38, pitch: .29, hour: 9.2 },
  { name: 'Emerald ridges', center: [330, 92, -420], radius: 1250, azimuth: 2.46, pitch: .42, hour: 11 },
  { name: 'Cliffs at dusk', center: [-55, 77, 840], radius: 1140, azimuth: 3.85, pitch: .26, hour: 17.35 },
  { name: 'Lowland canopy', center: [-340, 50, -720], radius: 970, azimuth: 2.8, pitch: .29, hour: 7.3 },
] as const;

function wrap(angle: number) {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

export async function mountCanopyAtlas(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { hdrBloom: { threshold: 1.08, knee: .28, intensity: .17, radius: 3 } });
  view.progress('Preparing terrain',.22);
  const gpu = await createCanopyDraw(render.device).catch(async error => {
    await render.dispose();
    throw error;
  });
  const place = view.choice('Lookout', places.map(place => place.name));
  const hour = view.range('Local time',0,24,places[0].hour,.1);
  const viewMode = view.choice('View', ['Canopy', 'Orbit']);
  const tour = view.button('Start tour', button => {
    touring = !touring;
    elapsed = 0;
    button.textContent = touring ? 'Stop tour' : 'Start tour';
    button.setAttribute('aria-pressed', String(touring));
  });
  const readout = view.output();
  const lifetime = new AbortController(), signal = lifetime.signal;
  let touring = false, elapsed = 0, time = 0;
  const center: Vec3 = [...places[0].center];
  let radius: number = places[0].radius, azimuth: number = places[0].azimuth, pitch: number = places[0].pitch;
  let wantedRadius = radius, wantedAzimuth = azimuth, wantedPitch = pitch;
  let wantedCenter: V3 = places[0].center, wantedHour: number | undefined;
  let applyingHour = false;
  let drag: { x: number; y: number; id: number } | undefined;
  function choose(index: number, instant = false) {
    const next = places[index] ?? places[0];
    wantedCenter = next.center;
    wantedAzimuth = next.azimuth;
    wantedPitch = next.pitch;
    wantedRadius = next.radius;
    wantedHour = next.hour;
    if (instant) {
      radius = wantedRadius; azimuth = wantedAzimuth; pitch = wantedPitch;
      center.splice(0,3,...wantedCenter);
    }
  }
  place.addEventListener('change', () => {
    viewMode.selectedIndex = 0;
    choose(place.selectedIndex,radius < 10);
  }, { signal });
  viewMode.addEventListener('change', () => {
    if (viewMode.selectedIndex === 0) { choose(place.selectedIndex,true); return; }
    if (touring) tour.click();
    wantedCenter = [0,0,0];
    wantedRadius = radius = 3.03;
    wantedAzimuth = azimuth = -2.3;
    wantedPitch = pitch = .32;
    center.fill(0);
  }, { signal });
  hour.addEventListener('input', () => { if (!applyingHour) wantedHour = undefined; }, { signal });
  canvas.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    if (touring) tour.click();
    canvas.setPointerCapture(event.pointerId);
    drag = { x:event.clientX,y:event.clientY,id:event.pointerId };
  }, { signal });
  canvas.addEventListener('pointermove', event => {
    if (!drag || drag.id !== event.pointerId) return;
    wantedAzimuth -= (event.clientX-drag.x)*.0055;
    wantedPitch = Math.max(viewMode.selectedIndex ? -.84 : .19,Math.min(.97,wantedPitch+(event.clientY-drag.y)*.0048));
    drag.x = event.clientX; drag.y = event.clientY;
  }, { signal });
  canvas.addEventListener('lostpointercapture', () => { drag = undefined; }, { signal });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    const bounds = viewMode.selectedIndex ? [2.10,6.5] : [700,2400];
    wantedRadius = Math.max(bounds[0]!,Math.min(bounds[1]!,wantedRadius*Math.exp(Math.sign(event.deltaY)*.12)));
  }, { signal, passive:false });
  canvas.style.touchAction = 'none';
  tour.setAttribute('aria-pressed','false');
  view.hint('Drag to orbit the current lookout and scroll to zoom. Start the tour or switch to the full planet.',
    {text:'Inspired by This Green Earth · Karim Beyrouti',href:'https://karimbeyrouti.github.io/rainforest/'});
  view.run(async (_elapsed, dt) => {
    const resized = size(canvas,render,.88);
    if (resized) await resized;
    time += dt;
    if (touring) {
      if (viewMode.selectedIndex !== 0) { viewMode.selectedIndex = 0; choose(place.selectedIndex,true); }
      elapsed += dt;
      if (elapsed >= 12) {
        elapsed -= 12;
        place.selectedIndex = (place.selectedIndex+1)%places.length;
        choose(place.selectedIndex);
      }
      wantedAzimuth += dt*.047;
    }
    const blend = 1-Math.exp(-dt*2.6);
    azimuth += wrap(wantedAzimuth-azimuth)*blend;
    pitch += (wantedPitch-pitch)*blend;
    radius += (wantedRadius-radius)*blend;
    for (let i=0;i<3;i++) center[i] = center[i]!+(wantedCenter[i]!-center[i]!)*blend;
    if (wantedHour !== undefined) {
      const diff = wantedHour-hour.valueAsNumber;
      if (Math.abs(diff) < .12) { hour.valueAsNumber = wantedHour; wantedHour = undefined; }
      else hour.valueAsNumber += Math.sign(diff)*Math.max(.1,Math.abs(diff)*blend);
      applyingHour = true;
      hour.dispatchEvent(new Event('input'));
      applyingHour = false;
    }
    const orbital = viewMode.selectedIndex !== 0;
    const eye: V3 = [
      center[0]+Math.sin(azimuth)*Math.cos(pitch)*radius,
      center[1]+Math.sin(pitch)*radius, center[2]+Math.cos(azimuth)*Math.cos(pitch)*radius,
    ];
    const look: V3 = [center[0]-eye[0],center[1]-eye[1],center[2]-eye[2]];
    const timeOfDay = hour.valueAsNumber;
    const solar = (timeOfDay-6)*Math.PI/12;
    gpu.data.set([-Math.cos(solar)*.79,Math.sin(solar),.36,orbital ? 1 : 0],16);
    const fov = orbital ? .81 : .96;
    gpu.submit(eye,look,canvas,time,fov,orbital);
    render.render(frame(camera(eye,center,canvas.width/canvas.height,fov)),{terrain:gpu.draw});
    const status = orbital ? 'Planetary orbit' : `${Math.round(eye[1])} m above sea level`;
    if (readout.value!==status) readout.value = status;
    // Let input and navigation advance without piling up expensive GPU frames.
    await render.device.queue.onSubmittedWorkDone();
  }, () => {
    lifetime.abort();
    void gpu.draw.dispose().finally(() => render.dispose());
  });
}
