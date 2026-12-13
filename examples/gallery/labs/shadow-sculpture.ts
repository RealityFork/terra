import type { TerraProgrammaticMesh } from '@realityfork/terra/render';
import { box, camera, frame, part, renderer, size, surface, transform, type Part, type V3 } from './common.ts';
import { makeSpotScene } from './spot-scene.ts';
import type { View } from './ui.ts';

type Point = readonly [number, number];
const lamp: V3 = [-4.6, 3.4, 6.7];
const centre: V3 = [1.52, 2.45, -2];
const copper = [
  surface([.95, .38, .075], .29, .48, [.145,.041,.009]),
  surface([.91, .61, .22], .22, .58, [.23,.12,.028]),
  surface([.7, .135, .036], .33, .38, [.12,.012,.003]),
];
const bronze = surface([.13, .057, .025], .43, .47);

// Both edges of a blade are defined on the receiver. Varying the distance
// along each projector ray bends the metal without changing its ideal shadow.
function blade(edge: (t: number) => [Point, Point], depth: number, bend: number): TerraProgrammaticMesh {
  const pos: number[] = [], normals: number[] = [], indices: number[] = [];
  function vertex([x, y]: Point, t: number, side: number): V3 {
    const k = depth + bend * (t - .5) + .022 * Math.sin(Math.PI * t) + side * .016;
    const u = x * .969 - y * .247, v = y * .969 + x * .247;
    return [
      lamp[0] + k * (centre[0] + u - lamp[0]),
      lamp[1] + k * (centre[1] + v - lamp[1]),
      lamp[2] + k * (centre[2] - lamp[2]),
    ];
  }
  function triangle(a: V3, b: V3, c: V3) {
    const x = b[0]-a[0], y = b[1]-a[1], z = b[2]-a[2];
    const u = c[0]-a[0], v = c[1]-a[1], w = c[2]-a[2];
    const nx = y*w-z*v, ny = z*u-x*w, nz = x*v-y*u;
    const len = Math.hypot(nx,ny,nz);
    if (len < 1e-8) return;
    const base = pos.length / 3;
    pos.push(...a, ...b, ...c);
    // Two faces so the plates are visible from either side of the installation.
    for (const sign of [1,-1]) {
      if (sign < 0) pos.push(...c, ...b, ...a);
      for (let j = 0; j < 3; j++) normals.push(sign*nx/len, sign*ny/len, sign*nz/len);
    }
    indices.push(base,base+1,base+2,base+3,base+4,base+5);
  }
  const [first,second] = edge(0);
  let a = vertex(first,0,0), b = vertex(second,0,1);
  for (let j = 1; j <= 32; j++) {
    const t = j/32;
    const [left,right] = edge(t);
    const c = vertex(left,t,0), d = vertex(right,t,1);
    triangle(a,b,c); triangle(b,d,c);
    a = c; b = d;
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(normals), indices: new Uint32Array(indices) };
}

function installation() {
  const wall = surface([.85,.73,.56],.96);
  const wood = surface([.064,.024,.016],.7);
  const dark = surface([.028,.051,.056],.66);
  const parts: Part[] = [
    part(box,wall,[0,3,-2.1],[20,10,.2]),
    part(box,dark,[0,-.08,1],[22,.16,18]),
    part(box,wood,[-5,3,-1.92],[6.4,8,.14]),
    part(box,bronze,[0,.08,-1.91],[16,.16,.12]),
    part(box,bronze,[-1.77,3,-1.83],[.025,8,.06]),
  ];
  for (let i=0; i<27; i++) parts.push(part(box,bronze,[-1.9-i*.15,3,-1.79],[.055,8,.16]));
  function add(mesh: TerraProgrammaticMesh, i: number) {
    parts.push(part(mesh,copper[i%3]!,[0,0,0],[1,1,1]));
  }
  for (const side of [-1,1]) {
    // Swept crescent wings. Four vanes overlap only in the projection.
    for (let i=0; i<4; i++) {
      add(blade(t => {
        const x = .085 + t*(2.02 - i*.19);
        const sweep = .35 + x*.385 - .4*x*x;
        const width = (.55 + .17*Math.sin(t*Math.PI)) * (1-t**2.5);
        const top = sweep - width*i/4;
        return [[side*x,top], [side*x,top - width*.285]];
      }, [.445,.58,.376,.515][i]! + side*.018, i%2 ? -.117 : .13), i);
    }
    add(blade(t => {
      const w = .045 + .168*Math.sin(Math.PI*t)**.66;
      const y = -.76 + t*1.41;
      return [[-.015*side,y], [side*w,y]];
    }, .52+side*.082, side*.05),1);
    add(blade(t => {
      const y = -.55 - t*1.1;
      const x = side*(.051+.58*t*t);
      return [[x - side*.13*(1-t),y],[x + side*.11*(1-t),y]];
    },.46+side*.094,-side*.055),2);
  }
  return makeSpotScene(null,parts,transform([0,0,0]),{
    position: lamp, target: centre, color:[1,.76,.44], intensity:750,
    range:25, innerConeAngle:.19, outerConeAngle:.265,
  });
}

function spotPose(t: number) {
  const position: V3 = [lamp[0]+t*1.95,lamp[1]+t*1.02,lamp[2]-.42*t*t];
  const v = camera(position,centre,1).view;
  return new Float32Array([v[0]!,v[4]!,v[8]!,0, v[1]!,v[5]!,v[9]!,0, v[2]!,v[6]!,v[10]!,0, ...position,1]);
}

export async function mountShadowSculpture(view: View) {
  const { canvas } = view;
  const scene = installation();
  const render = await renderer(canvas, { gltfPunctualLights:true, directionalShadow:{mapSize:1024}, spotShadow:{mapSize:2048} });
  try { await render.setScene(scene.bytes); }
  catch (error) { await render.dispose(); throw error; }
  const life = new AbortController();
  const { signal } = life;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const aim = view.range('Lamp position',-100,100,reduced?0:-80,1);
  const side = view.range('View angle',-26,32,0,1);
  let guided = !reduced, time = 0;
  const play = view.button('Pause sweep',() => setAuto(!guided));
  const readout = view.output();
  function setAuto(enabled: boolean) {
    guided = enabled;
    play.hidden = time >= 8;
    play.textContent = guided ? 'Pause sweep' : 'Resume sweep';
  }
  const updateSlider = new Event('input');
  function move(value: number) {
    if (aim.valueAsNumber === Math.round(value)) return;
    aim.value = String(Math.round(value));
    aim.dispatchEvent(updateSlider);
  }
  setAuto(guided);
  view.button('Align wings', () => { setAuto(false); move(0); });
  view.button('Replay', () => { time = 0; setAuto(true); });
  aim.addEventListener('input', event => { if (event !== updateSlider) setAuto(false); },{signal});
  function drag(e: PointerEvent) {
    const rect = canvas.getBoundingClientRect();
    move(200*(e.clientX-rect.left)/rect.width - 100);
  }
  canvas.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button !== 0) return;
    setAuto(false); canvas.setPointerCapture(e.pointerId); drag(e);
  }, {signal});
  canvas.addEventListener('pointermove', e => {
    if (canvas.hasPointerCapture(e.pointerId)) drag(e);
  }, {signal});
  canvas.addEventListener('keydown', e => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault(); setAuto(false); move(aim.valueAsNumber + (e.key === 'ArrowLeft' ? -2 : 2));
  }, {signal});
  view.hint('Drag across the light to join twelve copper vanes into a swift. Change the viewing angle to see the gaps.');
  const fill = {direction:[-.47,.63,.61],radiance:[.38,.49,.59]} as const;
  view.run(async (_clock,dt) => {
    const resize = size(canvas,render); if (resize) await resize;
    if (guided) {
      time += dt;
      const u = Math.min(1,Math.max(0,(time-1)/2.6));
      const v = Math.min(1,Math.max(0,(time-5.3)/2.7));
      move(-80*(1-u*u*(3-2*u))+62*Math.sin(Math.PI*v)**2);
      if (time >= 8) setAuto(false);
    }
    const a = side.valueAsNumber*Math.PI/180;
    const aspect = canvas.width/canvas.height;
    const r = 9.8*Math.max(1,1.71/aspect);
    const eye: V3 = [-.18+r*Math.sin(a),2.72,r*Math.cos(a)];
    const pose = camera(eye,[-.18,2.37,0],aspect,.6);
    const result = await render.renderWithMixedShadows(frame(pose),fill,{
      spotNodeIndex:scene.spotNodeIndex, spotWorldMatrix:spotPose(aim.valueAsNumber/100),
    });
    if (result.mode !== 'mixed-shadow') throw new Error(result.reason ?? 'Spotlight shadow unavailable');
    readout.value = (Math.abs(aim.valueAsNumber) <= 2 ? 'Wings aligned' : '12 vanes') + ' · 2048² shadow map';
  }, () => { life.abort(); void render.dispose(); });
}
