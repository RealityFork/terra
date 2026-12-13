import { camera, frame, renderer, size, type V3 } from '../common.ts';
import type { View } from '../ui.ts';
import { seeded,unit } from './scenery.ts';
import { at,bakeGardenLights,cell,exit,gardenLightingPresets as lighting,lightGrid,neighbors,origin,side,start } from './winter-maze-lights.ts';
import { createGardenDraw } from './winter-maze-render.ts';

const playerCorners = [[-.17,-.17],[.17,-.17],[-.17,.17],[.17,.17]] as const;

function makeMaze(seed: number) {
  const random = seeded(seed);
  const walls = new Uint32Array(side*side).fill(1);
  const stack = [start];
  walls[start] = 0;
  while (stack.length) {
    const id = stack.at(-1)!;
    const options = neighbors.filter(step => {
      const next = id+step*2;
      return next%side > 0 && next%side < side-1 && next >= side && next < side*(side-1)
        && walls[next] !== 0;
    });
    if (!options.length) { stack.pop(); continue; }
    const step = options[Math.floor(random()*options.length)]!;
    walls[id+step] = walls[id+step*2] = 0;
    stack.push(id+step*2);
  }
  // A broad entrance and a few extra connections break up the narrow corridors.
  for (let col = 1; col <= 5; col++) walls[side+col] = 0;
  for (let branch = 0; branch < 11; branch++) {
    const x = 1+Math.floor(random()*(side-2)), z = 1+Math.floor(random()*(side-2));
    const id = z*side+x;
    if ((x+z)%2 === 1) walls[id] = 0;
  }
  const parent = new Int32Array(side*side).fill(-1);
  parent[start] = start;
  const queue = [start];
  for (let i = 0; i < queue.length && parent[exit] === -1; i++) {
    const id = queue[i]!;
    for (const step of neighbors) {
      const next = id+step;
      if (walls[next] === 0 && parent[next] === -1) {
        parent[next] = id;
        queue.push(next);
      }
    }
  }
  const route: number[] = [];
  for (let id = exit; id !== start; id = parent[id]!) route.push(id);
  route.push(start);
  return { walls, route: route.reverse() };
}

function angleDelta(target: number, current: number) {
  return Math.atan2(Math.sin(target-current), Math.cos(target-current));
}

export async function mountWinterMaze(view: View) {
  const { canvas } = view;
  const render = await renderer(canvas, { hdrBloom: { threshold: 1.07, knee: .23, intensity: .19, radius: 3 } });
  let seed = 714;
  let maze = makeMaze(seed);
  const gpu = await createGardenDraw(render.device,bakeGardenLights(maze.walls,maze.route,seed),maze.walls).catch(async error => {
    await render.dispose();
    throw error;
  });
  const weather = view.choice('Lighting', lighting.map(preset=>preset.name));
  const snowfall = view.range('Snowfall', 0, 100, 62, 1);
  const guidedButton = view.button('Guided walk', button => {
    guided = !guided;
    if (guided) restart();
    button.setAttribute('aria-pressed', String(guided));
  });
  const mapButton = view.button('Show map', button => {
    map.hidden = !map.hidden;
    button.textContent = map.hidden ? 'Show map' : 'Hide map';
    button.setAttribute('aria-pressed', String(!map.hidden));
  });
  view.button('New layout', () => {
    maze = makeMaze(++seed);
    gpu.setLayout(bakeGardenLights(maze.walls,maze.route,seed),maze.walls);
    updateMapBackground();
    restart();
  });
  const map = document.createElement('canvas');
  map.className = 'frostgarden-map';
  map.width = map.height = 210;
  map.hidden = true;
  map.setAttribute('aria-label', 'Maze layout and camera position');
  view.overlay.append(map);
  const context = map.getContext('2d');
  const mapBackground = document.createElement('canvas');
  mapBackground.width = mapBackground.height = map.width;
  const mapScale = map.width/side;
  function updateMapBackground() {
    const paint = mapBackground.getContext('2d');
    if (!paint) return;
    paint.fillStyle = '#091018';
    paint.fillRect(0,0,map.width,map.height);
    paint.fillStyle = '#48655f';
    maze.walls.forEach((wall,i) => {
      if (wall) paint.fillRect(i%side*mapScale,Math.floor(i/side)*mapScale,mapScale-.6,mapScale-.6);
    });
  }
  updateMapBackground();
  const readout = view.output();
  const lifetime = new AbortController(), signal = lifetime.signal;
  const held = new Set<string>();
  let guided = true, way = 1, paused = false;
  let [x,z] = at(start);
  let yaw = Math.PI/2, pitch = -.059;
  let drag: { x:number; y:number; id:number; kind:string } | undefined;
  guidedButton.setAttribute('aria-pressed', 'true');
  mapButton.setAttribute('aria-pressed', 'false');
  function restart() {
    [x,z] = at(start);
    way = 1;
    yaw = Math.PI/2;
    pitch = -.059;
    gpu.tracks.resetStride();
  }
  function manually() {
    guided = false;
    guidedButton.setAttribute('aria-pressed', 'false');
  }
  function clear(px: number, pz: number) {
    for (const [dx,dz] of playerCorners) {
      const col = Math.floor((px+dx+origin)/cell), row = Math.floor((pz+dz+origin)/cell);
      if (col < 0 || row < 0 || col >= side || row >= side || maze.walls[row*side+col]) return false;
    }
    return true;
  }
  function move(dx: number, dz: number) {
    const fromX = x, fromZ = z;
    if (clear(x+dx,z)) x += dx;
    if (clear(x,z+dz)) z += dz;
    gpu.tracks.walk(fromX,fromZ,x-fromX,z-fromZ);
  }
  const movement = ['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'];
  canvas.addEventListener('keydown', event => {
    if (movement.includes(event.code)) { event.preventDefault(); manually(); held.add(event.code); }
    if (event.code === 'Space' && !event.repeat) { event.preventDefault(); paused = !paused; }
    if (event.code === 'KeyM' && !event.repeat) { event.preventDefault(); mapButton.click(); canvas.focus(); }
  }, { signal });
  window.addEventListener('keyup', event => held.delete(event.code), { signal });
  canvas.addEventListener('blur', () => held.clear(), { signal });
  canvas.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    canvas.focus();
    canvas.setPointerCapture(event.pointerId);
    drag = { x:event.clientX,y:event.clientY,id:event.pointerId,kind:event.pointerType };
    if (event.pointerType === 'touch') manually();
  }, { signal });
  canvas.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.id) return;
    manually();
    yaw -= (event.clientX-drag.x)*.006;
    pitch = Math.max(-1.1,Math.min(1.1,pitch-(event.clientY-drag.y)*.005));
    drag.x = event.clientX; drag.y = event.clientY;
  }, { signal });
  canvas.addEventListener('lostpointercapture', () => { drag = undefined; }, { signal });
  canvas.style.touchAction = 'none';
  view.hint('Walk with WASD or hold a touch. Drag to look back at your tracks. Press M for the map and Space to pause.',
    { text:'Inspired by Labyrinth · Ricardo Cabello (mrdoob)', href:'https://mrdoob.github.io/codevember-2026/13/' });
  let time = 0;
  view.run(async (_elapsed, dt) => {
    const resized = size(canvas,render,.95);
    if (resized) await resized;
    const density = snowfall.valueAsNumber/100;
    if (!paused) {
      time += dt;
      gpu.tracks.advanceSnow(dt,density);
      if (guided) {
        if (way >= maze.route.length) restart();
        const [tx,tz] = at(maze.route[way]!);
        const distance = Math.hypot(tx-x,tz-z);
        if (distance < .07) { way++; }
        else {
          const targetYaw = Math.atan2(tx-x,tz-z);
          const turn = angleDelta(targetYaw,yaw);
          yaw += turn*(1-Math.exp(-6*dt));
          const rate = Math.min(distance,(1.3-.86*Math.min(1,Math.abs(turn)))*dt)/distance;
          move((tx-x)*rate,(tz-z)*rate);
        }
      } else {
        const forward = Number(held.has('KeyW') || held.has('ArrowUp') || drag?.kind === 'touch')-
          Number(held.has('KeyS') || held.has('ArrowDown'));
        const sidestep = Number(held.has('KeyA'))-Number(held.has('KeyD'));
        yaw += (Number(held.has('ArrowLeft'))-Number(held.has('ArrowRight')))*dt*1.7;
        const speed = dt*2.3/Math.max(1,Math.hypot(forward,sidestep));
        move((Math.sin(yaw)*forward+Math.cos(yaw)*sidestep)*speed,
          (Math.cos(yaw)*forward-Math.sin(yaw)*sidestep)*speed);
      }
    }
    const eye: V3 = [x,1.23+Math.sin(time*4.4)*.014,z];
    const look: V3 = [Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch)];
    const presetIndex = weather.selectedIndex;
    const preset = lighting[presetIndex] ?? lighting[0];
    gpu.data.set([side,cell,origin,density],16);
    gpu.data.set([...preset.fog,presetIndex],20);
    gpu.data.set([...unit(preset.moon),preset.lamps],24);
    gpu.data.set([...preset.sky,lightGrid],28);
    gpu.submit(eye,look,canvas.width,canvas.height,time,1.12,density);
    render.render(frame(camera(eye,[x+look[0],eye[1]+look[1],z+look[2]],canvas.width/canvas.height,1.12)),{terrain:gpu.draw});
    const status = paused ? 'Paused' : guided ? 'Guided walk' : 'Free walk';
    if (readout.value !== status) readout.value = status;
    if (!map.hidden && context) {
      context.drawImage(mapBackground,0,0);
      context.fillStyle = '#ffd085';
      context.beginPath();
      context.arc((x+origin)/cell*mapScale,(z+origin)/cell*mapScale,3.8,0,Math.PI*2);
      context.fill();
    }
  }, () => {
    lifetime.abort(); map.remove();
    void gpu.draw.dispose().finally(() => render.dispose());
  });
}
