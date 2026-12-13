import { createApp } from '@realityfork/terra/runtime';
import { createTerraBox, createTerraSphere, Node, rayPickIndexedMesh, type TerraProgrammaticMesh } from '@realityfork/terra/render';
import type { Scene, SceneAction, Vec3 } from './stage';

const prizes = [10, 25, 5, 50, 5, 25, 10];
const postRadius = 0.116, ballRadius = 0.18, wall = 4.2;
const pegs = Array.from({ length: 7 }, (_, row) => {
  // Leave at least one ball diameter between the outer pegs and each wall.
  const count = 10 - row % 2;
  return Array.from({ length: count }, (_, col) => ({
    x: (col - (count - 1) / 2) * 0.76, y: 1.91 - row * 0.595,
  }));
}).flat();

// Print a single UV0 texture on the cabinet. Geometry and collisions share the peg coordinates.
function playfield() {
  const surface = document.createElement('canvas');
  surface.width = 1080;
  surface.height = 864;
  const ctx = surface.getContext('2d')!;
  ctx.translate(540, 432);
  ctx.scale(120, 120);
  ctx.fillStyle = '#0a3851';
  ctx.fillRect(-4.5, -3.6, 9, 7.2);
  ctx.lineWidth = 0.018;
  for (let i = 0; i < 10; i++) {
    ctx.strokeStyle = i % 2 ? '#0e465d' : '#134e65';
    ctx.beginPath();
    ctx.arc(0, -0.1, 0.5 + i * 0.42, 0, Math.PI * 2);
    ctx.stroke();
  }
  for (const { x, y } of pegs) {
    ctx.beginPath();
    ctx.arc(x, -y, 0.21, 0, Math.PI * 2);
    ctx.fillStyle = '#092330';
    ctx.fill();
    ctx.strokeStyle = '#238f94';
    ctx.stroke();
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = 'bold 0.29px Arial';
  ctx.fillStyle = '#ffefce';
  ctx.fillText('C A S C A D E', 0, -3.13);
  for (const side of [-1, 1]) {
    ctx.fillStyle = '#fda943';
    ctx.fillRect(side * 1.3, -3.15, side * 2.7, 0.03);
  }
  for (let i = 0; i < 49; i++) {
    ctx.fillStyle = '#4cbec4';
    ctx.fillRect((i - 24) / 6, -2.46, 0.019, i % 4 ? 0.036 : 0.093);
  }
  for (const [i, points] of prizes.entries()) {
    const x = (i - 3) * 1.2;
    ctx.fillStyle = points === 50 ? '#fb5133' : points === 25 ? '#fbae48' : '#177a89';
    ctx.beginPath();
    ctx.roundRect(x - 0.535, 2.32, 1.07, 0.94, 0.12);
    ctx.fill();
    ctx.font = 'bold 0.42px Arial';
    ctx.fillStyle = points === 25 ? '#1c2a42' : '#fff8d8';
    ctx.fillText(String(points), x, 2.85);
  }
  return { width: surface.width, height: surface.height, pixels: ctx.getImageData(0, 0, surface.width, surface.height).data };
}

export function createScene(): Scene {
  const groups: Scene['groups'] = [];
  function parts(mesh: TerraProgrammaticMesh, color: Vec3, metal = 0.3, glow = 0) {
    const nodes: Node[] = [];
    groups.push({
      mesh, nodes,
      material: {
        baseColorFactor: [...color, 1], roughnessFactor: 0.29, metallicFactor: metal,
        emissiveFactor: color.map(c => c * glow),
      },
    });
    return (x: number, y: number, z: number) => {
      const node = new Node('part-' + nodes.length).setLocalTRS(x, y, z, 0, 0, 0, 1);
      nodes.push(node);
      return node;
    };
  }
  const brass: Vec3 = [1, 0.48, 0.13], enamel: Vec3 = [0.94, 0.12, 0.03];
  const ivory: Vec3 = [1, 0.93, 0.72], ink: Vec3 = [0.02, 0.073, 0.12];
  const box = (width: number, height: number, depth: number) => createTerraBox({ width, height, depth });
  const board = new Node('board'), panel = box(9, 7.2, 0.38);
  groups.push({
    mesh: panel, nodes: [board],
    material: { baseColorFactor: [1, 1, 1, 1], roughnessFactor: 0.76, textures: { baseColor: playfield() } },
  });
  const rail = parts(box(0.18, 7, 0.46), brass, 0.68);
  const lip = parts(box(8.76, 0.14, 0.43), brass, 0.68);
  const strip = parts(box(0.068, 6.86, 0.035), enamel, 0.23, 0.17);
  const trim = parts(box(0.17, 7.2, 0.42), ink, 0.4);
  const bulbs = parts(createTerraSphere({ radius: 0.056, segments: 10, rings: 6 }), ivory, 0, 0.66);
  for (const sign of [-1, 1]) {
    rail(4.29 * sign, 0, 0.27);
    lip(0, 3.42 * sign, 0.27);
    strip(4.29 * sign, 0, 0.5);
    trim(4.46 * sign, 0, 0);
    for (let i = -10; i <= 10; i++) bulbs(0.41 * i, 3.42 * sign, 0.5);
  }
  const pins = parts(createTerraSphere({ radius: postRadius, segments: 18, rings: 12 }), ivory, 0.45);
  const mount = parts(createTerraSphere({ radius: 0.16, segments: 16, rings: 8 }), brass, 0.55);
  const divider = parts(box(0.06, 1, 0.34), brass, 0.62);
  for (let i = 1; i < 7; i++) divider(i * 1.2 - wall, -2.88, 0.335);
  const bumpers = pegs.map(({ x, y }) => {
    mount(x, y, 0.18);
    return { x, y, node: pins(x, y, 0.35), flash: 0 };
  });
  const ball = parts(createTerraSphere({ radius: ballRadius }), [1, 0.034, 0.006], 0.32, 0.57)(0, 0, 0.4);
  const light: Vec3 = [0, 0, 0.7];

  let aim = -4 * 0.079, x = aim, y = 2.69, vx = 0, vy = 0, elapsed = 0, previous = 0;
  let points = 0, drops = 0, moving = false, landed = 0;
  const action: SceneAction = {
    label: 'Drop ball', status: '', disabled: false,
    aim(ray) {
      const hit = rayPickIndexedMesh({ ...ray, ...panel, worldMatrix: board.worldMatrix });
      if (!hit || hit.point[2] < 0.18 || drops === 5) return;
      return Math.round(Math.max(0, Math.min(100, 50 + hit.point[0] / 0.079)));
    },
    run() {
      if (action.disabled) return;
      if (drops === 5) { reset(); return; }
      moving = action.disabled = true;
      x = aim;
      y = 2.69;
      // Five repeatable launch speeds keep a single aim from always scoring the same prize.
      vx = [0.17, -0.65, 0.48, -0.33, 0.77][drops];
      vy = elapsed = 0;
      action.status = 'Ball ' + (drops + 1) + ' of 5 · ' + points + ' pts';
    },
  };
  function reset() {
    points = drops = landed = 0;
    moving = action.disabled = false;
    action.label = 'Drop ball';
    action.status = 'Tap the board · 100 points in 5 drops';
    for (const bumper of bumpers) bumper.flash = 0;
  }
  reset();

  function step(dt: number) {
    for (const p of bumpers) p.flash = Math.max(0, p.flash - dt * 4);
    if (!moving) {
      landed = Math.max(0, landed - dt);
      action.disabled = landed > 0;
      return;
    }
    elapsed += dt;
    vy -= 25 * dt;
    x += vx * dt;
    y += vy * dt;
    if (Math.abs(x) > wall - ballRadius) {
      x = Math.sign(x) * (wall - ballRadius);
      vx *= -0.69;
    }
    for (const p of bumpers) {
      const dx = x - p.x, dy = y - p.y, distance = Math.hypot(dx, dy);
      if (distance >= postRadius + ballRadius || !distance) continue;
      const nx = dx / distance, ny = dy / distance;
      const speed = nx * vx + ny * vy;
      x = p.x + nx * (postRadius + ballRadius);
      y = p.y + ny * (postRadius + ballRadius);
      if (speed < 0) {
        vx -= 1.48 * speed * nx;
        vy -= 1.48 * speed * ny;
        p.flash = 1;
      }
    }
    // A rare balanced ball gets a small push instead of stalling on a pin.
    if (elapsed > 3 && Math.abs(vx) < 0.2) vx += 0.75;
    if (y > -2.35) return;
    moving = false;
    landed = 0.45;
    const lane = Math.floor((x + wall) / 1.2);
    x = (lane - 3) * 1.2;
    y = -2.54;
    const value = prizes[lane];
    points += value;
    drops++;
    if (drops === 5) {
      action.label = 'New game';
      action.status = (points >= 100 ? 'You won' : 'Game over') + ' · ' + points + ' / 100 pts';
    } else {
      action.status = '+' + value + ' · ' + points + ' / 100 pts · ' + (5 - drops) + ' left';
    }
  }

  // The gallery owns requestAnimationFrame. Terra advances gameplay at a fixed 120 Hz.
  const app = createApp({ fixedStep: 1 / 120, maxSubSteps: 16 });
  app.use({
    id: 'cascade',
    install({ system }) {
      system({ id: 'collide', phase: 'fixed', run({ fixedDt }) { step(fixedDt); } });
    },
  });
  return {
    groups, action, reset, distance: 9.7, pitch: 0.08, yaw: -0.13,
    control: { label: 'Aim', initial: 46, set(v) { aim = (v - 50) * 0.079; } },
    sun: { direction: [-0.62, 0.71, 1], radiance: [4.8, 4.65, 4], coverage: { center: [0, 0, 0], radius: 6 } },
    lights: [
      [[0.88, 0.1, 0.42], [1.8, 2.8, 3.2]],
      [[-0.2, -1, 0.01], [1.4, 2.1, 3.1]],
    ],
    extraLights: [{ kind: 'point', light: { position: light, intensity: [1.88, 0.18, 0.024] } }],
    update(t) {
      app.step(Math.max(0, t - previous));
      previous = t;
      if (!moving && !landed) { x = aim; y = 2.69; }
      ball.setLocalTRS(x, y, 0.42, 0, 0, 0, 1);
      light[0] = x;
      light[1] = y;
      for (const p of bumpers) p.node.setLocalTRS(p.x, p.y, 0.35, 0, 0, 0, 1, 1 + p.flash * 0.46);
    },
    dispose() { app.dispose(); },
  };
}
