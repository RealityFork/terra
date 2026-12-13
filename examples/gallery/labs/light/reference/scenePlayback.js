import { CONFIG } from './config.js';

export const profiles = Object.freeze({
  low: { dust: 45000, cubes: 3500 },
  medium: { dust: 90000, cubes: 6000 },
  high: { dust: 150000, cubes: 9000 },
});

// Use the full reference workload at every aspect ratio. The frame still
// controls the framing and bounds of the swarm.
export function setSceneFrame(frame, orb, swarm) {
  orb.setBounds(frame.halfWidth, frame.halfHeight, frame.centerY);
  swarm.setFrame(frame);
  swarm.activeDust = swarm.dust.count;
  swarm.activeCubes = swarm.cubes.count;
}

const tick = 1 / 60;

export function createScenePlayback(params) {
  const requested = params.has('frame') ? Number(params.get('frame')) : NaN;
  const target = Number.isInteger(requested) && requested >= 0 && requested <= 600 ? requested : undefined;
  let stepIndex = 0;
  let remainder = 0;
  return {
    get time() { return stepIndex * tick; },
    get frame() { return stepIndex; },
    get fixed() { return target !== undefined; },
    get ready() { return target === undefined || stepIndex === target; },
    advance(delta, step) {
      remainder = Math.min(remainder + Math.max(0, delta), 4 * tick);
      const steps = target === undefined
        ? Math.floor((remainder + 1e-9) / tick)
        : Math.min(12, target - stepIndex);
      if (target === undefined) remainder = Math.max(0, remainder - steps * tick);
      for (let i = 0; i < steps; i++) step(tick, ++stepIndex * tick);
      return steps;
    },
  };
}

function hitPointer(orb, camera, frame) {
  if (!orb.consumePointerRay()) return;
  const eye = camera.cameraOffset, aim = camera.lookAt;
  const fx = aim.x - eye.x, fy = aim.y - eye.y, fz = aim.z - eye.z;
  const forwardLength = Math.hypot(fx, fy, fz), rightLength = Math.hypot(fz, fx);
  if (forwardLength === 0 || rightLength === 0) return;
  const forward = [fx / forwardLength, fy / forwardLength, fz / forwardLength];
  const rightX = -fz / rightLength, rightZ = fx / rightLength;
  const up = [-rightZ * forward[1], rightZ * forward[0] - rightX * forward[2], rightX * forward[1]];
  const tanHalf = Math.tan(CONFIG.camera.fov * Math.PI / 360);
  const sx = orb.pointer.ndc.x * tanHalf * frame.aspect, sy = orb.pointer.ndc.y * tanHalf;
  const z = forward[2] + sx * rightZ + sy * up[2];
  if (z >= -0.000001) return;
  const distance = -eye.z / z;
  orb.applyPointerHit(eye.x + distance * (forward[0] + sx * rightX + sy * up[0]),
    eye.y + distance * (forward[1] + sy * up[1]), 0);
}

export function stepScene(dt, time, frame, orb, camera, swarm, stepDust) {
  hitPointer(orb, camera, frame);
  orb.update(dt, time, time);
  camera.update(dt, orb.position, frame);
  const light = {
    position: orb.position,
    previous: orb.previous,
    velocity: orb.velocity,
    shieldRadius: CONFIG.orb.shieldRadius * orb.shieldScale,
  };
  swarm.update(dt, time, light);
  stepDust(dt, time, light);
}

// Measure displayed frame cadence even when individual frames take longer than 100 ms.
export function createFrameMeter() {
  let start;
  let intervals = 0;
  const stats = { fps: 0, frameMs: 0 };
  return now => {
    if (start === undefined) {
      start = now;
    } else if (++intervals > 0 && now - start >= 500) {
      stats.frameMs = (now - start) / intervals;
      stats.fps = 1000 / stats.frameMs;
      start = now;
      intervals = 0;
    }
    return stats;
  };
}

export function reportSceneError(bench, error) {
  const message = error instanceof Error ? error.message : String(error);
  if (window.parent !== window) window.parent.postMessage({ bench, error: message }, location.origin);
}

export function bindScenePointer(canvas, orb, playback) {
  if (playback.fixed) return () => {};
  const move = event => {
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    orb.setPointerNDC(2 * x / bounds.width - 1, 1 - 2 * y / bounds.height, playback.time, x, y);
  };
  const down = event => { move(event); orb.pointer.pressed = event.pointerType === 'mouse'; };
  const up = () => { orb.pointer.pressed = false; };
  canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerdown', down);
  const endEvents = ['pointerup', 'pointercancel', 'blur'];
  for (const event of endEvents) window.addEventListener(event, up);
  return () => {
    canvas.removeEventListener('pointermove', move);
    canvas.removeEventListener('pointerdown', down);
    for (const event of endEvents) window.removeEventListener(event, up);
  };
}
