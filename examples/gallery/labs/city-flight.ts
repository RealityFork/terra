import { terraOrbitPerspectiveFrame } from '@realityfork/terra/render';
import type { V3 } from './common.ts';

const fov = 0.77;
const lookSensitivity = 0.0025;
const cruiseSpeed = 145;
const pitchLimit = Math.PI / 2 - 0.025;
const controls = new Set([
  'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ShiftLeft', 'ShiftRight',
  'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown',
]);

/** Viewport-owned camera controls. Call start with the current orbit pose to enter without a camera jump. */
export function createCityFlight(canvas: HTMLCanvasElement, signal: AbortSignal) {
  const keys = new Set<string>();
  let position: [number, number, number] | undefined;
  let yaw = 0;
  let pitch = 0;
  let drag: { id: number; x: number; y: number } | undefined;

  function look(dx: number, dy: number) {
    yaw -= dx * lookSensitivity;
    pitch = Math.max(-pitchLimit, Math.min(pitchLimit, pitch + dy * lookSensitivity));
  }

  function lockMouse() {
    if (!canvas.requestPointerLock || document.pointerLockElement) return;
    try {
      void canvas.requestPointerLock()?.catch(() => { /* Drag-to-look remains available. */ });
    } catch { /* Drag-to-look remains available. */ }
  }

  function clearInput() {
    keys.clear();
    if (drag && canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
    drag = undefined;
  }

  canvas.addEventListener('pointerdown', event => {
    if (!position || event.button !== 0 || document.pointerLockElement === canvas) return;
    canvas.focus({ preventScroll: true });
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
  }, { signal });
  canvas.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId || document.pointerLockElement === canvas) return;
    look(event.clientX - drag.x, event.clientY - drag.y);
    drag.x = event.clientX;
    drag.y = event.clientY;
  }, { signal });
  canvas.addEventListener('lostpointercapture', event => {
    if (drag?.id === event.pointerId) drag = undefined;
  }, { signal });
  canvas.addEventListener('dblclick', event => {
    if (!position) return;
    event.preventDefault();
    lockMouse();
  }, { signal });

  document.addEventListener('mousemove', event => {
    if (position && document.pointerLockElement === canvas) look(event.movementX, event.movementY);
  }, { signal });
  document.addEventListener('pointerlockchange', clearInput, { signal });
  window.addEventListener('keydown', event => {
    const focused = document.activeElement === canvas || document.pointerLockElement === canvas;
    if (!position || !focused || event.ctrlKey || event.metaKey || event.altKey || !controls.has(event.code)) return;
    keys.add(event.code);
    event.preventDefault();
  }, { signal });
  window.addEventListener('keyup', event => keys.delete(event.code), { signal });
  canvas.addEventListener('blur', clearInput, { signal });
  window.addEventListener('blur', clearInput, { signal });

  function stop() {
    position = undefined;
    clearInput();
    if (document.pointerLockElement === canvas) document.exitPointerLock();
  }

  signal.addEventListener('abort', stop, { once: true });

  function axis(positive: string, negative: string) {
    return Number(keys.has(positive)) - Number(keys.has(negative));
  }

  return {
    get active() { return position !== undefined; },
    start(eye: V3, heading: number, inclination: number, capturePointer = true) {
      position = [...eye];
      yaw = heading;
      pitch = inclination;
      clearInput();
      if (capturePointer) {
        canvas.focus({ preventScroll: true });
        lockMouse();
      }
    },
    stop,
    frame(dt: number, aspect: number) {
      if (!position) return undefined;
      look(axis('ArrowRight', 'ArrowLeft') * dt * 680, axis('ArrowDown', 'ArrowUp') * dt * 680);
      const sy = Math.sin(yaw), cy = Math.cos(yaw);
      const sp = Math.sin(pitch), cp = Math.cos(pitch);
      const forward = axis('KeyW', 'KeyS');
      const right = axis('KeyD', 'KeyA');
      const rise = axis('KeyE', 'KeyQ');
      const speed = cruiseSpeed * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 3 : 1);
      const moveX = cy * right - sy * cp * forward;
      const moveY = rise - sp * forward;
      const moveZ = -sy * right - cy * cp * forward;
      const step = speed * dt / Math.max(1, Math.hypot(moveX, moveY, moveZ));
      position[0] += moveX * step;
      position[1] += moveY * step;
      position[2] += moveZ * step;

      const focus: V3 = [position[0] - sy * cp, position[1] - sp, position[2] - cy * cp];
      return terraOrbitPerspectiveFrame(focus, 640, yaw, pitch, 1, aspect, fov);
    },
  };
}
