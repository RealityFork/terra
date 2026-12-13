import test from 'node:test';
import assert from 'node:assert/strict';
import { bindViewerOrbitControls } from '../src/terra/viewer/viewer-orbit-controls.ts';
import type { ViewerOrbitCamera } from '../src/terra/viewer/viewer-orbit-camera.ts';

test('orbit controls gate gestures, capture drag, zoom, reset and remove listeners', () => {
  const listeners = new Map<string, (event: any) => void>();
  let captured = -1;
  const target = {
    clientWidth: 200, clientHeight: 100, dataset: {} as Record<string, string>,
    addEventListener: (name: string, fn: (event: any) => void) => listeners.set(name, fn),
    removeEventListener: (name: string) => listeners.delete(name),
    setPointerCapture: (id: number) => { captured = id; },
    hasPointerCapture: (id: number) => captured === id,
    releasePointerCapture: () => { captured = -1; },
  };
  const movements: number[][] = [];
  const zooms: number[] = [];
  let enabled = true, hasModel = true, changes = 0, wheelChanges = 0, prevented = 0;
  const camera = {
    orbit: (...values: number[]) => movements.push(values),
    zoomByWheel: (value: number) => zooms.push(value),
  } as unknown as ViewerOrbitCamera;
  const binding = bindViewerOrbitControls(target as unknown as HTMLCanvasElement, {
    enabled: () => enabled, hasModel: () => hasModel, camera,
    onChange: () => { changes += 1; }, onWheelChange: () => { wheelChanges += 1; },
  });
  const pointer = (x: number, y: number) => ({
    pointerId: 7, isPrimary: true, button: 0, clientX: x, clientY: y,
    preventDefault: () => { prevented += 1; },
  });
  listeners.get('pointerdown')!(pointer(10, 10));
  listeners.get('pointermove')!(pointer(13, 10));
  assert.equal(movements.length, 0);
  listeners.get('pointermove')!(pointer(16, 10));
  listeners.get('pointermove')!(pointer(19, 12));
  assert.deepEqual(movements, [[6, 0, 200, 100], [3, 2, 200, 100]]);
  assert.equal(target.dataset.orbitDragging, 'true');
  listeners.get('pointerup')!(pointer(19, 12));
  assert.equal(captured, -1);
  assert.equal(target.dataset.orbitDragging, undefined);
  listeners.get('wheel')!({ deltaY: 8, preventDefault: () => { prevented += 1; } });
  assert.deepEqual(zooms, [8]);
  assert.equal(changes, 3);
  assert.equal(wheelChanges, 1);
  assert.equal(prevented, 3);
  enabled = false;
  listeners.get('pointerdown')!(pointer(0, 0));
  listeners.get('pointermove')!(pointer(30, 0));
  enabled = true;
  hasModel = false;
  listeners.get('wheel')!({ deltaY: 9, preventDefault: () => { throw new Error('blocked wheel'); } });
  assert.equal(movements.length, 2);
  hasModel = true;
  listeners.get('pointerdown')!(pointer(0, 0));
  binding.reset();
  listeners.get('pointermove')!(pointer(30, 0));
  assert.equal(movements.length, 2);
  binding.dispose();
  assert.equal(listeners.size, 0);
});
