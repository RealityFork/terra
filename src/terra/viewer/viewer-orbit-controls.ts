import type { ViewerOrbitCamera } from './viewer-orbit-camera.ts';

export function bindViewerOrbitControls(target: HTMLCanvasElement, options: {
  enabled(): boolean;
  hasModel(): boolean;
  camera: ViewerOrbitCamera;
  onChange(): void;
  onWheelChange(): void;
}): { reset(): void; dispose(): void } {
  let orbitPointer: { pointerId: number; startX: number; startY: number; lastX: number; lastY: number; dragging: boolean } | undefined;
  const onPointerDown = (event: PointerEvent): void => {
    if (!options.enabled() || !options.hasModel() || !event.isPrimary || event.button !== 0) return;
    orbitPointer = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      lastX: event.clientX,
      lastY: event.clientY,
      dragging: false,
    };
  };
  const onPointerMove = (event: PointerEvent): void => {
    const active = orbitPointer;
    if (!active || active.pointerId !== event.pointerId || !options.enabled()) return;
    const totalX = event.clientX - active.startX;
    const totalY = event.clientY - active.startY;
    if (!active.dragging) {
      if (Math.hypot(totalX, totalY) <= 5) return;
      try { target.setPointerCapture(event.pointerId); } catch { orbitPointer = undefined; return; }
      active.dragging = true;
      target.dataset.orbitDragging = 'true';
      options.camera.orbit(totalX, totalY, Math.max(target.clientWidth, 1), Math.max(target.clientHeight, 1));
    } else {
      options.camera.orbit(
        event.clientX - active.lastX,
        event.clientY - active.lastY,
        Math.max(target.clientWidth, 1),
        Math.max(target.clientHeight, 1),
      );
    }
    active.lastX = event.clientX;
    active.lastY = event.clientY;
    options.onChange();
    event.preventDefault();
  };
  const clearPointer = (event: PointerEvent): void => {
    if (orbitPointer?.pointerId !== event.pointerId) return;
    orbitPointer = undefined;
    delete target.dataset.orbitDragging;
    if (target.hasPointerCapture(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };
  const onWheel = (event: WheelEvent): void => {
    if (!options.enabled() || !options.hasModel()) return;
    event.preventDefault();
    options.camera.zoomByWheel(event.deltaY);
    options.onChange();
    options.onWheelChange();
  };

  target.addEventListener('pointerdown', onPointerDown);
  target.addEventListener('pointermove', onPointerMove);
  target.addEventListener('pointerup', clearPointer);
  target.addEventListener('pointercancel', clearPointer);
  target.addEventListener('lostpointercapture', clearPointer);
  target.addEventListener('wheel', onWheel, { passive: false });
  return { reset: () => { orbitPointer = undefined; }, dispose: () => {
    target.removeEventListener('pointerdown', onPointerDown);
    target.removeEventListener('pointermove', onPointerMove);
    target.removeEventListener('pointerup', clearPointer);
    target.removeEventListener('pointercancel', clearPointer);
    target.removeEventListener('lostpointercapture', clearPointer);
    target.removeEventListener('wheel', onWheel);
    orbitPointer = undefined;
    delete target.dataset.orbitDragging;
  } };
}
