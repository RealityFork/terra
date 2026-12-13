export interface CanvasClickWithoutDragOptions {
  /** Maximum pointer travel in CSS pixels before the gesture is treated as a drag. */
  readonly movementThreshold?: number;
}

/**
 * Call onClick for primary pointer taps/clicks with no meaningful movement.
 * Events remain cancelable and bubble normally; this helper does not capture,
 * prevent, or stop pointer events, so existing camera/touch controls keep their
 * behavior. A canceled or released-outside gesture never fires.
 */
export function bindCanvasClickWithoutDrag(
  target: HTMLElement,
  onClick: (event: PointerEvent) => void,
  options: CanvasClickWithoutDragOptions = {},
): () => void {
  if (!target || typeof target.addEventListener !== 'function') {
    throw new TypeError('target must be an event target element');
  }
  if (typeof onClick !== 'function') throw new TypeError('onClick must be a function');
  const movementThreshold = options.movementThreshold ?? 5;
  if (!Number.isFinite(movementThreshold) || movementThreshold < 0) {
    throw new RangeError('movementThreshold must be finite and non-negative');
  }
  const pointerInsideTarget = (event: PointerEvent): boolean => {
    const rect = target.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 &&
      event.clientX >= rect.left && event.clientX < rect.right &&
      event.clientY >= rect.top && event.clientY < rect.bottom;
  };

  let pending: { pointerId: number; x: number; y: number; dragged: boolean } | undefined;

  const onPointerDown = (event: PointerEvent): void => {
    if (!event.isPrimary || event.button !== 0) {
      pending = undefined;
      return;
    }
    pending = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, dragged: false };
  };
  const onPointerMove = (event: PointerEvent): void => {
    if (!pending || pending.pointerId !== event.pointerId) return;
    if (Math.hypot(event.clientX - pending.x, event.clientY - pending.y) > movementThreshold) {
      pending.dragged = true;
    }
  };
  const onPointerUp = (event: PointerEvent): void => {
    const start = pending;
    pending = undefined;
    if (!start || start.pointerId !== event.pointerId) return;
    const movement = Math.hypot(event.clientX - start.x, event.clientY - start.y);
    if (!start.dragged && movement <= movementThreshold && pointerInsideTarget(event)) onClick(event);
  };
  const onPointerCancel = (event: PointerEvent): void => {
    if (pending?.pointerId === event.pointerId) pending = undefined;
  };

  target.addEventListener('pointerdown', onPointerDown);
  target.addEventListener('pointermove', onPointerMove);
  target.addEventListener('pointerup', onPointerUp);
  target.addEventListener('pointercancel', onPointerCancel);

  return () => {
    target.removeEventListener('pointerdown', onPointerDown);
    target.removeEventListener('pointermove', onPointerMove);
    target.removeEventListener('pointerup', onPointerUp);
    target.removeEventListener('pointercancel', onPointerCancel);
    pending = undefined;
  };
}
