/** Connect a single canvas. The owner aborts the signal when retiring the scene. */
export function bindOrbit(
  canvas: HTMLCanvasElement, signal: AbortSignal,
  orbit: (dx: number, dy: number, zoom?: number) => void,
  tap?: (x: number, y: number) => void,
) {
  const pointers = new Map<number, PointerEvent>();
  let press: PointerEvent | undefined;
  const span = () => {
    const [a, b] = pointers.values();
    return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
  };
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || pointers.size >= 2) return;
    canvas.setPointerCapture(event.pointerId);
    press = tap && !pointers.size ? event : undefined;
    pointers.set(event.pointerId, event);
  }, { signal });
  canvas.addEventListener('pointermove', event => {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    if (press && Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY) < 6) return;
    press = undefined;
    const distance = pointers.size === 2 ? span() : null;
    pointers.set(event.pointerId, event);
    if (distance) orbit(0, 0, distance / span());
    else orbit((event.clientX - previous.clientX) * 0.007, (event.clientY - previous.clientY) * 0.007);
  }, { signal });
  canvas.addEventListener('pointerup', event => {
    if (press?.pointerId === event.pointerId &&
        Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY) < 6) {
      tap?.(event.clientX, event.clientY);
    }
  }, { signal });
  canvas.addEventListener('lostpointercapture', event => {
    pointers.delete(event.pointerId);
    press = undefined;
  }, { signal });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    orbit(0, 0, Math.exp(event.deltaY * (event.deltaMode ? 0.025 : 0.001)));
  }, { signal, passive: false });
  canvas.addEventListener('keydown', event => {
    switch (event.key) {
      case 'ArrowLeft': orbit(-0.15, 0); break;
      case 'ArrowRight': orbit(0.15, 0); break;
      case 'ArrowUp': orbit(0, 0.12); break;
      case 'ArrowDown': orbit(0, -0.12); break;
      case '+': case '=': orbit(0, 0, 0.9); break;
      case '-': orbit(0, 0, 1.1); break;
      default: return;
    }
    event.preventDefault();
  }, { signal });
}
