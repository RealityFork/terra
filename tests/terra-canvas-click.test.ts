import assert from 'node:assert/strict';
import test from 'node:test';
import { bindCanvasClickWithoutDrag } from '../src/terra/interaction/canvas-click.ts';

class MockTarget {
  private readonly listeners = new Map<string, Array<(event: PointerEvent) => void>>();

  addEventListener(type: string, listener: EventListenerOrEventListenerObject): void {
    const list = this.listeners.get(type) ?? [];
    list.push(listener as (event: PointerEvent) => void);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, listener: EventListenerOrEventListenerObject): void {
    this.listeners.set(type, (this.listeners.get(type) ?? []).filter((entry) => entry !== listener));
  }

  getBoundingClientRect(): DOMRect {
    return { left: 10, top: 20, right: 110, bottom: 120, width: 100, height: 100 } as DOMRect;
  }

  fire(type: string, event: Partial<PointerEvent>): void {
    const fullEvent = {
      pointerId: 1,
      isPrimary: true,
      button: 0,
      clientX: 20,
      clientY: 30,
      ...event,
    } as PointerEvent;
    for (const listener of this.listeners.get(type) ?? []) listener(fullEvent);
  }

  asElement(): HTMLElement {
    return this as unknown as HTMLElement;
  }
}

test('canvas click fires for an inside tap, but not an outside release or a drag', () => {
  const target = new MockTarget();
  const clicks: PointerEvent[] = [];
  const release = bindCanvasClickWithoutDrag(target.asElement(), (event) => clicks.push(event), { movementThreshold: 5 });

  target.fire('pointerdown', { clientX: 20, clientY: 30 });
  target.fire('pointerup', { clientX: 20, clientY: 30 });
  assert.equal(clicks.length, 1);

  target.fire('pointerdown', { clientX: 108, clientY: 30 });
  target.fire('pointerup', { clientX: 112, clientY: 30 });
  assert.equal(clicks.length, 1, 'captured/outside pointerup must not invoke picking');

  target.fire('pointerdown', { clientX: 20, clientY: 30 });
  target.fire('pointermove', { clientX: 30, clientY: 30 });
  target.fire('pointerup', { clientX: 30, clientY: 30 });
  assert.equal(clicks.length, 1, 'drag must not invoke picking');

  target.fire('pointerdown', { clientX: 20, clientY: 30 });
  target.fire('pointercancel', { clientX: 20, clientY: 30 });
  target.fire('pointerup', { clientX: 20, clientY: 30 });
  assert.equal(clicks.length, 1, 'cancelled pointer must not invoke picking');

  release();
});
