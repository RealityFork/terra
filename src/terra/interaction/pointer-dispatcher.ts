import { createCursorWorldRay, type CursorRayInput, type CursorRayViewport, type WorldRay } from './cursor-ray.ts';
import type { Node } from '../scene/scene-graph.ts';

export type TerraPointerInputType = 'pointerdown' | 'pointermove' | 'pointerup' | 'pointerleave' | 'pointercancel';
export type TerraPointerEventType = TerraPointerInputType | 'pointerover' | 'pointerout' | 'pointerenter' | 'pointertap' | 'pointerupoutside';

export interface TerraPointerInput {
  readonly pointerId: number;
  readonly pointerType: string;
  readonly clientX: number;
  readonly clientY: number;
  readonly button: number;
  readonly buttons: number;
  readonly nativeEvent?: PointerEvent;
}

export interface TerraPointerCamera {
  /** Active view in the same CSS-pixel space as clientX and clientY. */
  readonly viewport: CursorRayViewport;
  readonly inverseViewProjection: ArrayLike<number>;
}

export interface TerraPointerHit<Hit> {
  /** The picked scene node, whose ancestors receive bubbling events. */
  readonly node: Node;
  readonly hit: Hit;
}

export interface TerraPointerEvent<Hit> extends TerraPointerInput {
  readonly type: TerraPointerEventType;
  readonly target: Node;
  /** Null when delivered to a view listener registered through onView. */
  readonly currentTarget: Node | null;
  readonly relatedTarget: Node | null;
  /** Hover exits, outside releases and cancels retain the previous hit. */
  readonly hit: Hit;
  stopPropagation(): void;
}

export interface TerraPointerDispatcherOptions<Hit> {
  /** Read the camera in use at the time of each query. Null means no active view. */
  getCamera(): TerraPointerCamera | null | undefined;
  /** Return the nearest eligible hit using the supplied camera ray or cursor. */
  pick(input: CursorRayInput & { readonly ray: WorldRay }): TerraPointerHit<Hit> | null | undefined;
  /** Maximum tap movement in CSS pixels. Defaults to 5. */
  readonly movementThreshold?: number;
}

type Listener<Hit> = (event: TerraPointerEvent<Hit>) => void;
type ListenerMap<Hit> = Map<TerraPointerEventType, Set<Listener<Hit>>>;
type Route<Hit> = TerraPointerHit<Hit> & { readonly path: readonly Node[] };

interface Press<Hit> {
  readonly route: Route<Hit>;
  readonly x: number;
  readonly y: number;
  readonly button: number;
  moved: boolean;
}

/**
 * Routes synchronous picking results to scene nodes. Pick eligibility, visibility
 * and material coverage are governed by the supplied picker. Call reset() after
 * replacing the scene to discard outstanding hover and press state.
 */
export function createTerraPointerDispatcher<Hit>(options: TerraPointerDispatcherOptions<Hit>) {
  const threshold = options.movementThreshold ?? 5;
  if (!Number.isFinite(threshold) || threshold < 0) {
    throw new RangeError('movementThreshold must be a finite non-negative number');
  }

  const nodeListeners = new WeakMap<Node, ListenerMap<Hit>>();
  const viewListeners: ListenerMap<Hit> = new Map();
  const hover = new Map<number, Route<Hit>>();
  const presses = new Map<number, Press<Hit>>();
  let detachCanvas: (() => void) | undefined;
  let generation = 0;

  function subscribe(listeners: ListenerMap<Hit>, type: TerraPointerEventType, listener: Listener<Hit>): () => void {
    const group = listeners.get(type) ?? new Set();
    listeners.set(type, group);
    group.add(listener);
    return () => { group.delete(listener); };
  }

  function raycast(clientX: number, clientY: number): TerraPointerHit<Hit> | null {
    const camera = options.getCamera();
    if (!camera || !Number.isFinite(clientX) || !Number.isFinite(clientY)) return null;
    const { viewport, inverseViewProjection } = camera;
    if (!(viewport.width > 0 && viewport.height > 0) ||
        clientX < viewport.x || clientY < viewport.y ||
        clientX >= viewport.x + viewport.width || clientY >= viewport.y + viewport.height) return null;
    const input: CursorRayInput = { cursor: [clientX, clientY], viewport, inverseViewProjection };
    return options.pick({ ...input, ray: createCursorWorldRay(input) }) ?? null;
  }

  function routeAt(input: TerraPointerInput): Route<Hit> | undefined {
    const hit = raycast(input.clientX, input.clientY);
    if (!hit) return;
    const path: Node[] = [];
    for (let node: Node | null = hit.node; node; node = node.parent) path.push(node);
    return { ...hit, path };
  }

  function emit(
    type: TerraPointerEventType, route: Route<Hit>, input: TerraPointerInput,
    relatedTarget: Node | null = null,
  ): void {
    let stopped = false;
    const revision = generation;
    const { pointerId, pointerType, clientX, clientY, button, buttons, nativeEvent } = input;
    const event = {
      pointerId, pointerType, clientX, clientY, button, buttons, nativeEvent,
      type, target: route.node, relatedTarget, hit: route.hit,
      stopPropagation() { stopped = true; },
    };
    const notify = (currentTarget: Node | null, listeners: ListenerMap<Hit> | undefined): void => {
      const group = listeners?.get(type);
      if (!group?.size) return;
      const delivered = { ...event, currentTarget };
      for (const listener of [...group]) if (group.has(listener)) listener(delivered);
    };
    for (const node of route.path) {
      notify(node, nodeListeners.get(node));
      if (stopped || revision !== generation) return;
    }
    notify(null, viewListeners);
  }

  function updateHover(input: TerraPointerInput, next?: Route<Hit>): void {
    const revision = generation;
    const prior = hover.get(input.pointerId);
    if (next) hover.set(input.pointerId, next);
    else hover.delete(input.pointerId);

    const changedNode = prior?.node !== next?.node;
    if (prior) {
      if (changedNode) emit('pointerout', prior, input, next?.node);
      for (const node of prior.path) {
        if (revision !== generation) return;
        if (!next?.path.includes(node)) {
          emit('pointerleave', { node, path: [node], hit: prior.hit }, input, next?.node);
        }
      }
    }
    if (next && revision === generation) {
      if (changedNode) emit('pointerover', next, input, prior?.node);
      for (const node of next.path.slice().reverse()) {
        if (revision !== generation) return;
        if (!prior?.path.includes(node)) {
          emit('pointerenter', { node, path: [node], hit: next.hit }, input, prior?.node);
        }
      }
    }
  }

  function dispatch(type: TerraPointerInputType, input: TerraPointerInput): void {
    const { pointerId, clientX, clientY, button } = input;
    const revision = generation;
    const press = presses.get(pointerId);
    if (press && Math.hypot(clientX - press.x, clientY - press.y) > threshold) press.moved = true;
    if (type === 'pointercancel') {
      presses.delete(pointerId);
      const route = press?.route ?? hover.get(pointerId);
      if (route) emit(type, route, input);
      updateHover(input);
      return;
    }
    if (type === 'pointerleave') {
      updateHover(input);
      return;
    }

    const route = routeAt(input);
    if (revision !== generation) return;
    if (type === 'pointerdown') {
      if (route) presses.set(pointerId, { route, x: clientX, y: clientY, button, moved: false });
      else presses.delete(pointerId);
    } else if (type === 'pointerup') {
      presses.delete(pointerId);
    }

    if (input.pointerType !== 'touch') updateHover(input, route);
    if (revision !== generation) return;
    if (route) emit(type, route, input);
    if (type === 'pointerup' && press && revision === generation) {
      if (!route || route.node !== press.route.node) {
        emit('pointerupoutside', press.route, input, route?.node);
      } else if (!press.moved && button === press.button) {
        emit('pointertap', route, input);
      }
    }
  }

  function reset(): void {
    generation++;
    hover.clear();
    presses.clear();
  }

  function attach(canvas: HTMLCanvasElement): () => void {
    detachCanvas?.();
    const owner = canvas.ownerDocument;
    function toInput(nativeEvent: PointerEvent): TerraPointerInput {
      const { pointerId, pointerType, clientX, clientY, button, buttons } = nativeEvent;
      return { pointerId, pointerType, clientX, clientY, button, buttons, nativeEvent };
    }
    const handle = (event: PointerEvent): void => {
      dispatch(event.type as TerraPointerInputType, toInput(event));
    };
    const cancel = (event: PointerEvent): void => { dispatch('pointercancel', toInput(event)); };
    const upOutside = (event: PointerEvent): void => {
      if (event.composedPath().includes(canvas)) return;
      const press = presses.get(event.pointerId);
      if (!press) return;
      presses.delete(event.pointerId);
      const revision = generation;
      const input = toInput(event);
      updateHover(input);
      if (revision === generation) emit('pointerupoutside', press.route, input);
    };
    const cancelOutside = (event: PointerEvent): void => {
      if (!event.composedPath().includes(canvas) && presses.has(event.pointerId)) cancel(event);
    };
    const lostCapture = (event: PointerEvent): void => {
      if (presses.has(event.pointerId)) cancel(event);
    };
    const types: readonly TerraPointerInputType[] = ['pointerdown', 'pointermove', 'pointerup', 'pointerleave', 'pointercancel'];
    for (const type of types) canvas.addEventListener(type, handle);
    canvas.addEventListener('lostpointercapture', lostCapture);
    owner.addEventListener('pointerup', upOutside, true);
    owner.addEventListener('pointercancel', cancelOutside, true);
    const detach = () => {
      if (detachCanvas !== detach) return;
      for (const type of types) canvas.removeEventListener(type, handle);
      canvas.removeEventListener('lostpointercapture', lostCapture);
      owner.removeEventListener('pointerup', upOutside, true);
      owner.removeEventListener('pointercancel', cancelOutside, true);
      detachCanvas = undefined;
      reset();
    };
    detachCanvas = detach;
    return detach;
  }

  return {
    on(node: Node, type: TerraPointerEventType, listener: Listener<Hit>): () => void {
      const listeners = nodeListeners.get(node) ?? new Map();
      nodeListeners.set(node, listeners);
      return subscribe(listeners, type, listener);
    },
    onView(type: TerraPointerEventType, listener: Listener<Hit>): () => void {
      return subscribe(viewListeners, type, listener);
    },
    raycast,
    dispatch,
    attach,
    reset,
  };
}
