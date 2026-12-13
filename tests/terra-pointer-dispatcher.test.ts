import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mat4 } from '../src/math.ts';
import { createTerraPointerDispatcher, type TerraPointerInput, type TerraPointerInputType } from '../src/terra/interaction/pointer-dispatcher.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { pickStaticSceneRay } from '../src/terra/interaction/scene-ray-picking.ts';

const viewport = { x: 20, y: 10, width: 100, height: 100 };
const inverseViewProjection = mat4.create();
const mouse: TerraPointerInput = { pointerId: 1, pointerType: 'mouse', clientX: 70, clientY: 60, button: 0, buttons: 0 };

function interactionFixture() {
  const root = new Node('Root');
  const left = new Node('Left');
  const right = new Node('Right');
  root.add(left).add(right);
  const dispatcher = createTerraPointerDispatcher({
    getCamera: () => ({ viewport, inverseViewProjection }),
    pick: ({ cursor }) => cursor[0]! >= 105 ? null : {
      node: cursor[0]! <= 70 ? left : right,
      hit: cursor[0]!,
    },
  });
  function dispatch(type: TerraPointerInputType, overrides: Partial<TerraPointerInput> = {}): void {
    dispatcher.dispatch(type, { ...mouse, ...overrides });
  }
  return { root, left, right, dispatcher, dispatch };
}

test('screen picking uses the current view and picks the closest triangle', () => {
  const near = new Node('near');
  const far = new Node('far');
  const nodes = new Map([[far.name, far], [near.name, near]]);
  const matrix = mat4.create();
  let queryCount = 0;
  const dispatcher = createTerraPointerDispatcher({
    getCamera: () => ({ viewport, inverseViewProjection: matrix }),
    pick: ({ ray }) => {
      queryCount++;
      const objects = [...nodes.values()].map((node) => ({
        id: node.name, worldMatrix: node.worldMatrix, doubleSided: true, indices: [0, 1, 2],
        positions: [-0.5, -0.5, node === near ? 0.25 : 0.75, 0.5, -0.5, node === near ? 0.25 : 0.75, 0, 0.5, node === near ? 0.25 : 0.75],
      }));
      const hit = pickStaticSceneRay(objects, ray.origin, ray.direction);
      return hit && { node: nodes.get(hit.objectId)!, hit };
    },
  });
  assert.equal(dispatcher.raycast(120, 60), null);
  assert.equal(queryCount, 0);
  const result = dispatcher.raycast(70, 60);
  assert.equal(result?.node, near);
  assert.deepEqual(result?.hit.point, [0, 0, 0.25]);
  matrix[12] = 1;
  assert.equal(dispatcher.raycast(70, 60), null);
  assert.equal(queryCount, 2);
});

test('hover transitions bubble and entering or leaving siblings retains the shared parent', () => {
  const { root, left, right, dispatcher, dispatch } = interactionFixture();
  const route: string[] = [];
  for (const node of [root, left, right]) {
    for (const type of ['pointerover', 'pointerenter', 'pointerout', 'pointerleave'] as const) {
      dispatcher.on(node, type, e => route.push(`${e.type}:${e.currentTarget?.name}:${e.target.name}:${e.relatedTarget?.name ?? '-'}`));
    }
  }
  dispatch('pointermove');
  dispatch('pointermove', { clientX: 80 });
  dispatch('pointerleave');
  assert.deepEqual(route, [
    'pointerover:Left:Left:-', 'pointerover:Root:Left:-',
    'pointerenter:Root:Root:-', 'pointerenter:Left:Left:-',
    'pointerout:Left:Left:Right', 'pointerout:Root:Left:Right', 'pointerleave:Left:Left:Right',
    'pointerover:Right:Right:Left', 'pointerover:Root:Right:Left', 'pointerenter:Right:Right:Left',
    'pointerout:Right:Right:-', 'pointerout:Root:Right:-', 'pointerleave:Right:Right:-', 'pointerleave:Root:Root:-',
  ]);
});

test('a tap targets the released node, bubbles, and supports local propagation control and cleanup', () => {
  const { root, left, dispatcher, dispatch } = interactionFixture();
  const taps: string[] = [];
  const stop = dispatcher.on(left, 'pointertap', e => {
    taps.push(`${e.pointerId}:${e.target.name}:${e.hit}`);
    e.stopPropagation();
  });
  dispatcher.on(left, 'pointertap', () => taps.push('same node'));
  dispatcher.on(root, 'pointertap', () => taps.push('parent'));
  dispatcher.onView('pointertap', e => taps.push(`view:${e.currentTarget}`));
  dispatch('pointerdown', { pointerType: 'touch', buttons: 1 });
  dispatch('pointerup', { pointerType: 'touch', clientX: 67 });
  stop();
  dispatch('pointerdown', { buttons: 1 });
  dispatch('pointerup');
  assert.deepEqual(taps, ['1:Left:67', 'same node', 'same node', 'parent', 'view:null']);
});

test('drag distance, different release node, cancel, and reset prevent taps independently for each pointer', () => {
  const { left, dispatcher, dispatch } = interactionFixture();
  const route: string[] = [];
  for (const type of ['pointerupoutside', 'pointertap', 'pointercancel'] as const) {
    dispatcher.on(left, type, e => route.push(`${e.type}:${e.pointerId}:${e.relatedTarget?.name ?? '-'}`));
  }
  dispatch('pointerdown');
  dispatch('pointerdown', { pointerId: 2 });
  dispatch('pointermove', { clientX: 62 });
  dispatch('pointerup');
  dispatch('pointerup', { pointerId: 2 });
  dispatch('pointerdown');
  dispatch('pointerup', { clientX: 80 });
  dispatch('pointerdown');
  dispatch('pointercancel');
  dispatch('pointerup');
  dispatch('pointerdown');
  dispatcher.on(left, 'pointerup', () => dispatcher.reset());
  dispatch('pointerup');
  assert.deepEqual(route, ['pointertap:2:-', 'pointerupoutside:1:Right', 'pointercancel:1:-']);
});

test('canvas attachment releases a press outside the canvas and detachment removes state and listeners', () => {
  const { left, dispatcher } = interactionFixture();
  const owner = new EventTarget();
  const canvas = Object.assign(new EventTarget(), { ownerDocument: owner });
  const detach = dispatcher.attach(canvas as unknown as HTMLCanvasElement);
  const route: string[] = [];
  dispatcher.on(left, 'pointerdown', e => route.push(e.nativeEvent!.type));
  dispatcher.on(left, 'pointerupoutside', e => route.push(e.type));
  dispatcher.on(left, 'pointertap', e => route.push(e.type));
  const emit = (target: EventTarget, type: string) => target.dispatchEvent(Object.assign(new Event(type), mouse));
  emit(canvas, 'pointerdown');
  emit(owner, 'pointerup');
  emit(canvas, 'pointerdown');
  detach();
  emit(canvas, 'pointerup');
  emit(canvas, 'pointerdown');
  emit(canvas, 'pointerup');
  assert.deepEqual(route, ['pointerdown', 'pointerupoutside', 'pointerdown']);
});
