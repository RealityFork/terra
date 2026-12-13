import {
  createTerraPointerDispatcher, type Node, type TerraStaticGlbRenderer,
  type TerraStaticGlbRendererPickHit,
} from '@realityfork/terra/render';

/** For one opaque static view. The host maps the picked instance to an application node. */
export function attachTapSelection(
  canvas: HTMLCanvasElement, renderer: TerraStaticGlbRenderer,
  inverseViewProjection: () => ArrayLike<number>,
  nodeFor: (hit: TerraStaticGlbRendererPickHit) => Node | undefined,
  select: (node: Node) => void,
) {
  const dispatcher = createTerraPointerDispatcher<TerraStaticGlbRendererPickHit>({
    getCamera: () => {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      return { viewport: rect, inverseViewProjection: inverseViewProjection() };
    },
    pick: ({ ray }) => {
      const hit = renderer.pickRay(ray.origin, ray.direction);
      if (!hit) return null;
      const node = nodeFor(hit);
      return node && { node, hit };
    },
  });
  const detach = dispatcher.attach(canvas);
  const unsubscribe = dispatcher.onView('pointertap', event => select(event.target));
  return {
    reset: dispatcher.reset,
    dispose() { unsubscribe(); detach(); },
  };
}
