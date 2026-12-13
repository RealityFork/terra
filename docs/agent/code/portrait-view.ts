import type { TerraStaticGlbRenderer, TerraStaticGlbRendererFrame } from '@realityfork/terra/render';

/** Use the SDR direct path. Set the secondary camera aspect to 1. */
export function createPortraitView(renderer: TerraStaticGlbRenderer, size = 192) {
  const target = renderer.createRenderTarget(size, size);
  return {
    draw(main: TerraStaticGlbRendererFrame, portrait: TerraStaticGlbRendererFrame) {
      renderer.render(portrait, { target });
      renderer.render(main, {
        sprites: { hud: [{ texture: target, position: [16, 16], size: [size, size] }] },
      });
    },
    dispose: () => target.dispose(),
  };
}
