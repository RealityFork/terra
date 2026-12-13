import { DEPTH_FORMAT } from './static-renderer-extension-pipelines.ts';

export function createStaticRendererDepthTargetOwner(
  device: GPUDevice, waitForSafeGpuRetirement: () => Promise<void>, sampled = false,
) {
  let active: { texture: GPUTexture; view: GPUTextureView } | undefined;

  return {
    attachment(width: number, height: number): GPUTextureView {
      if (active?.texture.width === width && active.texture.height === height) return active.view;

      const texture = device.createTexture({
        label: 'Terra static renderer depth',
        size: [width, height],
        format: DEPTH_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | (sampled ? GPUTextureUsage.TEXTURE_BINDING : 0),
      });
      let view: GPUTextureView;
      try {
        view = texture.createView();
      } catch (error) {
        try { texture.destroy(); } catch { /* Preserve the view creation error. */ }
        throw error;
      }

      const previous = active;
      active = { texture, view };
      if (previous) {
        void waitForSafeGpuRetirement().then(() => previous.texture.destroy()).catch(() => undefined);
      }
      return view;
    },
    /** The renderer has already waited for the last frame or confirmed device loss. */
    dispose(): void {
      const previous = active;
      active = undefined;
      try { previous?.texture.destroy(); } catch { /* Device may already be lost. */ }
    },
  };
}
