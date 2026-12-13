/// <reference types="@webgpu/types" preserve="true" />

/** Acquire the actual canvas backend. The caller owns the device or GL renderer. */
export async function requestTerraBrowserGraphics(
  canvas: HTMLCanvasElement,
  options: {
    deviceDescriptor?: (adapter: GPUAdapter) => GPUDeviceDescriptor;
    webglAttributes?: WebGLContextAttributes;
    signal?: AbortSignal;
  } = {},
) {
  const check = () => {
    if (options.signal?.aborted) throw new DOMException('Graphics initialization aborted', 'AbortError');
  };
  check();
  let gpuFailure: unknown;
  let device: GPUDevice | undefined;
  try {
    const adapter = await navigator.gpu?.requestAdapter({ featureLevel: 'compatibility' });
    check();
    if (adapter) {
      device = await adapter.requestDevice(options.deviceDescriptor?.(adapter));
      check();
      const context = canvas.getContext('webgpu');
      if (context) return { backend: 'webgpu' as const, context, device };
    }
  } catch (error) {
    gpuFailure = error;
  }
  device?.destroy();
  check();
  const context = canvas.getContext('webgl2', options.webglAttributes);
  if (context) return { backend: 'webgl2' as const, context };
  throw new Error('Could not create a WebGPU or WebGL 2 context', { cause: gpuFailure });
}
