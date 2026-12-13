import { createGltfRealtimeSkinningRibbonDemo } from './support/terra/fixtures/gltf-realtime-skinning-demo.ts';

export async function runRealtimeSkinningReadbackTest(canvas: HTMLCanvasElement): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  try {
    const demo = await createGltfRealtimeSkinningRibbonDemo(device, canvas, navigator.gpu.getPreferredCanvasFormat());
    try {
      const result = await demo.verifyAgainstCpuReference();
      if (result.maxPositionError > 2e-4 || result.maxNormalError > 2e-4) {
        throw new Error('GPU outputs exceeded CPU reference tolerance');
      }
      return `PASS: ${demo.stats.vertexCount} vertices / ${demo.stats.triangleCount} triangles; max position error ${result.maxPositionError.toExponential(2)}, max normal error ${result.maxNormalError.toExponential(2)}.`;
    } finally {
      demo.dispose();
    }
  } finally {
    device.destroy();
  }
}
