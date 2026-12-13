import { createInterleavedGeometry } from '../../../src/terra/viewer/viewer-geometry.ts';
import type { StaticAttribute, StaticPrimitive } from '../../../src/terra/gltf/gltf-static-mesh.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
const setStatus = (message: string, state: 'running' | 'pass' | 'fail') => {
  status.textContent = message;
  status.dataset.state = state;
};
const attribute = (componentsPerElement: 3 | 4, values: number[]): StaticAttribute => ({
  values: new Float64Array(values), count: 3, componentsPerElement, componentType: 5121, normalized: true,
});
function colorTriangle(color: StaticAttribute): StaticPrimitive {
  return {
    meshIndex: 0, primitiveIndex: 0, mode: 4,
    positions: new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
    attributes: { COLOR_0: color },
  };
}
async function readPixel(device: GPUDevice, alpha: number, color: StaticAttribute): Promise<Uint8Array> {
  const geometry = createInterleavedGeometry(colorTriangle(color));
  const vertexBuffer = device.createBuffer({
    size: geometry.vertices.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const vertexData = new ArrayBuffer(geometry.vertices.byteLength);
  new Float32Array(vertexData).set(geometry.vertices);
  device.queue.writeBuffer(vertexBuffer, 0, vertexData);
  const target = device.createTexture({
    size: [4, 4, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({ size: 1024, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const shader = device.createShaderModule({ code: `
struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(4) color: vec4<f32>,
}
struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
}
@vertex fn vertexMain(input: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  out.position = vec4<f32>(input.position, 1.0);
  out.color = input.color;
  return out;
}
@fragment fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  return vec4<f32>(0.8, 0.6, 0.4, ${alpha}) * input.color;
}` });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vertexMain', buffers: [{ arrayStride: 64, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
      { shaderLocation: 4, offset: 48, format: 'float32x4' },
    ] }] },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({ colorAttachments: [{
    view: target.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store',
  }] });
  pass.setPipeline(pipeline);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: 256, rowsPerImage: 4 }, [4, 4, 1]);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const pixel = new Uint8Array(readback.getMappedRange()).slice(256 + 2 * 4, 256 + 2 * 4 + 4);
  readback.unmap();
  vertexBuffer.destroy();
  target.destroy();
  readback.destroy();
  return pixel;
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  try {
    const vec4 = attribute(4, Array(3).fill([64 / 255, 128 / 255, 1, 128 / 255]).flat());
    const got4 = await readPixel(device, 0.5, vec4);
    const expected4 = [51, 77, 102, 64];
    got4.forEach((value, index) => {
      if (Math.abs(value - expected4[index]!) > 1) throw new Error(`VEC4 channel ${index}: got ${value}, expected ${expected4[index]}`);
    });
    const vec3 = attribute(3, Array(3).fill([64 / 255, 128 / 255, 1]).flat());
    const got3 = await readPixel(device, 0.5, vec3);
    const expected3 = [51, 77, 102, 128];
    got3.forEach((value, index) => {
      if (Math.abs(value - expected3[index]!) > 1) throw new Error(`VEC3 channel ${index}: got ${value}, expected ${expected3[index]}`);
    });
    setStatus(`PASS · production 64-byte geometry packer + rgba8unorm GPU readback\nVEC4 factor×COLOR_0 = ${[...got4].join(', ')}\nVEC3 implicit alpha one = ${[...got3].join(', ')}`, 'pass');
  } finally {
    device.destroy();
  }
}
setStatus('Running GPU vertex color and alpha readback…', 'running');
void run().catch((error: unknown) => setStatus(`FAIL · ${error instanceof Error ? error.message : String(error)}`, 'fail'));
