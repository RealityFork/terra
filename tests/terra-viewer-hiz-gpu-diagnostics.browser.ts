import { createViewerHiZIndirectDrawFilter } from '../src/terra/viewer/geometry/viewer-hiz-indirect.ts';
import { createViewerHiZGpuDiagnostics } from '../src/terra/viewer/geometry/viewer-hiz-gpu-diagnostics.ts';

const output = document.querySelector<HTMLElement>('#result');
if (!output) throw new Error('Missing #result');

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function makeBuffer(device: GPUDevice, bytes: ArrayBufferView, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
  const buffer = device.createBuffer({ label, size: bytes.byteLength, usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  buffer.unmap();
  return buffer;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  output!.textContent = 'Requesting GPU…';
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let target: GPUTexture | undefined;
  let filter: Awaited<ReturnType<typeof createViewerHiZIndirectDrawFilter>> | undefined;
  let diagnostics: Awaited<ReturnType<typeof createViewerHiZGpuDiagnostics>> | undefined;
  try {
    const visibility = makeBuffer(
      device,
      new Uint32Array([0, 1, 0]),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      'diagnostic fixture visibility flags',
    );
    buffers.push(visibility);
    filter = await createViewerHiZIndirectDrawFilter(device, visibility, [
      { indexCount: 3, firstIndex: 0 },
      { indexCount: 6, firstIndex: 3 },
      { indexCount: 12, firstIndex: 9 },
    ]);
    diagnostics = await createViewerHiZGpuDiagnostics(device, {
      clusterCount: 3,
      maxReadbackSlots: 1,
      maxTotalReadbackBytes: 1024,
    });

    const vertices = makeBuffer(device, new Float32Array([-0.7, -0.7, 0.7, -0.7, 0, 0.7]), GPUBufferUsage.VERTEX, 'fixture triangle');
    const indices = makeBuffer(device, new Uint16Array([
      0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
      0, // upload padding only; indexed-indirect ranges still end at index 20
    ]), GPUBufferUsage.INDEX, 'fixture index ranges');
    buffers.push(vertices, indices);
    const shader = device.createShaderModule({
      label: 'Hi-Z diagnostics fixture receiver shader',
      code: `
        struct VOut { @builtin(position) position: vec4<f32> };
        @vertex fn vs(@location(0) p: vec2<f32>) -> VOut {
          var out: VOut;
          out.position = vec4<f32>(p, 0.5, 1.0);
          return out;
        }
        @fragment fn fs() -> @location(0) vec4<f32> {
          return vec4<f32>(0.2, 0.7, 0.4, 1.0);
        }
      `,
    });
    const pipeline = device.createRenderPipeline({
      label: 'Hi-Z diagnostics fixture receiver pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    target = device.createTexture({
      label: 'Hi-Z diagnostics fixture receiver target',
      size: [4, 4],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const encoder = device.createCommandEncoder({ label: 'Hi-Z diagnostics real indirect frame' });
    filter.encode(encoder);
    const ticket = diagnostics.encode(encoder, filter.commandsBuffer);
    assert(ticket !== undefined, 'diagnostic slot should be available');
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setVertexBuffer(0, vertices);
    pass.setIndexBuffer(indices, 'uint16');
    pass.drawIndexedIndirect(filter.commandsBuffer, 0);
    pass.drawIndexedIndirect(filter.commandsBuffer, 20);
    pass.drawIndexedIndirect(filter.commandsBuffer, 40);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const completion = device.queue.onSubmittedWorkDone();
    const sample = await ticket.collectAfterSubmission(completion);

    assert(sample.clusterCount === 3, 'expected three commands');
    assert(sample.visibleClusterCount === 2, 'expected two visible commands, got ' + sample.visibleClusterCount);
    assert(sample.culledClusterCount === 1, 'expected one culled command, got ' + sample.culledClusterCount);
    assert(sample.submittedTriangleCount === 5, 'expected 5 submitted triangles, got ' + sample.submittedTriangleCount);
    output!.textContent = JSON.stringify({
      status: 'PASS',
      visibleClusters: sample.visibleClusterCount,
      culledClusters: sample.culledClusterCount,
      submittedTriangles: sample.submittedTriangleCount,
      readbackLatencyMs: sample.readbackMs,
      note: 'Counts came from copied GPU-produced indirect arguments; readback was collected asynchronously after queue submission.',
    }, null, 2);
  } finally {
    diagnostics?.dispose();
    filter?.dispose();
    target?.destroy();
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* continue fixture cleanup */ }
    }
    device.destroy();
  }
}

void run().catch(error => {
  output!.textContent = JSON.stringify({
    status: 'FAIL',
    error: error instanceof Error ? error.stack ?? error.message : String(error),
  }, null, 2);
});
