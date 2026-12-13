import {
  createGltfGpuMorphDeformer,
  type GltfGpuMorphSource,
} from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import {
  createGltfGpuMorphPntFailClosedGate,
} from '../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts';
import {
  createGltfGpuMorphTangentDeformer,
  type GltfMorphTangentSource,
} from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function readFrame(
  device: GPUDevice,
  gate: Awaited<ReturnType<typeof createGltfGpuMorphPntFailClosedGate>>,
  positionNormalWeights: number[],
  tangentWeights: number[],
  renderPipeline: GPURenderPipeline,
  indexBuffer: GPUBuffer,
  target: GPUTexture,
): Promise<{ instanceCount: number; centerPixel: number[]; tangentHandedness: number[] }> {
  const renderPass: GPURenderPassDescriptor = {
    colorAttachments: [{
      view: target.createView(),
      loadOp: 'clear',
      storeOp: 'store',
      clearValue: { r: 1, g: 0, b: 0, a: 1 },
    }],
  };
  gate.submitFrame(positionNormalWeights, tangentWeights, renderPass, (pass, buffers) => {
    pass.setPipeline(renderPipeline);
    pass.setVertexBuffer(0, buffers.positions);
    pass.setVertexBuffer(1, buffers.normals);
    pass.setVertexBuffer(2, buffers.tangents);
    pass.setIndexBuffer(indexBuffer, 'uint16');
  });

  const argsReadback = device.createBuffer({ size: 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const pixelsReadback = device.createBuffer({ size: 16 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const tangentReadback = device.createBuffer({ size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder({ label: 'PNT gate fixture setup readback' });
  encoder.copyBufferToBuffer(gate.indirectArgsBuffer, 0, argsReadback, 0, 20);
  encoder.copyBufferToBuffer(gate.drawBuffers.tangents, 0, tangentReadback, 0, 48);
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: pixelsReadback, bytesPerRow: 256, rowsPerImage: 16 },
    { width: 16, height: 16 },
  );
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    argsReadback.mapAsync(GPUMapMode.READ),
    pixelsReadback.mapAsync(GPUMapMode.READ),
    tangentReadback.mapAsync(GPUMapMode.READ),
  ]);
  const args = new Uint32Array(argsReadback.getMappedRange().slice(0));
  const pixels = new Uint8Array(pixelsReadback.getMappedRange().slice(0));
  const tangentValues = new Float32Array(tangentReadback.getMappedRange().slice(0));
  const centerOffset = 8 * 256 + 8 * 4;
  const result = {
    instanceCount: args[1]!,
    centerPixel: Array.from(pixels.slice(centerOffset, centerOffset + 4)),
    tangentHandedness: [tangentValues[3]!, tangentValues[7]!, tangentValues[11]!],
  };
  argsReadback.unmap();
  pixelsReadback.unmap();
  tangentReadback.unmap();
  argsReadback.destroy();
  pixelsReadback.destroy();
  tangentReadback.destroy();
  return result;
}

async function run(): Promise<void> {
  const output = document.querySelector<HTMLElement>('#result');
  assert(output, 'Missing #result element');
  const gpu = navigator.gpu;
  if (!gpu) {
    output.textContent = 'SKIP: WebGPU is unavailable.';
    return;
  }
  const adapter = await gpu.requestAdapter();
  if (!adapter) {
    output.textContent = 'SKIP: no WebGPU adapter.';
    return;
  }
  const device = await adapter.requestDevice();
  let positionNormal: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  let tangent: Awaited<ReturnType<typeof createGltfGpuMorphTangentDeformer>> | undefined;
  let gate: Awaited<ReturnType<typeof createGltfGpuMorphPntFailClosedGate>> | undefined;
  let target: GPUTexture | undefined;
  let indexBuffer: GPUBuffer | undefined;
  try {
    const pnSource: GltfGpuMorphSource = {
      positions: new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      targets: [{
        positionDeltas: new Float32Array([3e38, 0, 0, 0, 0, 0, 0, 0, 0]),
      }],
    };
    const tangentSource: GltfMorphTangentSource = {
      tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, -1, 1, 0, 0, 1]),
      targets: [new Float32Array([-1, 0, 0, 0, 0, 0, 0, 0, 0])],
    };
    positionNormal = await createGltfGpuMorphDeformer(device, pnSource);
    tangent = await createGltfGpuMorphTangentDeformer(device, tangentSource);
    gate = await createGltfGpuMorphPntFailClosedGate(device, positionNormal, tangent, {
      drawArgs: { indexCount: 3 },
    });
    indexBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
    new Uint16Array(indexBuffer.getMappedRange()).set([0, 1, 2]);
    indexBuffer.unmap();
    target = device.createTexture({
      size: { width: 16, height: 16 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const shader = device.createShaderModule({
      code: `
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) normalZ: f32,
  @location(1) handedness: f32,
};
@vertex
fn vs(
  @location(0) position: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) tangent: vec4<f32>,
) -> VertexOut {
  var out: VertexOut;
  out.position = position;
  out.normalZ = normal.z;
  out.handedness = tangent.w;
  return out;
}
@fragment
fn fs(input: VertexOut) -> @location(0) vec4<f32> {
  if (input.normalZ > 0.99) {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
  }
  return vec4<f32>(0.0, 0.0, 1.0, 1.0);
}
`,
    });
    const renderPipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [0, 1, 2].map((shaderLocation) => ({
          arrayStride: 16,
          attributes: [{ shaderLocation, offset: 0, format: 'float32x4' }],
        })),
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });

    const safe = await readFrame(device, gate, [0], [0], renderPipeline, indexBuffer, target);
    assert(safe.instanceCount === 1, 'safe frame must draw one instance');
    assert(safe.centerPixel[1] === 255, 'safe frame must shade the center green; got ' + safe.centerPixel.join(','));
    assert(safe.tangentHandedness.join(',') === '1,-1,1', 'TANGENT output must preserve per-vertex handedness; got ' + safe.tangentHandedness.join(','));

    const invalidPosition = await readFrame(device, gate, [2], [0], renderPipeline, indexBuffer, target);
    assert(invalidPosition.instanceCount === 0, 'POSITION overflow must suppress the full draw');
    assert(invalidPosition.centerPixel[0] === 255, 'suppressed POSITION frame must remain clear red');

    const invalidTangent = await readFrame(device, gate, [0], [1], renderPipeline, indexBuffer, target);
    assert(invalidTangent.instanceCount === 0, 'zero TANGENT must suppress the full draw');
    assert(invalidTangent.centerPixel[0] === 255, 'suppressed TANGENT frame must remain clear red');

    const recovered = await readFrame(device, gate, [0], [0], renderPipeline, indexBuffer, target);
    assert(recovered.instanceCount === 1, 'valid recovery must draw one instance');
    assert(recovered.centerPixel[1] === 255, 'valid recovery must shade the center green');
    output.textContent = 'PASS: safe draw, POSITION fail-closed, TANGENT fail-closed, and recovery. Fixture-only readbacks; no frame-path CPU readback.';
  } finally {
    gate?.dispose();
    tangent?.dispose();
    positionNormal?.dispose();
    indexBuffer?.destroy();
    target?.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  const output = document.querySelector<HTMLElement>('#result');
  if (output) output.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
