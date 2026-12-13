import {
  createGltfGpuMorphPntOrthogonalizedInstance,
  type GltfGpuMorphPntOrthogonalizedInstance,
} from '../src/terra/gltf/animation/gltf-morph-pnt-orthogonalized-instance.ts';

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function near(actual: number, expected: number, tolerance: number, label: string): void {
  assert(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    label + ': expected ' + expected + ', got ' + actual);
}

const vertexCount = 3;
const positions = new Float32Array([
  -0.8, -0.8, 0,
  0.8, -0.8, 0,
  0, 0.8, 0,
]);
const normals = new Float32Array([
  0, 0, 1,
  0, 0, 1,
  0, 0, 1,
]);
const tangentData = new Float32Array([
  1, 1, 0, -1,
  1, 1, 0, -1,
  1, 1, 0, -1,
]);
const pntSource = {
  positions,
  normals,
  targets: [
    {
      positionDeltas: new Float32Array(9),
      normalDeltas: new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]),
    },
    {
      positionDeltas: new Float32Array(9),
      normalDeltas: new Float32Array(9),
    },
  ],
};
const tangentSource = {
  tangents: tangentData,
  targets: [
    new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    new Float32Array([-1, -1, 1, -1, -1, 1, -1, -1, 1]),
  ],
};

interface FrameReadback {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly tangents: Float32Array;
  readonly indexCount: number;
  readonly instanceCount: number;
  readonly pixel: number[];
}
async function readFrame(
  device: GPUDevice,
  instance: GltfGpuMorphPntOrthogonalizedInstance,
  color: GPUTexture,
): Promise<FrameReadback> {
  const streamBytes = vertexCount * 16;
  const argsOffset = streamBytes * 3;
  const pixelOffset = 256;
  const readback = device.createBuffer({
    label: 'combined PNT setup readback',
    size: pixelOffset + 4 * 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder({ label: 'combined PNT setup-only readback' });
  encoder.copyBufferToBuffer(instance.drawBuffers.positions, 0, readback, 0, streamBytes);
  encoder.copyBufferToBuffer(instance.drawBuffers.normals, 0, readback, streamBytes, streamBytes);
  encoder.copyBufferToBuffer(instance.drawBuffers.tangents, 0, readback, streamBytes * 2, streamBytes);
  encoder.copyBufferToBuffer(instance.indirectArgsBuffer, 0, readback, argsOffset, 20);
  encoder.copyTextureToBuffer(
    { texture: color },
    { buffer: readback, offset: pixelOffset, bytesPerRow: 256, rowsPerImage: 4 },
    { width: 4, height: 4 },
  );
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(readback.getMappedRange().slice(0));
  const result: FrameReadback = {
    positions: new Float32Array(bytes.slice(0, streamBytes).buffer),
    normals: new Float32Array(bytes.slice(streamBytes, streamBytes * 2).buffer),
    tangents: new Float32Array(bytes.slice(streamBytes * 2, argsOffset).buffer),
    indexCount: new DataView(bytes.buffer).getUint32(argsOffset, true),
    instanceCount: new DataView(bytes.buffer).getUint32(argsOffset + 4, true),
    pixel: Array.from(bytes.slice(pixelOffset + 2 * 256 + 2 * 4, pixelOffset + 2 * 256 + 2 * 4 + 4)),
  };
  readback.unmap();
  readback.destroy();
  return result;
}
function checkFrame(frame: FrameReadback, shouldDraw: boolean, label: string): void {
  assert(frame.indexCount === 3, label + ': indirect indexCount must remain 3');
  assert(frame.instanceCount === (shouldDraw ? 1 : 0), label + ': indirect gate instanceCount mismatch');
  if (shouldDraw) {
    const diagnostic = JSON.stringify({
      pixel: frame.pixel,
      instanceCount: frame.instanceCount,
      normal0: Array.from(frame.normals.slice(0, 4)),
      tangent0: Array.from(frame.tangents.slice(0, 4)),
    });
    assert(frame.pixel[1]! > 180 && frame.pixel[0]! < 80,
      label + ': expected green orthogonal frame pixel; actual=' + diagnostic);
  } else {
    assert(frame.pixel[0]! < 20 && frame.pixel[1]! < 20 && frame.pixel[2]! < 20,
      label + ': invalid tangent frame should produce clear-only output');
  }
}

async function run(): Promise<void> {
  const output = document.querySelector<HTMLElement>('#result');
  assert(output, 'Missing result element');
  if (!navigator.gpu) {
    output.textContent = 'SKIP: WebGPU is unavailable.';
    output.className = 'skip';
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    output.textContent = 'SKIP: no WebGPU adapter.';
    output.className = 'skip';
    return;
  }
  const device = await adapter.requestDevice();
  let instance: GltfGpuMorphPntOrthogonalizedInstance | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let color: GPUTexture | undefined;
  try {
    instance = await createGltfGpuMorphPntOrthogonalizedInstance(device, pntSource, tangentSource, {
      drawArgs: { indexCount: 3 },
    });
    indexBuffer = device.createBuffer({
      label: 'three vertex triangle indices',
      size: 8,
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint16Array(indexBuffer.getMappedRange()).set([0, 1, 2]);
    indexBuffer.unmap();
    color = device.createTexture({
      size: { width: 4, height: 4 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const module = device.createShaderModule({ code: `
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) tangent: vec3<f32>,
  @location(2) handedness: f32,
};
@vertex
fn vs(
  @location(0) position: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) tangent: vec4<f32>,
) -> VertexOut {
  var out: VertexOut;
  out.position = position;
  out.normal = normal.xyz;
  out.tangent = tangent.xyz;
  out.handedness = tangent.w;
  return out;
}
@fragment
fn fs(input: VertexOut) -> @location(0) vec4<f32> {
  let orthogonal = abs(dot(normalize(input.normal), normalize(input.tangent))) < 0.01;
  if (orthogonal && input.handedness < -0.99) { return vec4<f32>(0.1, 0.9, 0.2, 1.0); }
  return vec4<f32>(0.9, 0.1, 0.1, 1.0);
}
` });
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });

    const samples = [
      { weights: [1, 0], valid: true, label: 'morphed non-orthogonal frame corrected' },
      { weights: [0, 1], valid: false, label: 'parallel tangent suppressed by frame status' },
      { weights: [1, 0], valid: true, label: 'safe frame recovered after invalid pose' },
    ];
    const frames: FrameReadback[] = [];
    for (const sample of samples) {
      instance.submitFrame(sample.weights, {
        colorAttachments: [{
          view: color.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      }, (pass, buffers) => {
        pass.setPipeline(pipeline);
        pass.setVertexBuffer(0, buffers.positions);
        pass.setVertexBuffer(1, buffers.normals);
        pass.setVertexBuffer(2, buffers.tangents);
        pass.setIndexBuffer(indexBuffer!, 'uint16');
      });
      const frame = await readFrame(device, instance, color);
      checkFrame(frame, sample.valid, sample.label);
      frames.push(frame);
    }

    const valid = frames[0]!;
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const at = vertex * 4;
      near(valid.normals[at]!, 0, 2e-5, 'normal.x');
      near(valid.normals[at + 1]!, Math.SQRT1_2, 2e-5, 'normal.y');
      near(valid.normals[at + 2]!, Math.SQRT1_2, 2e-5, 'normal.z');
      near(valid.tangents[at]!, 1, 2e-5, 'orthogonal tangent.x');
      near(valid.tangents[at + 1]!, 0, 2e-5, 'orthogonal tangent.y');
      near(valid.tangents[at + 2]!, 0, 2e-5, 'orthogonal tangent.z');
      near(valid.tangents[at + 3]!, -1, 0, 'tangent handedness');
    }
    for (let i = 0; i < frames[1]!.tangents.length; i += 4) {
      near(frames[1]!.tangents[i]!, 0, 0, 'invalid tangent safe zero x');
      near(frames[1]!.tangents[i + 1]!, 0, 0, 'invalid tangent safe zero y');
      near(frames[1]!.tangents[i + 2]!, 0, 0, 'invalid tangent safe zero z');
    }
    output.textContent = 'PASS: non-orthogonal morph output is Gram–Schmidt corrected; a parallel tangent sets status and suppresses drawIndirect; next valid pose recovers. Three setup-only readbacks; no runtime readback.';
    output.className = 'pass';
  } finally {
    instance?.dispose();
    indexBuffer?.destroy();
    color?.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  const output = document.querySelector<HTMLElement>('#result');
  if (output) {
    output.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    output.className = 'fail';
  }
});
