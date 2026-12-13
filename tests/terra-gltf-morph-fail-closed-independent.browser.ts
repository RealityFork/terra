import {
  createGltfGpuMorphFailClosedInstance,
  type GltfGpuMorphFailClosedInstance,
} from '../src/terra/gltf/animation/gltf-morph-fail-closed.ts';
import type { GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';

const WIDTH = 16;
const HEIGHT = 16;
const BYTES_PER_ROW = 256;

const source: GltfGpuMorphSource = {
  positions: new Float32Array([
    -0.8, -0.8, 0,
    0.8, -0.8, 0,
    0, 0.8, 0,
  ]),
  normals: new Float32Array([
    0, 0, 3e38,
    0, 0, 3e38,
    0, 0, 3e38,
  ]),
  // Target 0 overflows only vertex zero at weight=2; the remaining vertices
  // still form a visible triangle. Target 1 cancels the large finite base
  // normal, then targets 2 and 3 exercise valid 2e-20 normalization and the
  // exact Float32(1e-20) rejection boundary.
  targets: [
    {
      positionDeltas: new Float32Array([
        2e38, 0, 0,
        0, 0, 0,
        0, 0, 0,
      ]),
    },
    {
      normalDeltas: new Float32Array([
        0, 0, -3e38,
        0, 0, -3e38,
        0, 0, -3e38,
      ]),
    },
    {
      normalDeltas: new Float32Array([
        0, 0, 2e-20,
        0, 0, 2e-20,
        0, 0, 2e-20,
      ]),
    },
    {
      normalDeltas: new Float32Array([
        0, 0, -1e-20,
        0, 0, -1e-20,
        0, 0, -1e-20,
      ]),
    },
  ],
};

const shader = `
struct VertexInput {
  @location(0) position: vec4<f32>,
  @location(1) normal: vec4<f32>,
};
struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) normalZ: f32,
};
@vertex
fn vertexMain(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  output.position = vec4<f32>(input.position.xy, 0.5, 1.0);
  output.normalZ = input.normal.z;
  return output;
}
@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  return select(
    vec4<f32>(0.9, 0.1, 0.1, 1.0),
    vec4<f32>(0.15, 0.8, 0.25, 1.0),
    input.normalZ > 0.99,
  );
}
`;

interface FrameResult {
  readonly pixel: readonly [number, number, number, number];
  readonly args: Uint32Array;
}

async function readPixelAndArgs(
  device: GPUDevice,
  texture: GPUTexture,
  instance: GltfGpuMorphFailClosedInstance,
  textureStage: GPUBuffer,
  argsStage: GPUBuffer,
): Promise<FrameResult> {
  const encoder = device.createCommandEncoder({ label: 'morph fail-closed independent readback' });
  encoder.copyTextureToBuffer(
    { texture },
    { buffer: textureStage, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
    { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
  );
  encoder.copyBufferToBuffer(instance.indirectArgsBuffer, 0, argsStage, 0, 20);
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    textureStage.mapAsync(GPUMapMode.READ),
    argsStage.mapAsync(GPUMapMode.READ),
  ]);
  try {
    const rgba = new Uint8Array(textureStage.getMappedRange().slice(0));
    const x = 9;
    const y = 8;
    const pixelOffset = y * BYTES_PER_ROW + x * 4;
    const pixel = [
      rgba[pixelOffset]!,
      rgba[pixelOffset + 1]!,
      rgba[pixelOffset + 2]!,
      rgba[pixelOffset + 3]!,
    ] as const;
    const args = new Uint32Array(argsStage.getMappedRange().slice(0));
    return { pixel, args };
  } finally {
    textureStage.unmap();
    argsStage.unmap();
  }
}

function expectArgs(actual: Uint32Array, instanceCount: 0 | 1, label: string): void {
  const expected = [3, instanceCount, 0, 0, 0];
  for (let index = 0; index < expected.length; index += 1) {
    if (actual[index] !== expected[index]) {
      throw new Error(`${label} indirect argument ${index}: expected ${expected[index]}, got ${actual[index]}`);
    }
  }
}

function expectVisible(pixel: readonly number[], label: string): void {
  if (pixel[1]! < 180 || pixel[3] !== 255) {
    throw new Error(`${label} should show the green triangle; got RGBA ${pixel.join(',')}`);
  }
}

function expectClear(pixel: readonly number[], label: string): void {
  if (pixel[0] !== 0 || pixel[1] !== 0 || pixel[2] !== 0 || pixel[3] !== 255) {
    throw new Error(`${label} should be clear-only; got RGBA ${pixel.join(',')}`);
  }
}

/**
 * Independent browser regression for the production fail-closed morph wrapper:
 * safe morph → one-vertex Float32 overflow → recovery. The invalid frame must
 * keep indexCount but set indirect instanceCount to zero, and the sampled pixel
 * must remain clear even though two vertices still form a drawable triangle.
 * Diagnostics copy indirect args only after each submitted frame; no status is
 * read back during the frame path.
 */
export async function runMorphFailClosedIndependentGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let instance: GltfGpuMorphFailClosedInstance | undefined;
  const textures: GPUTexture[] = [];
  const buffers: GPUBuffer[] = [];

  try {
    const module = device.createShaderModule({ label: 'fail-closed independent triangle shader', code: shader });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length > 0) {
      throw new Error('triangle shader compilation failed: ' +
        errors.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '));
    }
    const pipeline = await device.createRenderPipelineAsync({
      label: 'fail-closed independent triangle pipeline',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [
          {
            arrayStride: 16,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
          },
          {
            arrayStride: 16,
            attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
          },
        ],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const indexBytes = new Uint8Array(new ArrayBuffer(8));
    new Uint16Array(indexBytes.buffer).set([0, 1, 2]);
    const indices = device.createBuffer({
      label: 'fail-closed triangle indices',
      size: 8,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(indices);
    device.queue.writeBuffer(indices, 0, indexBytes);

    const target = device.createTexture({
      label: 'fail-closed triangle color',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(target);
    const textureStage = device.createBuffer({
      label: 'fail-closed output readback',
      size: BYTES_PER_ROW * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const argsStage = device.createBuffer({
      label: 'fail-closed indirect args readback',
      size: 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(textureStage, argsStage);

    instance = await createGltfGpuMorphFailClosedInstance(device, source, {
      drawArgs: { indexCount: 3 },
    });
    const passDescriptor: GPURenderPassDescriptor = {
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    };
    const draw = (
      pass: Parameters<GltfGpuMorphFailClosedInstance['submitFrame']>[2] extends
        (state: infer T, buffers: unknown) => void ? T : never,
      drawBuffers: GltfGpuMorphFailClosedInstance['drawBuffers'],
    ): void => {
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, drawBuffers.positions);
      pass.setVertexBuffer(1, drawBuffers.normals);
      pass.setIndexBuffer(indices, 'uint16');
    };

    instance.submitFrame([0, 0, 0, 0], passDescriptor, draw);
    const largeFinite = await readPixelAndArgs(device, target, instance, textureStage, argsStage);
    expectArgs(largeFinite.args, 1, 'large finite normal frame');
    expectVisible(largeFinite.pixel, 'large finite normal frame');

    instance.submitFrame([2, 0, 0, 0], passDescriptor, draw);
    const failedPosition = await readPixelAndArgs(device, target, instance, textureStage, argsStage);
    expectArgs(failedPosition.args, 0, 'overflow frame');
    expectClear(failedPosition.pixel, 'overflow frame');

    instance.submitFrame([0, 1, 1, 0], passDescriptor, draw);
    const smallValid = await readPixelAndArgs(device, target, instance, textureStage, argsStage);
    expectArgs(smallValid.args, 1, 'small valid normal frame');
    expectVisible(smallValid.pixel, 'small valid normal frame');

    instance.submitFrame([0, 1, 0, 1], passDescriptor, draw);
    const failedNormal = await readPixelAndArgs(device, target, instance, textureStage, argsStage);
    expectArgs(failedNormal.args, 0, 'threshold normal frame');
    expectClear(failedNormal.pixel, 'threshold normal frame');

    instance.submitFrame([0, 0, 0, 0], passDescriptor, draw);
    const recovered = await readPixelAndArgs(device, target, instance, textureStage, argsStage);
    expectArgs(recovered.args, 1, 'recovered frame');
    expectVisible(recovered.pixel, 'recovered frame');

    return 'PASS: finite 3e38 normal normalizes and draws; one-vertex position overflow suppresses the full triangle; ordered cancellation to 2e-20 still normalizes and draws; cancellation to exactly Float32(1e-20) suppresses; a later safe pose recovers. Vertex shader checks normalized normal output, and diagnostics are read only after frame submission.';
  } finally {
    instance?.dispose();
    for (const buffer of buffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    for (const texture of textures) texture.destroy();
    device.destroy();
  }
}
