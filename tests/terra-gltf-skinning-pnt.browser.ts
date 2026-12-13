import {
  createGltfGpuSkinningPntInstance,
  skinPntAttributesCpu,
  type GltfGpuSkinningPntSource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';

const WIDTH = 16;
const HEIGHT = 16;
const ROW_BYTES = 256;

const source: GltfGpuSkinningPntSource = {
  positions: new Float32Array([
    -0.3, -0.3, 0,
     0.3, -0.3, 0,
     0,    0.3, 0,
  ]),
  normals: new Float32Array([
    0, 1, 1,
    0, 1, 1,
    0, 1, 1,
  ]),
  tangents: new Float32Array([
    1, 1, 0, -1,
    1, 1, 0, -1,
    1, 1, 0, -1,
  ]),
  jointIndices0: new Uint32Array([
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
  ]),
  weights0: new Float32Array([
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]),
  jointCount: 1,
};

const pose = new Float32Array([
  2, 0, 0, 0,
  0, 3, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const shader = `
struct VertexInput {
  @location(0) position: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) tangent: vec4<f32>,
};
struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) tangent: vec3<f32>,
  @location(2) handedness: f32,
};
@vertex
fn vertexMain(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  output.position = vec4<f32>(input.position.xy, 0.5, 1.0);
  output.normal = input.normal.xyz;
  output.tangent = input.tangent.xyz;
  output.handedness = input.tangent.w;
  return output;
}
@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  let orthogonal = abs(dot(normalize(input.normal), normalize(input.tangent))) < 0.01;
  let preservedW = abs(abs(input.handedness) - 1.0) < 0.01;
  return select(
    vec4<f32>(0.9, 0.05, 0.05, 1.0),
    vec4<f32>(0.1, 0.85, 0.2, 1.0),
    orthogonal && preservedW,
  );
}
`;

function assertClose(actual: number, expected: number, label: string, epsilon = 2e-5): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > epsilon) {
    throw new Error(`${label}: expected ${expected}, got ${actual}`);
  }
}

function assertVec4Buffer(
  actual: Float32Array,
  expectedXYZ: Float32Array,
  label: string,
  components: 3 | 4,
  padValue = 1,
  epsilon = 2e-5,
): void {
  for (let vertex = 0; vertex < 3; vertex += 1) {
    for (let component = 0; component < components; component += 1) {
      const expected = expectedXYZ[vertex * components + component]!;
      assertClose(actual[vertex * 4 + component]!, expected, `${label} v${vertex} c${component}`, epsilon);
    }
    if (components === 3) assertClose(actual[vertex * 4 + 3]!, padValue, `${label} v${vertex} pad`, epsilon);
  }
}

export async function runGltfSkinningPntGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  let color: GPUTexture | undefined;
  let instance: Awaited<ReturnType<typeof createGltfGpuSkinningPntInstance>> | undefined;

  try {
    const module = device.createShaderModule({ label: 'PNT skin output verification shader', code: shader });
    const compilation = await module.getCompilationInfo();
    const compileErrors = compilation.messages.filter((message) => message.type === 'error');
    if (compileErrors.length) {
      throw new Error('render shader compilation failed: ' + compileErrors.map((m) => m.message).join('; '));
    }
    const pipeline = await device.createRenderPipelineAsync({
      label: 'PNT skin output verification pipeline',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
    });
    const negativePipeline = await device.createRenderPipelineAsync({
      label: 'PNT reflected output verification pipeline',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'cw' },
    });

    const indexBytes = new Uint8Array(new ArrayBuffer(8));
    new Uint16Array(indexBytes.buffer).set([0, 1, 2]);
    const indices = device.createBuffer({
      label: 'PNT skin fixture triangle indices',
      size: indexBytes.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(indices);
    device.queue.writeBuffer(indices, 0, indexBytes);

    color = device.createTexture({
      label: 'PNT skin fixture color',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const positionStage = device.createBuffer({
      label: 'PNT positions setup readback',
      size: 3 * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const normalStage = device.createBuffer({
      label: 'PNT normals setup readback',
      size: 3 * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const tangentStage = device.createBuffer({
      label: 'PNT tangents setup readback',
      size: 3 * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const argsStage = device.createBuffer({
      label: 'PNT indirect args setup readback',
      size: 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const pixelStage = device.createBuffer({
      label: 'PNT color setup readback',
      size: ROW_BYTES * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(positionStage, normalStage, tangentStage, argsStage, pixelStage);

    instance = await createGltfGpuSkinningPntInstance(device, source, {
      drawArgs: { indexCount: 3 },
      allowUniformNegativeParity: true,
    });
    const passDescriptor: GPURenderPassDescriptor = {
      colorAttachments: [{
        view: color.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    };
    const cpu = skinPntAttributesCpu(source, pose);
    instance.submitFrame(pose, passDescriptor, (pass, buffers, frontFace) => {
      if (frontFace !== 'ccw') throw new Error('positive pose must request CCW winding');
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, buffers.positions);
      pass.setVertexBuffer(1, buffers.normals);
      pass.setVertexBuffer(2, buffers.tangents);
      pass.setIndexBuffer(indices, 'uint16');
    });

    const encoder = device.createCommandEncoder({ label: 'PNT setup-only output readback' });
    encoder.copyBufferToBuffer(instance.drawBuffers.positions, 0, positionStage, 0, 48);
    encoder.copyBufferToBuffer(instance.drawBuffers.normals, 0, normalStage, 0, 48);
    encoder.copyBufferToBuffer(instance.drawBuffers.tangents, 0, tangentStage, 0, 48);
    encoder.copyBufferToBuffer(instance.indirectArgsBuffer, 0, argsStage, 0, 20);
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: pixelStage, bytesPerRow: ROW_BYTES, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await Promise.all([
      positionStage.mapAsync(GPUMapMode.READ),
      normalStage.mapAsync(GPUMapMode.READ),
      tangentStage.mapAsync(GPUMapMode.READ),
      argsStage.mapAsync(GPUMapMode.READ),
      pixelStage.mapAsync(GPUMapMode.READ),
    ]);
    try {
      const positions = new Float32Array(positionStage.getMappedRange().slice(0));
      const normals = new Float32Array(normalStage.getMappedRange().slice(0));
      const tangents = new Float32Array(tangentStage.getMappedRange().slice(0));
      const args = new Uint32Array(argsStage.getMappedRange().slice(0));
      const pixels = new Uint8Array(pixelStage.getMappedRange().slice(0));
      assertVec4Buffer(positions, cpu.positions, 'position', 3);
      assertVec4Buffer(normals, cpu.normals, 'normal', 3, 0);
      assertVec4Buffer(tangents, cpu.tangents, 'tangent', 4);
      const expectedArgs = [3, 1, 0, 0, 0];
      for (let i = 0; i < expectedArgs.length; i += 1) {
        if (args[i] !== expectedArgs[i]) throw new Error(`indirect args[${i}] expected ${expectedArgs[i]}, got ${args[i]}`);
      }
      const center = (8 * ROW_BYTES) + 8 * 4;
      const rgba = Array.from(pixels.subarray(center, center + 4));
      if (rgba[1]! < 180 || rgba[3] !== 255) {
        throw new Error('rendered positive-parity P/N/T frame was culled or invalid: RGBA ' + rgba.join(','));
      }
    } finally {
      positionStage.unmap();
      normalStage.unmap();
      tangentStage.unmap();
      argsStage.unmap();
      pixelStage.unmap();
    }

    const reflectedPose = new Float32Array(pose);
    reflectedPose[0] = -2;
    const reflectedCpu = skinPntAttributesCpu(source, reflectedPose, { allowUniformNegativeParity: true });
    let negativeFace: 'ccw' | 'cw' | undefined;
    instance.submitFrame(reflectedPose, passDescriptor, (pass, buffers, frontFace) => {
      negativeFace = frontFace;
      if (frontFace !== 'cw') throw new Error('uniform negative parity must request CW winding');
      pass.setPipeline(negativePipeline);
      pass.setVertexBuffer(0, buffers.positions);
      pass.setVertexBuffer(1, buffers.normals);
      pass.setVertexBuffer(2, buffers.tangents);
      pass.setIndexBuffer(indices, 'uint16');
    });
    if (negativeFace !== 'cw') throw new Error('negative pose did not expose CW front face');
    const reflectedEncoder = device.createCommandEncoder({ label: 'PNT reflected setup-only readback' });
    reflectedEncoder.copyBufferToBuffer(instance.drawBuffers.positions, 0, positionStage, 0, 48);
    reflectedEncoder.copyBufferToBuffer(instance.drawBuffers.normals, 0, normalStage, 0, 48);
    reflectedEncoder.copyBufferToBuffer(instance.drawBuffers.tangents, 0, tangentStage, 0, 48);
    reflectedEncoder.copyBufferToBuffer(instance.indirectArgsBuffer, 0, argsStage, 0, 20);
    reflectedEncoder.copyTextureToBuffer(
      { texture: color },
      { buffer: pixelStage, bytesPerRow: ROW_BYTES, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    );
    device.queue.submit([reflectedEncoder.finish()]);
    await Promise.all([
      positionStage.mapAsync(GPUMapMode.READ),
      normalStage.mapAsync(GPUMapMode.READ),
      tangentStage.mapAsync(GPUMapMode.READ),
      argsStage.mapAsync(GPUMapMode.READ),
      pixelStage.mapAsync(GPUMapMode.READ),
    ]);
    try {
      const positions = new Float32Array(positionStage.getMappedRange().slice(0));
      const normals = new Float32Array(normalStage.getMappedRange().slice(0));
      const tangents = new Float32Array(tangentStage.getMappedRange().slice(0));
      const args = new Uint32Array(argsStage.getMappedRange().slice(0));
      const pixels = new Uint8Array(pixelStage.getMappedRange().slice(0));
      assertVec4Buffer(positions, reflectedCpu.positions, 'reflected position', 3);
      assertVec4Buffer(normals, reflectedCpu.normals, 'reflected normal', 3, 0);
      assertVec4Buffer(tangents, reflectedCpu.tangents, 'reflected tangent', 4);
      const expectedArgs = [3, 1, 0, 0, 0];
      for (let i = 0; i < expectedArgs.length; i += 1) {
        if (args[i] !== expectedArgs[i]) throw new Error(`reflected indirect args[${i}] expected ${expectedArgs[i]}, got ${args[i]}`);
      }
      const center = (8 * ROW_BYTES) + 8 * 4;
      const rgba = Array.from(pixels.subarray(center, center + 4));
      if (rgba[1]! < 180 || rgba[3] !== 255) {
        throw new Error('rendered reflected frame was culled or invalid: RGBA ' + rgba.join(','));
      }
    } finally {
      positionStage.unmap();
      normalStage.unmap();
      tangentStage.unmap();
      argsStage.unmap();
      pixelStage.unmap();
    }
    await device.queue.onSubmittedWorkDone();
    return 'PASS: real GPU P/N/T skinning matches CPU for positive and uniform negative parity; CW pipeline with back-face culling renders the reflected mesh, and tangent W flips from -1 to +1. Readback is setup-only.';
  } finally {
    instance?.dispose();
    for (const buffer of ownedBuffers) {
      try { buffer.destroy(); } catch { /* best effort cleanup */ }
    }
    color?.destroy();
    device.destroy();
  }
}
