import { createGltfSkinningPntInstanceFromGlb } from '../src/terra/gltf/animation/gltf-skinning-pnt-gltf-adapter.ts';
import { buildPntSkinningGlb } from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

const WIDTH = 16;
const HEIGHT = 16;
const ROW_BYTES = 256;
const glb = buildPntSkinningGlb();

const positiveNonuniformJoint = new Float32Array([
  2, 0, 0, 0,
  0, 3, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
const negativeParityJoint = new Float32Array([
  -2, 0, 0, 0,
   0, 3, 0, 0,
   0, 0, 1, 0,
   0, 0, 0, 1,
]);

function assertClose(actual: number, expected: number, label: string, epsilon = 2e-5): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > epsilon) {
    throw new Error(label + ': expected ' + expected + ', got ' + actual);
  }
}

function compareVec3IntoVec4(
  actual: Float32Array,
  expected: Float32Array,
  label: string,
  expectedPad: number,
): void {
  for (let vertex = 0; vertex < 3; vertex += 1) {
    for (let component = 0; component < 3; component += 1) {
      assertClose(actual[vertex * 4 + component]!, expected[vertex * 3 + component]!, label + ' v' + vertex + '.' + component);
    }
    assertClose(actual[vertex * 4 + 3]!, expectedPad, label + ' padding v' + vertex);
  }
}

function compareTangent(actual: Float32Array, expected: Float32Array): void {
  for (let i = 0; i < expected.length; i += 1) assertClose(actual[i]!, expected[i]!, 'tangent component ' + i);
}

export async function runGltfSkinningPntGlbGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let target: GPUTexture | undefined;
  let adapterInstance: Awaited<ReturnType<typeof createGltfSkinningPntInstanceFromGlb>> | undefined;

  try {
    adapterInstance = await createGltfSkinningPntInstanceFromGlb(device, glb, {
      nodeIndex: 0,
      primitiveIndex: 0,
      drawArgs: { indexCount: 3 },
      maxGlbBytes: 1024 * 1024,
      maxTrackedCpuBytes: 1024 * 1024,
      maxGpuBufferBytes: 1024 * 1024,
    });
    if (adapterInstance.primitive.indices.length !== 3) throw new Error('fixture GLB did not preserve three indices');

    const jointNode = adapterInstance.imported.scene.getNode(1);
    if (!jointNode) throw new Error('fixture joint node is missing');
    jointNode.setLocalMatrix(positiveNonuniformJoint);
    const cpu = adapterInstance.skinCpu();

    const shader = device.createShaderModule({
      label: 'GLB PNT skin output verification shader',
      code: `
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
  let keptHandedness = input.handedness < -0.99;
  return select(vec4<f32>(0.9, 0.05, 0.05, 1.0), vec4<f32>(0.1, 0.85, 0.2, 1.0), orthogonal && keptHandedness);
}`,
    });
    const info = await shader.getCompilationInfo();
    const shaderErrors = info.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) throw new Error('fixture render WGSL failed: ' + shaderErrors.map((item) => item.message).join('; '));
    const pipeline = await device.createRenderPipelineAsync({
      label: 'GLB PNT skin output verification pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const indexData = adapterInstance.primitive.indices;
    const indexBuffer = device.createBuffer({
      label: 'GLB PNT skin fixture indices',
      size: indexData.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(indexBuffer);
    device.queue.writeBuffer(indexBuffer, 0, indexData);

    target = device.createTexture({
      label: 'GLB PNT skin fixture render target',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const positionStage = device.createBuffer({ label: 'GLB PNT positions readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const normalStage = device.createBuffer({ label: 'GLB PNT normals readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const tangentStage = device.createBuffer({ label: 'GLB PNT tangents readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const argsStage = device.createBuffer({ label: 'GLB PNT indirect args readback', size: 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const pixelStage = device.createBuffer({
      label: 'GLB PNT pixel readback',
      size: ROW_BYTES * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(positionStage, normalStage, tangentStage, argsStage, pixelStage);

    const renderPass: GPURenderPassDescriptor = {
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    };
    adapterInstance.submitFrame(renderPass, (pass, outputs) => {
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, outputs.positions);
      pass.setVertexBuffer(1, outputs.normals);
      pass.setVertexBuffer(2, outputs.tangents);
      pass.setIndexBuffer(indexBuffer, 'uint32');
    });

    const readback = device.createCommandEncoder({ label: 'GLB PNT setup-only readback' });
    readback.copyBufferToBuffer(adapterInstance.gpu.drawBuffers.positions, 0, positionStage, 0, 48);
    readback.copyBufferToBuffer(adapterInstance.gpu.drawBuffers.normals, 0, normalStage, 0, 48);
    readback.copyBufferToBuffer(adapterInstance.gpu.drawBuffers.tangents, 0, tangentStage, 0, 48);
    readback.copyBufferToBuffer(adapterInstance.gpu.indirectArgsBuffer, 0, argsStage, 0, 20);
    readback.copyTextureToBuffer(
      { texture: target },
      { buffer: pixelStage, bytesPerRow: ROW_BYTES, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    );
    device.queue.submit([readback.finish()]);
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
      compareVec3IntoVec4(positions, cpu.positions, 'position', 1);
      compareVec3IntoVec4(normals, cpu.normals, 'normal', 0);
      compareTangent(tangents, cpu.tangents);
      const expectedArgs = [3, 1, 0, 0, 0];
      for (let i = 0; i < expectedArgs.length; i += 1) {
        if (args[i] !== expectedArgs[i]) throw new Error('indirect args[' + i + '] expected ' + expectedArgs[i] + ', got ' + args[i]);
      }
      const pixelOffset = 8 * ROW_BYTES + 8 * 4;
      const pixel = Array.from(pixels.subarray(pixelOffset, pixelOffset + 4));
      if (pixel[1]! < 180 || pixel[3] !== 255) {
        throw new Error('GLB P/N/T draw failed orthogonality/handedness pixel check: ' + pixel.join(','));
      }
    } finally {
      positionStage.unmap();
      normalStage.unmap();
      tangentStage.unmap();
      argsStage.unmap();
      pixelStage.unmap();
    }

    jointNode.setLocalMatrix(negativeParityJoint);
    let rejected = false;
    try {
      adapterInstance.submitFrame(renderPass, () => {});
    } catch (error) {
      rejected = error instanceof Error && /negative joint transform parity/.test(error.message);
    }
    if (!rejected) throw new Error('negative-parity GLB pose must reject before submission');
    await device.queue.onSubmittedWorkDone();
    return 'PASS: actual GLB POSITION/NORMAL/TANGENT/JOINTS_0/WEIGHTS_0 → GPU P/N/T skinning. GPU vectors match CPU; inverse-transpose normal, re-orthogonalized tangent, preserved W=-1, indexed indirect draw and negative-parity fail-closed preflight validated. Readback was setup-only.';
  } finally {
    adapterInstance?.dispose();
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* best effort */ } }
    target?.destroy();
    device.destroy();
  }
}
