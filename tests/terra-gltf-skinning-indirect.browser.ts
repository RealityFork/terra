import { skinVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-cpu-skinning.ts';
import { createGltfGpuSkinningDeformer } from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import {
  createGltfIndirectSkinningDeformer,
  type GltfIndirectSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function zPose(angle: number, tx = 0): Float32Array {
  const c = Math.cos(angle), s = Math.sin(angle);
  return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, tx, 0, 0, 1]);
}
function compare(a: ArrayLike<number>, b: ArrayLike<number>, name: string, tolerance = 2e-4): void {
  if (a.length !== b.length) throw new Error(name + ' length mismatch');
  for (let i = 0; i < a.length; i += 1) {
    if (!Number.isFinite(a[i]) || Math.abs(a[i]! - b[i]!) > tolerance) {
      throw new Error(name + ' mismatch at ' + i + ': GPU=' + a[i] + ' CPU=' + b[i]);
    }
  }
}
function makeCpuFixture(source: GltfIndirectSkinningSource): { document: unknown; binary: Uint8Array; accessors: { position: number; normal: number; joints0: number; weights0: number } } {
  const joints = new Uint8Array(source.jointIndices0);
  const arrays: ArrayBufferView[] = [source.positions, source.normals, joints, source.weights0];
  const type = ['VEC3', 'VEC3', 'VEC4', 'VEC4'];
  const componentType = [5126, 5126, 5121, 5126];
  const views: Array<Record<string, number>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let total = 0;
  for (let i = 0; i < arrays.length; i += 1) {
    const array = arrays[i]!;
    views.push({ buffer: 0, byteOffset: total, byteLength: array.byteLength });
    accessors.push({ bufferView: i, componentType: componentType[i], count: source.positions.length / 3, type: type[i] });
    total += array.byteLength;
  }
  const binary = new Uint8Array(total);
  let offset = 0;
  for (const array of arrays) {
    binary.set(new Uint8Array(array.buffer as ArrayBuffer, array.byteOffset, array.byteLength), offset);
    offset += array.byteLength;
  }
  return {
    document: { buffers: [{ byteLength: total }], bufferViews: views, accessors },
    binary,
    accessors: { position: 0, normal: 1, joints0: 2, weights0: 3 },
  };
}
function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)]!;
}

async function benchmarkCpuSubmit(device: GPUDevice): Promise<string> {
  const count = 10002;
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const joints = new Uint32Array(count * 4);
  const weights = new Float32Array(count * 4);
  const indices = new Uint32Array(count);
  for (let v = 0; v < count; v += 1) {
    positions[v * 3] = ((v % 101) - 50) / 64;
    positions[v * 3 + 1] = ((Math.floor(v / 101) % 101) - 50) / 64;
    normals[v * 3 + 2] = 1;
    weights[v * 4] = 1;
    indices[v] = v;
  }
  const source: GltfIndirectSkinningSource = { positions, normals, jointIndices0: joints, weights0: weights, indices, jointCount: 2 };
  const strict = await createGltfGpuSkinningDeformer(device, source);
  const gated = await createGltfIndirectSkinningDeformer(device, source);
  const matrices = new Float32Array([...identity(), ...identity()]);
  const strictMs: number[] = [];
  const gatedMs: number[] = [];
  try {
    for (let repeat = 0; repeat < 3; repeat += 1) {
      let start = performance.now();
      strict.updatePose(matrices);
      const strictEncoder = device.createCommandEncoder({ label: 'strict benchmark pose' });
      strict.encode(strictEncoder);
      device.queue.submit([strictEncoder.finish()]);
      strictMs.push(performance.now() - start);

      start = performance.now();
      gated.updatePose(matrices);
      const gatedEncoder = device.createCommandEncoder({ label: 'fail-closed benchmark pose' });
      gated.encodeFrame(gatedEncoder);
      device.queue.submit([gatedEncoder.finish()]);
      gatedMs.push(performance.now() - start);
    }
    await device.queue.onSubmittedWorkDone();
    return `CPU pose+encoder+submit timing only (10,002 vertices, median of 3): strict=${median(strictMs).toFixed(3)}ms, fail-closed=${median(gatedMs).toFixed(3)}ms. GPU execution time is not measured; gated path adds one finalize dispatch and caller indirect draw.`;
  } finally {
    strict.dispose();
    gated.dispose();
  }
}

export async function runFailClosedIndirectSkinningTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const source: GltfIndirectSkinningSource = {
    positions: new Float32Array([-0.8, -0.8, 0, 0.8, -0.8, 0, 0, 0.8, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    // Only vertex 0 blends the two joints. Vertices 1 and 2 stay on joint 0,
    // so the failure cases below prove that one bad vertex suppresses the whole draw.
    jointIndices0: new Uint32Array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    weights0: new Float32Array([0.5, 0.5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    indices: new Uint16Array([0, 1, 2]),
    jointCount: 2,
  };
  const cpuFixture = makeCpuFixture(source);
  const deformer = await createGltfIndirectSkinningDeformer(device, source);
  const buffers: GPUBuffer[] = [];
  let target: GPUTexture | undefined;
  try {
    const statusRead = device.createBuffer({ label: 'indirect skin status readback', size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const argsRead = device.createBuffer({ label: 'indirect args readback', size: 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const outputRead = device.createBuffer({ label: 'indirect positions readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const normalRead = device.createBuffer({ label: 'indirect normals readback', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const pixelRead = device.createBuffer({ label: 'indirect pixel readback', size: 64 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    buffers.push(statusRead, argsRead, outputRead, normalRead, pixelRead);

    target = device.createTexture({
      label: 'fail-closed indirect render target',
      size: { width: 64, height: 64, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const renderModule = device.createShaderModule({ code: `
      @vertex fn vs(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p.xyz, 1.0); }
      @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.1, 0.8, 0.2, 1.0); }
    ` });
    const renderPipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: renderModule, entryPoint: 'vs', buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }] },
      fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const positionBufferIdentity = deformer.positionsBuffer;
    const indirectBufferIdentity = deformer.drawIndirectBuffer;
    const renderFrame = async (matrices: Float32Array, label: string) => {
      deformer.updatePose(matrices);
      const encoder = device.createCommandEncoder({ label });
      deformer.encodeFrame(encoder);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: target!.createView(), clearValue: { r: 0.02, g: 0.03, b: 0.04, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      });
      pass.setPipeline(renderPipeline);
      pass.setVertexBuffer(0, deformer.positionsBuffer);
      pass.setIndexBuffer(deformer.indexBuffer, deformer.indexFormat);
      pass.drawIndexedIndirect(deformer.drawIndirectBuffer, 0);
      pass.end();
      deformer.copyValidationStatus(encoder, statusRead);
      encoder.copyBufferToBuffer(deformer.drawIndirectBuffer, 0, argsRead, 0, 20);
      encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, outputRead, 0, 48);
      encoder.copyBufferToBuffer(deformer.normalsBuffer, 0, normalRead, 0, 48);
      encoder.copyTextureToBuffer(
        { texture: target! },
        { buffer: pixelRead, bytesPerRow: 256, rowsPerImage: 64 },
        { width: 64, height: 64, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await Promise.all([statusRead.mapAsync(GPUMapMode.READ), argsRead.mapAsync(GPUMapMode.READ), outputRead.mapAsync(GPUMapMode.READ), normalRead.mapAsync(GPUMapMode.READ), pixelRead.mapAsync(GPUMapMode.READ)]);
      const status = new Uint32Array(statusRead.getMappedRange().slice(0))[0]!;
      const args = new Uint32Array(argsRead.getMappedRange().slice(0));
      const output = new Float32Array(outputRead.getMappedRange().slice(0));
      const normals = new Float32Array(normalRead.getMappedRange().slice(0));
      const pixelBytes = new Uint8Array(pixelRead.getMappedRange().slice(0));
      const pixel = pixelBytes.slice(32 * 256 + 32 * 4, 32 * 256 + 32 * 4 + 4);
      for (const buffer of [statusRead, argsRead, outputRead, normalRead, pixelRead]) buffer.unmap();
      return { status, args, output, normals, pixel };
    };

    const good = new Float32Array([...identity(), ...zPose(0.45, 0.15)]);
    const expected = skinVertexAttributesCpu(cpuFixture.document, [cpuFixture.binary], cpuFixture.accessors, good);
    const valid = await renderFrame(good, 'valid pose compute-finalize-render');
    if (valid.status !== 0 || valid.args[0] !== 3 || valid.args[1] !== 1) {
      throw new Error(`valid pose did not produce indexed draw args: status=${valid.status}, args=${Array.from(valid.args)}`);
    }
    const packedPositions = new Float32Array(9);
    for (let i = 0; i < 3; i += 1) {
      packedPositions[i * 3] = valid.output[i * 4]!;
      packedPositions[i * 3 + 1] = valid.output[i * 4 + 1]!;
      packedPositions[i * 3 + 2] = valid.output[i * 4 + 2]!;
    }
    compare(packedPositions, expected.positions, 'valid pose positions');
    const packedNormals = new Float32Array(9);
    for (let i = 0; i < 3; i += 1) {
      packedNormals[i * 3] = valid.normals[i * 4]!;
      packedNormals[i * 3 + 1] = valid.normals[i * 4 + 1]!;
      packedNormals[i * 3 + 2] = valid.normals[i * 4 + 2]!;
    }
    compare(packedNormals, expected.normals!, 'valid pose normals');
    if (valid.pixel[1]! < 100) throw new Error('valid indirect draw did not color the center pixel');

    const singular = new Float32Array([...identity(), ...identity()]);
    singular[16] = -1;
    const badSingular = await renderFrame(singular, 'one singular vertex must suppress the whole draw');
    if (badSingular.status === 0 || badSingular.args[0] !== 0 || badSingular.args[1] !== 0) {
      throw new Error(`single-vertex singular pose was not suppressed: status=${badSingular.status}, args=${Array.from(badSingular.args)}`);
    }
    if (badSingular.pixel[0] !== validBackground().r || badSingular.pixel[1] !== validBackground().g || badSingular.pixel[2] !== validBackground().b) {
      throw new Error('one singular vertex still generated rendered pixels');
    }
    if (badSingular.output.slice(0, 4).some((value) => value !== 0) ||
        Math.abs(badSingular.output[4]! - 0.8) > 1e-6 || Math.abs(badSingular.output[5]! + 0.8) > 1e-6 ||
        badSingular.output[8] !== 0 || Math.abs(badSingular.output[9]! - 0.8) > 1e-6) {
      throw new Error('singular validation did not isolate one failed vertex with two valid outputs');
    }

    const overflow = new Float32Array([...identity(), ...identity()]);
    overflow[16] = 2e20;
    overflow[21] = 2e20;
    overflow[26] = 2e20;
    const badOverflow = await renderFrame(overflow, 'one f32-scale overflow vertex must suppress the whole draw');
    if (badOverflow.status === 0 || badOverflow.args[0] !== 0 || badOverflow.args[1] !== 0) {
      throw new Error(`single-vertex overflow pose was not suppressed: status=${badOverflow.status}, args=${Array.from(badOverflow.args)}`);
    }
    if (badOverflow.pixel[0] !== validBackground().r || badOverflow.pixel[1] !== validBackground().g || badOverflow.pixel[2] !== validBackground().b) {
      throw new Error('one overflow vertex still generated rendered pixels');
    }
    if (badOverflow.output.slice(0, 4).some((value) => value !== 0) ||
        Math.abs(badOverflow.output[4]! - 0.8) > 1e-6 || Math.abs(badOverflow.output[5]! + 0.8) > 1e-6 ||
        badOverflow.output[8] !== 0 || Math.abs(badOverflow.output[9]! - 0.8) > 1e-6) {
      throw new Error('overflow validation did not isolate one failed vertex with two valid outputs');
    }

    const restored = await renderFrame(good, 'valid pose restores indirect draw');
    if (restored.status !== 0 || restored.args[0] !== 3 || restored.pixel[1]! < 100) {
      throw new Error('valid pose did not recover after rejected frames');
    }
    if (deformer.positionsBuffer !== positionBufferIdentity || deformer.drawIndirectBuffer !== indirectBufferIdentity) {
      throw new Error('buffers were reallocated while poses changed');
    }
    const benchmark = await benchmarkCpuSubmit(device);
    return `PASS: CPU positions match; one singular or overflow vertex among two valid vertices set status>0, zeroed the entire indexed draw args, and left clear-only pixels in the same frame; valid pose restored without reallocation. ${benchmark}`;
  } finally {
    for (const buffer of buffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    target?.destroy();
    deformer.dispose();
    device.destroy();
  }
}
function validBackground(): { r: number; g: number; b: number } {
  return { r: Math.round(0.02 * 255), g: Math.round(0.03 * 255), b: Math.round(0.04 * 255) };
}
