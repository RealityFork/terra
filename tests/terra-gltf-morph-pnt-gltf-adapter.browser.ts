import { prepareGltfGpuMorphPntGlb } from '../src/terra/gltf/animation/gltf-morph-pnt-gltf-adapter.ts';
import { createGltfGpuMorphPntInstance } from '../src/terra/gltf/animation/gltf-morph-pnt-instance.ts';
import { morphGltfTangentsCpu } from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

interface DataChunk {
  readonly values: readonly number[];
  readonly componentType: 5121 | 5126;
  readonly type: 'SCALAR' | 'VEC3' | 'VEC4';
  readonly count: number;
}
function f32(values: readonly number[], type: 'VEC3' | 'VEC4'): DataChunk {
  return { values, componentType: 5126, type, count: values.length / (type === 'VEC3' ? 3 : 4) };
}
function buildFixtureGlb(): Uint8Array {
  const chunks: DataChunk[] = [
    f32([-0.8, -0.8, 0, 0.8, -0.8, 0, 0, 0.8, 0], 'VEC3'),
    f32([0, 0, 1, 0, 0, 1, 0, 0, 1], 'VEC3'),
    f32([1, 0, 0, 1, 1, 0, 0, -1, 0, 1, 0, 1], 'VEC4'),
    { values: [0, 1, 2], componentType: 5121, type: 'SCALAR', count: 3 },
    f32([0.1, 0, 0, 0, 0, 0, 0, 0, 0], 'VEC3'),
    f32([0, 0, 0, 0, 0.5, 0, 0, 0, 0], 'VEC3'),
    f32([0, 1, 0, 0, 1, 0, -1, 0, 0], 'VEC3'),
    f32([0, 0.5, 0, 0, 0, 0.25, -0.5, 0.5, 0], 'VEC3'),
    f32([0, 0, 0, 0, 0, 0, 0, 0, 0], 'VEC3'),
  ];
  const bufferViews: Array<Record<string, number>> = [];
  const accessors: Array<Record<string, number | string>> = [];
  const chunksBytes: Uint8Array[] = [];
  let byteOffset = 0;
  for (const chunk of chunks) {
    const aligned = (byteOffset + 3) & ~3;
    if (aligned > byteOffset) chunksBytes.push(new Uint8Array(aligned - byteOffset));
    byteOffset = aligned;
    const width = chunk.componentType === 5126 ? 4 : 1;
    const bytes = new Uint8Array(chunk.values.length * width);
    const view = new DataView(bytes.buffer);
    chunk.values.forEach((value, index) => {
      if (chunk.componentType === 5126) view.setFloat32(index * 4, value, true);
      else view.setUint8(index, value);
    });
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
    accessors.push({
      bufferView: bufferViews.length - 1,
      componentType: chunk.componentType,
      count: chunk.count,
      type: chunk.type,
    });
    chunksBytes.push(bytes);
    byteOffset += bytes.byteLength;
  }
  const binary = new Uint8Array((byteOffset + 3) & ~3);
  let cursor = 0;
  for (const bytes of chunksBytes) {
    binary.set(bytes, cursor);
    cursor += bytes.byteLength;
  }
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
    meshes: [{
      weights: [0, 0],
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1, TANGENT: 2 },
        indices: 3,
        mode: 4,
        targets: [
          { POSITION: 4, NORMAL: 5, TANGENT: 6 },
          { POSITION: 7, NORMAL: 8, TANGENT: 7 },
        ],
      }],
    }],
    nodes: [{ mesh: 0, weights: [0, 0] }],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new Uint8Array(totalLength);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binary.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function expectedPn(
  primitive: GltfGpuMorphPntPrimitive,
  weights: readonly number[],
): { positions: Float32Array; normals: Float32Array } {
  const positions = new Float32Array(primitive.vertexCount * 3);
  const normals = new Float32Array(primitive.vertexCount * 3);
  for (let vertex = 0; vertex < primitive.vertexCount; vertex += 1) {
    const at = vertex * 3;
    let px = primitive.source.positions[at]!;
    let py = primitive.source.positions[at + 1]!;
    let pz = primitive.source.positions[at + 2]!;
    let nx = primitive.source.normals[at]!;
    let ny = primitive.source.normals[at + 1]!;
    let nz = primitive.source.normals[at + 2]!;
    for (let target = 0; target < weights.length; target += 1) {
      const p = primitive.source.targets[target]!.positionDeltas;
      const n = primitive.source.targets[target]!.normalDeltas;
      if (p) { px += p[at]! * weights[target]!; py += p[at + 1]! * weights[target]!; pz += p[at + 2]! * weights[target]!; }
      if (n) { nx += n[at]! * weights[target]!; ny += n[at + 1]! * weights[target]!; nz += n[at + 2]! * weights[target]!; }
    }
    const length = Math.hypot(nx, ny, nz);
    positions.set([Math.fround(px), Math.fround(py), Math.fround(pz)], at);
    normals.set([Math.fround(nx / length), Math.fround(ny / length), Math.fround(nz / length)], at);
  }
  return { positions, normals };
}

async function readOutputs(
  device: GPUDevice,
  instance: Awaited<ReturnType<typeof createGltfGpuMorphPntInstance>>,
  target: GPUTexture,
): Promise<{ positions: Float32Array; normals: Float32Array; tangents: Float32Array; centerPixel: number[] }> {
  const bytesPerStream = instance.vertexCount * 16;
  const textureReadbackOffset = bytesPerStream * 3;
  const readback = device.createBuffer({
    size: textureReadbackOffset + 4 * 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder({ label: 'GLB P/N/T adapter fixture readback' });
  encoder.copyBufferToBuffer(instance.drawBuffers.positions, 0, readback, 0, bytesPerStream);
  encoder.copyBufferToBuffer(instance.drawBuffers.normals, 0, readback, bytesPerStream, bytesPerStream);
  encoder.copyBufferToBuffer(instance.drawBuffers.tangents, 0, readback, bytesPerStream * 2, bytesPerStream);
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: readback, offset: textureReadbackOffset, bytesPerRow: 256, rowsPerImage: 4 },
    { width: 4, height: 4 },
  );
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const copy = new Uint8Array(readback.getMappedRange().slice(0));
  const result = {
    positions: new Float32Array(copy.slice(0, bytesPerStream).buffer),
    normals: new Float32Array(copy.slice(bytesPerStream, bytesPerStream * 2).buffer),
    tangents: new Float32Array(copy.slice(bytesPerStream * 2, textureReadbackOffset).buffer),
    centerPixel: Array.from(copy.slice(textureReadbackOffset + 2 * 256 + 2 * 4, textureReadbackOffset + 2 * 256 + 2 * 4 + 4)),
  };
  readback.unmap();
  readback.destroy();
  return result;
}

function xyzOf(vec4: Float32Array): Float32Array {
  const output = new Float32Array(vec4.length / 4 * 3);
  for (let vertex = 0; vertex < vec4.length / 4; vertex += 1) {
    output.set(vec4.subarray(vertex * 4, vertex * 4 + 3), vertex * 3);
  }
  return output;
}

function compare(actual: Float32Array, expected: Float32Array, label: string): number {
  assert(actual.length === expected.length, label + ' length mismatch');
  let maximum = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const delta = Math.abs(actual[i]! - expected[i]!);
    maximum = Math.max(maximum, delta);
    assert(delta <= 2e-5, label + '[' + i + '] expected ' + expected[i] + ', got ' + actual[i]);
  }
  return maximum;
}

async function run(): Promise<void> {
  const output = document.querySelector<HTMLElement>('#result');
  assert(output, 'Missing result element');
  if (!navigator.gpu) { output.textContent = 'SKIP: WebGPU unavailable.'; return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { output.textContent = 'SKIP: no adapter.'; return; }
  const device = await adapter.requestDevice();
  let instance: Awaited<ReturnType<typeof createGltfGpuMorphPntInstance>> | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let target: GPUTexture | undefined;
  try {
    const prepared = prepareGltfGpuMorphPntGlb(buildFixtureGlb(), {
      meshIndex: 0, primitiveIndex: 0, nodeIndex: 0,
    });
    assert(prepared.targetCount === 2 && prepared.indexCount === 3, 'fixture should contain 2 ordered targets and one triangle');
    assert(prepared.indexFormat === 'uint16', 'UNSIGNED_BYTE indices should be widened for WebGPU');
    instance = await createGltfGpuMorphPntInstance(
      device, prepared.source, prepared.tangentSource, {
        drawArgs: { indexCount: prepared.indexCount },
      },
    );
    const indexByteLength = (prepared.indices.byteLength + 3) & ~3;
    indexBuffer = device.createBuffer({ size: indexByteLength, usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
    if (prepared.indexFormat === 'uint16') {
      new Uint16Array(indexBuffer.getMappedRange()).set(prepared.indices as Uint16Array);
    } else {
      new Uint32Array(indexBuffer.getMappedRange()).set(prepared.indices as Uint32Array);
    }
    indexBuffer.unmap();
    target = device.createTexture({
      size: { width: 4, height: 4 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const renderModule = device.createShaderModule({
      code: `
@vertex
fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> { return position; }
@fragment
fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.8, 0.3, 1.0); }
`,
    });
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: renderModule,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const maxErrors: number[] = [];
    for (const weights of [[0.5, 0], [0, 1]]) {
      instance.submitFrame(weights, {
        colorAttachments: [{
          view: target.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      }, (pass, buffers) => {
        pass.setPipeline(pipeline);
        pass.setVertexBuffer(0, buffers.positions);
        pass.setIndexBuffer(indexBuffer!, prepared.indexFormat);
      });
      const gpu = await readOutputs(device, instance, target);
      assert(gpu.centerPixel[1]! > 190, 'indexed render should write green at the center pixel; got ' + gpu.centerPixel.join(','));
      const pn = expectedPn(prepared, weights);
      const tangent = morphGltfTangentsCpu(prepared.tangentSource, weights).tangents;
      maxErrors.push(
        compare(xyzOf(gpu.positions), pn.positions, 'POSITION ' + weights.join(',')),
        compare(xyzOf(gpu.normals), pn.normals, 'NORMAL ' + weights.join(',')),
        compare(gpu.tangents, tangent, 'TANGENT ' + weights.join(',')),
      );
      for (let vertex = 0; vertex < prepared.vertexCount; vertex += 1) {
        assert(gpu.positions[vertex * 4 + 3] === 1, 'position W must stay one');
        assert(gpu.normals[vertex * 4 + 3] === 0, 'normal W must stay zero');
        assert(gpu.tangents[vertex * 4 + 3] === prepared.tangentSource.tangents[vertex * 4 + 3], 'tangent handedness W changed');
      }
    }
    output.textContent = 'PASS: generated GLB → parse/adapt → P/N/T instance → indexed render. Two weight poses matched CPU (max delta ' +
      Math.max(...maxErrors).toExponential(3) + '); tangent target changes direction and preserves W. Fixture-only readbacks.';
  } finally {
    instance?.dispose();
    indexBuffer?.destroy();
    target?.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  const output = document.querySelector<HTMLElement>('#result');
  if (output) output.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
});
