import {
  createGltfGpuSkinningPntInstance,
  skinPntAttributesCpu,
  type GltfGpuSkinningPntInstance,
  type GltfGpuSkinningPntSource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';

const WIDTH = 32;
const HEIGHT = 16;
const ROW_BYTES = 256;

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
  output.position = vec4<f32>(input.position.xyz, 1.0);
  output.normal = input.normal.xyz;
  output.tangent = input.tangent.xyz;
  output.handedness = input.tangent.w;
  return output;
}
@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  let valid = abs(dot(normalize(input.normal), normalize(input.tangent))) < 0.01 &&
      input.handedness < -0.99;
  return select(vec4<f32>(0.9, 0.02, 0.02, 1.0), vec4<f32>(0.05, 0.9, 0.1, 1.0), valid);
}
`;

function makeSource(left: boolean): GltfGpuSkinningPntSource {
  const x = left ? -0.6 : 0.6;
  return {
    positions: new Float32Array([x - 0.27, -0.65, 0, x + 0.27, -0.65, 0, x, 0.25, 0]),
    normals: new Float32Array([0, 1, 1, 0, 1, 1, 0, 1, 1]),
    tangents: new Float32Array([1, 1, 0, -1, 1, 1, 0, -1, 1, 1, 0, -1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 1,
  };
}

function pose(sx: number, sy: number, tx: number): Float32Array {
  return new Float32Array([
    sx, 0, 0, 0,
    0, sy, 0, 0,
    0, 0, 1, 0,
    tx, 0, 0, 1,
  ]);
}
function assertClose(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 3e-5) {
    throw new Error(`${label}: expected ${expected}, got ${actual}`);
  }
}
function compareVec3ToPacked4(actual: Float32Array, expected: Float32Array, label: string): void {
  for (let vertex = 0; vertex < 3; vertex += 1) {
    for (let component = 0; component < 3; component += 1) {
      assertClose(actual[vertex * 4 + component]!, expected[vertex * 3 + component]!, `${label} v${vertex} c${component}`);
    }
  }
}
function compareVec4(actual: Float32Array, expected: Float32Array, label: string): void {
  for (let index = 0; index < 12; index += 1) {
    assertClose(actual[index]!, expected[index]!, `${label} component ${index}`);
  }
}

export async function runGltfSkinningPntSharedEncoderGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const owned: GPUBuffer[] = [];
  const instances: GltfGpuSkinningPntInstance[] = [];
  let target: GPUTexture | undefined;
  try {
    const module = device.createShaderModule({ label: 'shared PNT pass verification WGSL', code: shader });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new Error('render shader compile failed: ' + errors.map((entry) => entry.message).join('; '));
    const pipeline = await device.createRenderPipelineAsync({
      label: 'shared PNT pass pipeline',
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
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const indexBytes = new Uint8Array(8);
    new Uint16Array(indexBytes.buffer).set([0, 1, 2]);
    const indices = device.createBuffer({
      label: 'shared PNT index buffer',
      size: 8,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    owned.push(indices);
    device.queue.writeBuffer(indices, 0, indexBytes);

    target = device.createTexture({
      label: 'shared PNT pass output',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readbacks = Array.from({ length: 8 }, (_, index) => {
      const buffer = device.createBuffer({
        label: 'shared PNT setup readback ' + index,
        size: index < 6 ? 48 : 20,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      owned.push(buffer);
      return buffer;
    });
    const pixelReadback = device.createBuffer({
      label: 'shared PNT pixel setup readback',
      size: ROW_BYTES * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(pixelReadback);

    const sourceA = makeSource(true);
    const sourceB = makeSource(false);
    const instanceA = await createGltfGpuSkinningPntInstance(device, sourceA, { drawArgs: { indexCount: 3 } });
    instances.push(instanceA);
    const instanceB = await createGltfGpuSkinningPntInstance(device, sourceB, { drawArgs: { indexCount: 3 } });
    instances.push(instanceB);
    if (instanceA.drawBuffers.positions === instanceB.drawBuffers.positions ||
        instanceA.indirectArgsBuffer === instanceB.indirectArgsBuffer) {
      throw new Error('PNT instances unexpectedly share output or indirect buffers');
    }

    const poseA = pose(1.25, 1.1, 0.02);
    const poseB = pose(0.85, 1.3, -0.03);
    const cpuA = skinPntAttributesCpu(sourceA, poseA);
    const cpuB = skinPntAttributesCpu(sourceB, poseB);
    const frameA = instanceA.beginFrame(poseA);
    const frameB = instanceB.beginFrame(poseB);
    const encoder = device.createCommandEncoder({ label: 'shared PNT multi-instance frame' });
    frameA.encode(encoder);
    frameB.encode(encoder);
    const render = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    const bind = (buffers: GltfGpuSkinningPntInstance['drawBuffers']) => (pass: {
      setPipeline(pipeline: GPURenderPipeline): void;
      setVertexBuffer(slot: number, buffer: GPUBuffer): void;
      setIndexBuffer(buffer: GPUBuffer, format: GPUIndexFormat): void;
    }) => {
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, buffers.positions);
      pass.setVertexBuffer(1, buffers.normals);
      pass.setVertexBuffer(2, buffers.tangents);
      pass.setIndexBuffer(indices, 'uint16');
    };
    frameA.draw(render, bind(instanceA.drawBuffers));
    frameB.draw(render, bind(instanceB.drawBuffers));
    render.end();

    const outputBuffers = [
      instanceA.drawBuffers.positions, instanceA.drawBuffers.normals, instanceA.drawBuffers.tangents,
      instanceB.drawBuffers.positions, instanceB.drawBuffers.normals, instanceB.drawBuffers.tangents,
    ];
    outputBuffers.forEach((buffer, index) => encoder.copyBufferToBuffer(buffer, 0, readbacks[index]!, 0, 48));
    encoder.copyBufferToBuffer(instanceA.indirectArgsBuffer, 0, readbacks[6]!, 0, 20);
    encoder.copyBufferToBuffer(instanceB.indirectArgsBuffer, 0, readbacks[7]!, 0, 20);
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: pixelReadback, bytesPerRow: ROW_BYTES, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    frameA.markSubmitted();
    frameB.markSubmitted();

    await Promise.all([...readbacks, pixelReadback].map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    try {
      const actual = readbacks.slice(0, 6).map((buffer) => new Float32Array(buffer.getMappedRange().slice(0)));
      compareVec3ToPacked4(actual[0]!, cpuA.positions, 'instance A positions');
      compareVec3ToPacked4(actual[1]!, cpuA.normals, 'instance A normals');
      compareVec4(actual[2]!, cpuA.tangents, 'instance A tangents');
      compareVec3ToPacked4(actual[3]!, cpuB.positions, 'instance B positions');
      compareVec3ToPacked4(actual[4]!, cpuB.normals, 'instance B normals');
      compareVec4(actual[5]!, cpuB.tangents, 'instance B tangents');
      for (const [index, readback] of [readbacks[6]!, readbacks[7]!].entries()) {
        const args = new Uint32Array(readback.getMappedRange().slice(0));
        if (args[0] !== 3 || args[1] !== 1 || args[2] !== 0 || args[3] !== 0 || args[4] !== 0) {
          throw new Error('instance ' + index + ' indirect args are invalid: ' + Array.from(args).join(','));
        }
      }
      const pixels = new Uint8Array(pixelReadback.getMappedRange().slice(0));
      for (const x of [4, 23]) {
        const offset = 8 * ROW_BYTES + x * 4;
        const rgba = Array.from(pixels.subarray(offset, offset + 4));
        if (rgba[1]! < 180 || rgba[3] !== 255) throw new Error('shared render pass output missing valid PNT draw at x=' + x + ': ' + rgba.join(','));
      }
    } finally {
      for (const buffer of [...readbacks, pixelReadback]) buffer.unmap();
    }
    await device.queue.onSubmittedWorkDone();
    return 'PASS: two independent PNT instances encoded their skin/tangent/status/gate work into one command encoder, drew in one shared render pass, and submitted once. CPU output comparisons and pixel checks used setup-only readback.';
  } finally {
    for (const instance of instances) instance.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* best effort */ } }
    target?.destroy();
    device.destroy();
  }
}
