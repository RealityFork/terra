import {
  evaluateTerraDirectionalShadowPcf,
  terraDirectionalShadowSoftPcfWgsl,
  type TerraDirectionalShadowPcfPattern,
} from '../src/terra/lighting/shadows/directional-shadow-filter.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const SIZE = 8;
interface FixtureQuery {
  readonly u: number;
  readonly v: number;
  readonly depth: number;
  readonly bias: number;
  readonly pattern: TerraDirectionalShadowPcfPattern;
}
const queries: readonly FixtureQuery[] = [
  { u: 0.5, v: 0.5, depth: 0.5, bias: 0, pattern: 'cross5' },
  { u: 0.5, v: 0.5, depth: 0.5, bias: 0, pattern: 'box9' },
  { u: 0.5, v: 0.5, depth: 0.5, bias: 0.249, pattern: 'cross5' },
  { u: 0.5, v: 0.5, depth: 0.5, bias: 0.25, pattern: 'cross5' },
  { u: 0, v: 0.5, depth: 0.5, bias: 0, pattern: 'box9' },
  { u: -0.001, v: 0.5, depth: 0.5, bias: 0, pattern: 'cross5' },
  { u: 0.5, v: 0.5, depth: 1.01, bias: 0, pattern: 'box9' },
];
function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const resources: Array<GPUBuffer | GPUTexture> = [];
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  try {
    const depthValues = new Float32Array(SIZE * SIZE).fill(0.75);
    depthValues[4 * SIZE + 4] = 0.25;
    const depthInput = device.createBuffer({
      label: 'PCF fixture known depth values',
      size: depthValues.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    resources.push(depthInput);
    device.queue.writeBuffer(depthInput, 0, depthValues);

    const depthTexture = device.createTexture({
      label: 'PCF fixture depth-comparison texture',
      size: [SIZE, SIZE, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    resources.push(depthTexture);

    const depthWriter = device.createShaderModule({ label: 'PCF fixture depth writer', code: `
      @group(0) @binding(0) var<storage, read> values: array<f32>;
      struct VertexOut { @builtin(position) position: vec4<f32> };
      @vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
        var vertices = array<vec2<f32>, 3>(
          vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
        var out: VertexOut;
        out.position = vec4<f32>(vertices[index], 0.0, 1.0);
        return out;
      }
      @fragment fn fs(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
        let x = u32(position.x);
        let y = u32(position.y);
        return values[y * ${SIZE}u + x];
      }
    ` });
    const depthWriterInfo = await depthWriter.getCompilationInfo();
    assert(!depthWriterInfo.messages.some(message => message.type === 'error'),
      'depth-writer WGSL compilation failed: ' + depthWriterInfo.messages.map(message => message.message).join(' | '));

    const queryRecords = device.createBuffer({
      label: 'PCF fixture query records',
      size: queries.length * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    resources.push(queryRecords);
    const packed = new Float32Array(queries.length * 8);
    queries.forEach((query, index) => {
      const offset = index * 8;
      packed[offset] = query.u;
      packed[offset + 1] = query.v;
      packed[offset + 2] = query.depth;
      packed[offset + 3] = query.bias;
      packed[offset + 4] = query.pattern === 'cross5' ? 0 : 1;
    });
    device.queue.writeBuffer(queryRecords, 0, packed);

    const output = device.createBuffer({
      label: 'PCF fixture visibility results',
      size: queries.length * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    resources.push(output);
    const readback = device.createBuffer({
      label: 'PCF fixture visibility readback',
      size: queries.length * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(readback);

    const receiverCode = terraDirectionalShadowSoftPcfWgsl + `
        struct Query {
          uvDepthBias: vec4<f32>,
          pattern: u32,
          pad0: u32,
          pad1: u32,
          pad2: u32,
        }
        @group(0) @binding(2) var<storage, read> queryRecords: array<Query>;
        @group(0) @binding(3) var<storage, read_write> visibilityResults: array<f32>;
        @compute @workgroup_size(8)
        fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
          let index = invocation.x;
          if (index >= ${queries.length}u) { return; }
          let query = queryRecords[index];
          var visibility = 1.0;
          if (query.pattern == 0u) {
            visibility = terraDirectionalShadowPcfCross5(
              query.uvDepthBias.xy, query.uvDepthBias.z, query.uvDepthBias.w);
          } else {
            visibility = terraDirectionalShadowPcfBox9(
              query.uvDepthBias.xy, query.uvDepthBias.z, query.uvDepthBias.w);
          }
          visibilityResults[index] = visibility;
        }
      `;
    assert(typeof receiverCode === 'string' && receiverCode.length > 0,
      'receiver shader source is missing');
    let receiverModule: GPUShaderModule;
    try {
      receiverModule = device.createShaderModule({
        label: 'fixed-tap directional PCF WGSL',
        code: receiverCode,
      });
    } catch (error) {
      throw new Error('WebGPU rejected the receiver shader descriptor (source length ' +
        receiverCode.length + '): ' + (error instanceof Error ? error.message : String(error)), { cause: error });
    }
    const receiverInfo = await receiverModule.getCompilationInfo();
    const receiverErrors = receiverInfo.messages.filter(message => message.type === 'error');
    assert(receiverErrors.length === 0,
      'receiver WGSL compilation failed: ' + receiverErrors.map(message => message.message).join(' | '));

    device.pushErrorScope('validation');
    let depthPipeline: GPURenderPipeline | undefined;
    let receiverPipeline: GPUComputePipeline | undefined;
    try {
      depthPipeline = device.createRenderPipeline({
        label: 'PCF fixture known depth texture writer',
        layout: 'auto',
        vertex: { module: depthWriter, entryPoint: 'vs' },
        fragment: { module: depthWriter, entryPoint: 'fs', targets: [] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
      });
      receiverPipeline = device.createComputePipeline({
        label: 'fixed-tap PCF numerical receiver',
        layout: 'auto',
        compute: { module: receiverModule, entryPoint: 'main' },
      });
    } finally {
      const validation = await device.popErrorScope();
      assert(validation === null, 'PCF pipeline validation failed: ' + (validation?.message ?? ''));
    }
    assert(depthPipeline && receiverPipeline, 'PCF pipelines were not created');

    const depthGroup = device.createBindGroup({
      layout: depthPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: depthInput, size: depthValues.byteLength } }],
    });
    const fill = device.createCommandEncoder({ label: 'PCF fixture depth texture initialization' });
    const depthPass = fill.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthLoadOp: 'clear',
        depthClearValue: 1,
        depthStoreOp: 'store',
      },
    });
    depthPass.setPipeline(depthPipeline);
    depthPass.setBindGroup(0, depthGroup);
    depthPass.draw(3);
    depthPass.end();
    device.queue.submit([fill.finish()]);

    const sampler = device.createSampler({
      compare: 'less-equal',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'nearest',
      minFilter: 'nearest',
      mipmapFilter: 'nearest',
    });
    const receiverGroup = device.createBindGroup({
      layout: receiverPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: depthTexture.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: { buffer: queryRecords, size: queries.length * 32 } },
        { binding: 3, resource: { buffer: output, size: queries.length * 4 } },
      ],
    });
    const compute = device.createCommandEncoder({ label: 'PCF fixture visibility queries' });
    const pass = compute.beginComputePass();
    pass.setPipeline(receiverPipeline);
    pass.setBindGroup(0, receiverGroup);
    pass.dispatchWorkgroups(Math.ceil(queries.length / 8));
    pass.end();
    compute.copyBufferToBuffer(output, 0, readback, 0, queries.length * 4);
    device.queue.submit([compute.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu = Array.from(new Float32Array(readback.getMappedRange().slice(0)));
    readback.unmap();

    const cpu = queries.map(query => evaluateTerraDirectionalShadowPcf({
      width: SIZE,
      height: SIZE,
      depth: depthValues,
      u: query.u,
      v: query.v,
      receiverDepth: query.depth,
      receiverBias: query.bias,
      pattern: query.pattern,
    }));
    for (let index = 0; index < queries.length; index += 1) {
      assert(Math.abs(gpu[index]! - cpu[index]!) <= 1e-6,
        'GPU/CPU PCF mismatch at query ' + index + ': gpu=' + gpu[index] + ', cpu=' + cpu[index]);
    }
    assert(Math.abs(gpu[0]! - 0.8) <= 1e-6, 'cross5 center visibility should be 4/5; got ' + gpu[0]);
    assert(Math.abs(gpu[1]! - 8 / 9) <= 1e-6, 'box9 center visibility should be 8/9; got ' + gpu[1]);
    assert(gpu[3] === 1, 'receiver bias boundary should make center comparison lit');
    assert(gpu[5] === 1 && gpu[6] === 1, 'out-of-map receivers must be lit');
    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));
    result.textContent = JSON.stringify({
      status: 'PASS',
      queries: queries.map((query, index) => ({ ...query, gpu: gpu[index], cpu: cpu[index] })),
      note: 'Validates fixed-tap depth comparison and CPU/WGSL parity only; no viewer integration or performance claim.',
    }, null, 2);
  } finally {
    for (const resource of resources) {
      try {
        if ('mapState' in resource && resource.mapState === 'mapped') resource.unmap();
        resource.destroy();
      } catch { /* preserve fixture diagnostics */ }
    }
    device.destroy();
  }
}
void run().catch(error => {
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
