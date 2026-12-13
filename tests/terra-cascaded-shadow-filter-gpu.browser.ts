import { createCascadedDirectionalShadowMaps } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import { evaluateTerraDirectionalShadowPcf } from '../src/terra/lighting/shadows/directional-shadow-filter.ts';
import { createCascadedDirectionalShadowPcfWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-filter.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const SIZE = 8;
const CASCADE_COUNT = 3;
const SPLITS = [1, 2, 3] as const;
const views = [1, 1.001, 2, 2.001, 0.5, 2.5] as const;
const biases = [0, 0, 0, 0, 0.25, 0.25] as const;
const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function singlePixelCaster(): Float32Array {
  // Covers the center texel at (4,4) for an 8x8 identity-projected depth map.
  const left = 0;
  const right = 0.25;
  const bottom = -0.25;
  const top = 0;
  const depth = 0.25;
  return new Float32Array([
    left, bottom, depth, right, bottom, depth, left, top, depth,
    right, bottom, depth, right, top, depth, left, top, depth,
  ]);
}
async function runPattern(
  device: GPUDevice,
  shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>>,
  pattern: 'cross5' | 'box9',
): Promise<{ gpu: number[]; cpu: number[] }> {
  const shaderSource = createCascadedDirectionalShadowPcfWgsl(CASCADE_COUNT, pattern) + `
    struct Query {
      viewDepth: f32,
      receiverBias: f32,
      pad0: u32,
      pad1: u32,
    }
    @group(0) @binding(4) var<storage, read> queries: array<Query>;
    @group(0) @binding(5) var<storage, read_write> results: array<f32>;
    @compute @workgroup_size(8)
    fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
      let index = invocation.x;
      if (index >= ${views.length}u) { return; }
      let clipPositions = array<vec4<f32>, 3>(
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
      );
      let splitFarDepths = array<f32, 3>(1.0, 2.0, 3.0);
      let query = queries[index];
      results[index] = terraCascadedDirectionalShadow(
        query.viewDepth, splitFarDepths, clipPositions, query.receiverBias);
    }
  `;
  const module = device.createShaderModule({ label: 'generated cascaded ' + pattern + ' PCF adapter', code: shaderSource });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');
  assert(errors.length === 0, pattern + ' adapter WGSL failed: ' + errors.map(error => error.message).join(' | '));

  device.pushErrorScope('validation');
  let pipeline: GPUComputePipeline | undefined;
  try {
    pipeline = device.createComputePipeline({
      label: 'generated cascaded ' + pattern + ' PCF compute verifier',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  } finally {
    const validation = await device.popErrorScope();
    assert(validation === null, pattern + ' adapter pipeline validation failed: ' + (validation?.message ?? ''));
  }
  assert(pipeline !== undefined, pattern + ' adapter compute pipeline was not created');

  const queryBuffer = device.createBuffer({
    size: views.length * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    label: pattern + ' cascade query inputs',
  });
  const outputBuffer = device.createBuffer({
    size: views.length * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    label: pattern + ' cascade visibility output',
  });
  const readback = device.createBuffer({
    size: views.length * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    label: pattern + ' cascade visibility readback',
  });
  try {
    const queryData = new Float32Array(views.length * 4);
    views.forEach((depth, index) => {
      queryData[index * 4] = depth;
      queryData[index * 4 + 1] = biases[index]!;
    });
    device.queue.writeBuffer(queryBuffer, 0, queryData);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        ...shadows.depthViews.map((resource, binding) => ({ binding, resource })),
        { binding: CASCADE_COUNT, resource: shadows.comparisonSampler },
        { binding: CASCADE_COUNT + 1, resource: { buffer: queryBuffer, size: views.length * 16 } },
        { binding: CASCADE_COUNT + 2, resource: { buffer: outputBuffer, size: views.length * 4 } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: pattern + ' generated CSM adapter test' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, views.length * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu = Array.from(new Float32Array(readback.getMappedRange().slice(0)));
    readback.unmap();

    const clearDepths = new Float32Array(SIZE * SIZE).fill(1);
    const casterDepths = new Float32Array(SIZE * SIZE).fill(1);
    casterDepths[4 * SIZE + 4] = 0.25;
    const cpu = views.map((viewDepth, index) => {
      const selectedDepths = viewDepth <= SPLITS[0] ? casterDepths
        : viewDepth <= SPLITS[1] ? clearDepths
          : casterDepths;
      return evaluateTerraDirectionalShadowPcf({
        width: SIZE,
        height: SIZE,
        depth: selectedDepths,
        u: 0.5,
        v: 0.5,
        receiverDepth: 0.5,
        receiverBias: biases[index]!,
        pattern,
      });
    });
    for (let index = 0; index < views.length; index += 1) {
      assert(Math.abs(gpu[index]! - cpu[index]!) <= 1e-6,
        pattern + ' adapter selection/CPU mismatch at view depth ' + views[index] +
        ': gpu=' + gpu[index] + ', cpu=' + cpu[index]);
    }
    return { gpu, cpu };
  } finally {
    for (const buffer of [readback, outputBuffer, queryBuffer]) {
      try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* preserve fixture failure */ }
      buffer.destroy();
    }
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  let shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  try {
    shadows = await createCascadedDirectionalShadowMaps(device, {
      width: SIZE,
      height: SIZE,
      cascadeCount: CASCADE_COUNT,
    });
    const casterData = singlePixelCaster();
    const caster = device.createBuffer({
      label: 'single center-texel CSM caster',
      size: casterData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const empty = device.createBuffer({
      label: 'empty middle cascade caster',
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(caster, empty);
    device.queue.writeBuffer(caster, 0, casterData);
    shadows.renderCastersAndSubmit([
      { positions: caster, vertexCount: 6 },
      { positions: empty, vertexCount: 0 },
      { positions: caster, vertexCount: 6 },
    ], [identity, identity, identity]);

    const cross = await runPattern(device, shadows, 'cross5');
    const box = await runPattern(device, shadows, 'box9');
    assert(Math.abs(cross.gpu[0]! - 0.8) <= 1e-6, 'cross5 first cascade should return 4/5; got ' + cross.gpu[0]);
    assert(box.gpu[0] === Math.fround(8 / 9), 'box9 first cascade should return 8/9; got ' + box.gpu[0]);
    assert(cross.gpu[1] === 1 && cross.gpu[2] === 1, 'split routing should select clear cascade 1 at depth > 1 and <= 2');
    assert(Math.abs(cross.gpu[3]! - 0.8) <= 1e-6 && Math.abs(box.gpu[3]! - 8 / 9) <= 1e-6,
      'view depth just beyond second split should select the third caster map');
    assert(cross.gpu[4] === 1 && box.gpu[4] === 1, 'receiver bias at stored depth equality should light the tap');
    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));
    result.textContent = JSON.stringify({
      status: 'PASS',
      cascadeCount: CASCADE_COUNT,
      splitFarDepths: SPLITS,
      queries: views.map((viewDepth, index) => ({
        viewDepth,
        receiverBias: biases[index],
        cross5: cross.gpu[index],
        box9: box.gpu[index],
      })),
      note: 'Validates generated CSM adapter selection, depth comparison, bias and cross5/box9 kernels. No viewer integration or performance claim.',
    }, null, 2);
  } finally {
    shadows?.destroy();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}
void run().catch(error => {
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
