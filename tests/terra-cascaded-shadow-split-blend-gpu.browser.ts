import { createCascadedDirectionalShadowMaps } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import {
  evaluateTerraCascadedVisibilityBlend,
  createCascadedDirectionalShadowPcfBlendWgsl,
} from '../src/terra/lighting/shadows/cascaded-shadow-split-blend.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const SIZE = 8;
const CASCADE_COUNT = 3;
const OVERLAP = 0.5;
const views = [0.75, 1, 1.25, 1.5, 2, 1, 1, 1, 0.5] as const;
const biases = [0, 0, 0, 0, 0, 0, 0, 0, 0.25] as const;
const insideClip = [0, 0, 0.5, 1] as const;
const outsideClip = [3, 0, 0.5, 1] as const;
const clips = [
  [insideClip, insideClip, insideClip],
  [insideClip, insideClip, insideClip],
  [insideClip, insideClip, insideClip],
  [insideClip, insideClip, insideClip],
  [insideClip, insideClip, insideClip],
  [insideClip, outsideClip, insideClip],
  [outsideClip, insideClip, insideClip],
  [outsideClip, outsideClip, insideClip],
  [insideClip, insideClip, insideClip],
] as const;
const emptyMasks = [
  [true, true, true], [true, true, true], [true, true, true],
  [true, true, true], [true, true, true], [true, false, true],
  [false, true, true], [false, false, true], [true, true, true],
] as const;
const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function singlePixelCaster(): Float32Array {
  return new Float32Array([
    0, -0.25, 0.25, 0.25, -0.25, 0.25, 0, 0, 0.25,
    0.25, -0.25, 0.25, 0.25, 0, 0.25, 0, 0, 0.25,
  ]);
}
async function runPattern(
  device: GPUDevice,
  shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>>,
  pattern: 'cross5' | 'box9',
): Promise<{ gpu: number[]; cpu: number[] }> {
  const queryCount = views.length;
  const code = createCascadedDirectionalShadowPcfBlendWgsl(CASCADE_COUNT, pattern, OVERLAP) + `
    struct Query {
      viewDepth: f32,
      receiverBias: f32,
      pad0: u32,
      pad1: u32,
      clip0: vec4<f32>,
      clip1: vec4<f32>,
      clip2: vec4<f32>,
    }
    @group(0) @binding(4) var<storage, read> queryRecords: array<Query>;
    @group(0) @binding(5) var<storage, read_write> results: array<f32>;
    @compute @workgroup_size(8)
    fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
      let index = invocation.x;
      if (index >= ${queryCount}u) { return; }
      let query = queryRecords[index];
      let splits = array<f32, 3>(1.0, 2.0, 3.0);
      let positions = array<vec4<f32>, 3>(query.clip0, query.clip1, query.clip2);
      results[index] = terraCascadedDirectionalShadowBlended(
        query.viewDepth, splits, positions, query.receiverBias);
    }
  `;
  const module = device.createShaderModule({ label: 'split-blended ' + pattern + ' CSM WGSL', code });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');
  assert(errors.length === 0, pattern + ' split-blend WGSL failed: ' + errors.map(error => error.message).join(' | '));
  device.pushErrorScope('validation');
  let pipeline: GPUComputePipeline | undefined;
  try {
    pipeline = device.createComputePipeline({
      label: 'split-blended ' + pattern + ' CSM pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  } finally {
    const validation = await device.popErrorScope();
    assert(validation === null, pattern + ' split-blend pipeline validation failed: ' + (validation?.message ?? ''));
  }
  assert(pipeline !== undefined, pattern + ' split-blend pipeline was not created');

  const queryBuffer = device.createBuffer({
    size: queryCount * 64,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    label: pattern + ' blend query records',
  });
  const outputBuffer = device.createBuffer({
    size: queryCount * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    label: pattern + ' blended visibility values',
  });
  const readback = device.createBuffer({
    size: queryCount * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    label: pattern + ' blend readback',
  });
  try {
    const packed = new Float32Array(queryCount * 16);
    views.forEach((depth, index) => {
      const offset = index * 16;
      packed[offset] = depth;
      packed[offset + 1] = biases[index]!;
      packed.set(clips[index]![0], offset + 4);
      packed.set(clips[index]![1], offset + 8);
      packed.set(clips[index]![2], offset + 12);
    });
    device.queue.writeBuffer(queryBuffer, 0, packed);
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        ...shadows.depthViews.map((resource, binding) => ({ binding, resource })),
        { binding: CASCADE_COUNT, resource: shadows.comparisonSampler },
        { binding: CASCADE_COUNT + 1, resource: { buffer: queryBuffer, size: queryCount * 64 } },
        { binding: CASCADE_COUNT + 2, resource: { buffer: outputBuffer, size: queryCount * 4 } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: 'split visibility-blend fixture' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(queryCount / 8));
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, queryCount * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu = Array.from(new Float32Array(readback.getMappedRange().slice(0)));
    readback.unmap();

    const caster = new Float32Array(SIZE * SIZE).fill(1);
    caster[4 * SIZE + 4] = 0.25;
    const clear = new Float32Array(SIZE * SIZE).fill(1);
    const cpu = views.map((viewDepth, index) => evaluateTerraCascadedVisibilityBlend({
      viewDepth,
      splitFarDepths: [1, 2, 3],
      visibilities: [
        evaluateTerraDirectionalShadowPcfForFixture(pattern, caster, biases[index]!),
        evaluateTerraDirectionalShadowPcfForFixture(pattern, clear, biases[index]!),
        evaluateTerraDirectionalShadowPcfForFixture(pattern, caster, biases[index]!),
      ],
      valid: emptyMasks[index]!,
      overlapFraction: OVERLAP,
    }));
    for (let index = 0; index < queryCount; index += 1) {
      assert(Math.abs(gpu[index]! - cpu[index]!) <= 1e-6,
        pattern + ' blend GPU/CPU mismatch query ' + index + ': gpu=' + gpu[index] + ', cpu=' + cpu[index]);
    }
    return { gpu, cpu };
  } finally {
    for (const buffer of [readback, outputBuffer, queryBuffer]) {
      try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* preserve primary failure */ }
      buffer.destroy();
    }
  }
}
function evaluateTerraDirectionalShadowPcfForFixture(
  pattern: 'cross5' | 'box9',
  depth: Float32Array,
  bias: number,
): number {
  return evaluateTerraDirectionalShadowPcf({
    width: SIZE,
    height: SIZE,
    depth,
    u: 0.5,
    v: 0.5,
    receiverDepth: 0.5,
    receiverBias: bias,
    pattern,
  });
}

import { evaluateTerraDirectionalShadowPcf } from '../src/terra/lighting/shadows/directional-shadow-filter.ts';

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
      width: SIZE, height: SIZE, cascadeCount: CASCADE_COUNT,
    });
    const casterData = singlePixelCaster();
    const caster = device.createBuffer({
      size: casterData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      label: 'split-blend center caster',
    });
    const empty = device.createBuffer({
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      label: 'split-blend empty cascade',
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
    assert(Math.abs(cross.gpu[0]! - 0.8) <= 1e-6, 'cross5 overlap lower edge mismatch: ' + cross.gpu[0]);
    assert(Math.abs(box.gpu[0]! - 8 / 9) <= 1e-6, 'box9 overlap lower edge mismatch: ' + box.gpu[0]);
    assert(Math.abs(cross.gpu[1]! - (0.8 + 1) / 2) <= 1e-6, 'cross5 split midpoint should mix visibility');
    assert(Math.abs(box.gpu[1]! - (8 / 9 + 1) / 2) <= 1e-6, 'box9 split midpoint should mix visibility');
    assert(cross.gpu[2] === 1 && box.gpu[2] === 1, 'upper overlap edge should be entirely cascade 1');
    assert(cross.gpu[5] < 0.81, 'if upper projection is missing, lower valid visibility should remain');
    assert(cross.gpu[6] === 1, 'if lower projection is missing, use valid upper visibility');
    assert(cross.gpu[7] === 1, 'if both projections are missing, receiver should be lit');
    assert(cross.gpu[8] === 1 && box.gpu[8] === 1, 'bias boundary equality should produce lit visibility');
    assert(uncaptured.length === 0, 'uncaptured WebGPU error: ' + (uncaptured[0]?.message ?? ''));
    result.textContent = JSON.stringify({
      status: 'PASS',
      overlapFraction: OVERLAP,
      queries: views.map((viewDepth, index) => ({
        viewDepth,
        receiverBias: biases[index],
        lowerMapValid: emptyMasks[index]![0],
        upperMapValid: emptyMasks[index]![1],
        cross5: cross.gpu[index],
        box9: box.gpu[index],
      })),
      note: 'GPU fixture validates optional split overlap, projection coverage fallback, and visibility-only mixing. No viewer integration or performance claim.',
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
