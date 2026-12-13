import { createCascadedDirectionalShadowMaps } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import { evaluateTerraDirectionalShadowPcf } from '../src/terra/lighting/shadows/directional-shadow-filter.ts';
import { createCascadedDirectionalShadowPcfWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-filter.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const SIZE = 8;
const CASCADE_COUNT = 3;
const SPLITS = [1, 2, 3] as const;
type Pattern = 'cross5' | 'box9';
interface Query {
  readonly label: string;
  readonly viewDepth: number;
  readonly receiverDepth: number;
  readonly receiverBias: number;
  readonly u: number;
  readonly v: number;
  readonly map: 0 | 1 | 2;
}
const QUERIES: readonly Query[] = [
  { label: 'center shadow, zero bias', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0, u: 0.5, v: 0.5, map: 0 },
  { label: 'center shadow, small bias', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 1e-6, u: 0.5, v: 0.5, map: 0 },
  { label: 'center shadow, just below equality bias', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0.249999, u: 0.5, v: 0.5, map: 0 },
  { label: 'center depth equality bias', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0.25, u: 0.5, v: 0.5, map: 0 },
  { label: 'maximum normalized bias', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 1, u: 0.5, v: 0.5, map: 0 },
  { label: 'left image edge', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0, u: 0, v: 0.5625, map: 0 },
  { label: 'right image edge', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0, u: 1, v: 0.5625, map: 0 },
  { label: 'top-left image corner', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0, u: 0, v: 0, map: 0 },
  { label: 'outside map remains lit', viewDepth: 0.5, receiverDepth: 0.5, receiverBias: 0, u: -0.001, v: 0.5, map: 0 },
  { label: 'exact first split routes to map 0', viewDepth: 1, receiverDepth: 0.5, receiverBias: 0, u: 0.5, v: 0.5, map: 0 },
  { label: 'past first split routes to clear map 1', viewDepth: 1.0001, receiverDepth: 0.5, receiverBias: 0, u: 0.5, v: 0.5, map: 1 },
  { label: 'past second split routes to map 2', viewDepth: 2.0001, receiverDepth: 0.5, receiverBias: 0, u: 0.5, v: 0.5, map: 2 },
];

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function appendPixelQuad(vertices: number[], x: number, y: number, depth: number): void {
  const left = (2 * x) / SIZE - 1;
  const right = (2 * (x + 1)) / SIZE - 1;
  const top = 1 - (2 * y) / SIZE;
  const bottom = 1 - (2 * (y + 1)) / SIZE;
  vertices.push(
    left, bottom, depth, right, bottom, depth, left, top, depth,
    right, bottom, depth, right, top, depth, left, top, depth,
  );
}

function makeCaster(): { vertices: Float32Array; depthMap: Float32Array } {
  const vertices: number[] = [];
  const depthMap = new Float32Array(SIZE * SIZE).fill(1);
  const pixels = [[4, 4], [0, 4], [7, 4], [0, 0]] as const;
  for (const [x, y] of pixels) {
    appendPixelQuad(vertices, x, y, 0.25);
    depthMap[y * SIZE + x] = 0.25;
  }
  return { vertices: new Float32Array(vertices), depthMap };
}

async function runPattern(
  device: GPUDevice,
  shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>>,
  pattern: Pattern,
  depthMap: Float32Array,
): Promise<number[]> {
  const queryCount = QUERIES.length;
  const code = createCascadedDirectionalShadowPcfWgsl(CASCADE_COUNT, pattern) + `
struct EdgeBiasQuery {
  viewDepth: f32,
  receiverBias: f32,
  receiverDepth: f32,
  u: f32,
  v: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(4) var<storage, read> queries: array<EdgeBiasQuery>;
@group(0) @binding(5) var<storage, read_write> results: array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let index = invocation.x;
  if (index >= ${queryCount}u) { return; }
  let query = queries[index];
  let clip = vec4<f32>(query.u * 2.0 - 1.0, 1.0 - query.v * 2.0, query.receiverDepth, 1.0);
  let clipPositions = array<vec4<f32>, 3>(clip, clip, clip);
  let splitFarDepths = array<f32, 3>(1.0, 2.0, 3.0);
  results[index] = terraCascadedDirectionalShadow(
    query.viewDepth, splitFarDepths, clipPositions, query.receiverBias);
}
`;
  const module = device.createShaderModule({ label: 'CSM ' + pattern + ' edge/bias fixture', code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter(message => message.type === 'error');
  assert(errors.length === 0, pattern + ' WGSL compilation failed: ' + errors.map(error => error.message).join(' | '));

  device.pushErrorScope('validation');
  let pipeline: GPUComputePipeline | undefined;
  try {
    pipeline = device.createComputePipeline({
      label: 'CSM ' + pattern + ' edge/bias verifier',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  } finally {
    const validation = await device.popErrorScope();
    assert(validation === null, pattern + ' pipeline validation failed: ' + (validation?.message ?? ''));
  }
  assert(pipeline, pattern + ' pipeline was not created');

  const queryBytes = queryCount * 32;
  const resultBytes = queryCount * 4;
  const queryBuffer = device.createBuffer({
    label: pattern + ' edge/bias queries',
    size: queryBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const resultBuffer = device.createBuffer({
    label: pattern + ' edge/bias results',
    size: resultBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    label: pattern + ' edge/bias readback',
    size: resultBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const packed = new Float32Array(queryCount * 8);
    QUERIES.forEach((query, index) => {
      const base = index * 8;
      packed[base] = query.viewDepth;
      packed[base + 1] = query.receiverBias;
      packed[base + 2] = query.receiverDepth;
      packed[base + 3] = query.u;
      packed[base + 4] = query.v;
    });
    device.queue.writeBuffer(queryBuffer, 0, packed);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        ...shadows.depthViews.map((resource, binding) => ({ binding, resource })),
        { binding: CASCADE_COUNT, resource: shadows.comparisonSampler },
        { binding: CASCADE_COUNT + 1, resource: { buffer: queryBuffer, size: queryBytes } },
        { binding: CASCADE_COUNT + 2, resource: { buffer: resultBuffer, size: resultBytes } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: pattern + ' edge/bias dispatch' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(queryCount / 8));
    pass.end();
    encoder.copyBufferToBuffer(resultBuffer, 0, readback, 0, resultBytes);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = Array.from(new Float32Array(readback.getMappedRange().slice(0)));
    readback.unmap();

    const clearMap = new Float32Array(SIZE * SIZE).fill(1);
    const expected = QUERIES.map(query => evaluateTerraDirectionalShadowPcf({
      width: SIZE,
      height: SIZE,
      depth: query.map === 1 ? clearMap : depthMap,
      u: query.u,
      v: query.v,
      receiverDepth: query.receiverDepth,
      receiverBias: query.receiverBias,
      pattern,
    }));
    for (let index = 0; index < queryCount; index += 1) {
      assert(Math.abs(values[index]! - expected[index]!) <= 1e-6,
        pattern + ' CPU/GPU mismatch for "' + QUERIES[index]!.label +
        '": gpu=' + values[index] + ', cpu=' + expected[index]);
    }
    return values;
  } finally {
    for (const buffer of [readback, resultBuffer, queryBuffer]) {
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
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  let shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  const casterBuffers: GPUBuffer[] = [];
  try {
    shadows = await createCascadedDirectionalShadowMaps(device, {
      width: SIZE, height: SIZE, cascadeCount: CASCADE_COUNT,
    });
    const { vertices, depthMap } = makeCaster();
    const caster = device.createBuffer({
      label: 'edge and center CSM casters',
      size: vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const clearCaster = device.createBuffer({
      label: 'empty middle cascade caster',
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    casterBuffers.push(caster, clearCaster);
    device.queue.writeBuffer(caster, 0, vertices);
    shadows.renderCastersAndSubmit([
      { positions: caster, vertexCount: vertices.length / 3 },
      { positions: clearCaster, vertexCount: 0 },
      { positions: caster, vertexCount: vertices.length / 3 },
    ], [
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    ]);

    const cross5 = await runPattern(device, shadows, 'cross5', depthMap);
    const box9 = await runPattern(device, shadows, 'box9', depthMap);
    const expectPair = (label: string, crossIndex: number, expectedCross: number, expectedBox: number) => {
      assert(Math.abs(cross5[crossIndex]! - expectedCross) < 1e-6 &&
        Math.abs(box9[crossIndex]! - expectedBox) < 1e-6,
      label + ' expected cross5/box9 ' + expectedCross + '/' + expectedBox +
        ', got ' + cross5[crossIndex] + '/' + box9[crossIndex]);
    };
    expectPair('center kernel difference', 0, 0.8, Math.fround(8 / 9));
    expectPair('small bias preserves blocker', 1, 0.8, Math.fround(8 / 9));
    expectPair('bias just below depth equality preserves blocker', 2, 0.8, Math.fround(8 / 9));
    assert(cross5[3] === 1 && box9[3] === 1, 'bias exactly at stored-depth equality must light all taps');
    assert(cross5[4] === 1 && box9[4] === 1, 'maximum normalized bias must be fully lit');
    expectPair('left clamp-to-edge taps', 5, 0.6, Math.fround(7 / 9));
    expectPair('right-edge clamp duplicates the last texel for all horizontal taps', 6, 0.4, Math.fround(6 / 9));
    expectPair('corner clamp-to-edge duplicates both corner axes', 7, 0.4, Math.fround(5 / 9));
    assert(cross5[8] === 1 && box9[8] === 1, 'outside-map receiver must be lit');
    expectPair('exact first split', 9, 0.8, Math.fround(8 / 9));
    assert(cross5[10] === 1 && box9[10] === 1, 'post-split clear map must be lit');
    expectPair('post-second-split caster map', 11, 0.8, Math.fround(8 / 9));
    assert(uncaptured.length === 0, 'uncaptured GPU error: ' + (uncaptured[0]?.message ?? ''));

    output.textContent = JSON.stringify({
      status: 'PASS',
      dimensions: [SIZE, SIZE],
      splits: SPLITS,
      results: QUERIES.map((query, index) => ({
        query: query.label,
        viewDepth: query.viewDepth,
        receiverDepth: query.receiverDepth,
        receiverBias: query.receiverBias,
        uv: [query.u, query.v],
        cross5: cross5[index],
        box9: box9[index],
      })),
      note: 'Numerical depth-map fixture only; validates generated shader sampling, cascade selection and normalized bias. No viewer visual-quality or performance claim.',
    }, null, 2);
  } finally {
    shadows?.destroy();
    for (const buffer of casterBuffers) buffer.destroy();
    device.destroy();
  }
}

void run().catch(error => {
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
