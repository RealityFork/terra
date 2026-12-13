import { createCascadedDirectionalShadowMaps } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import { createCascadedDirectionalShadowPcfBlendWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-split-blend.ts';
import { fitCascadedShadowBlendMaps } from '../src/terra/lighting/shadows/cascaded-shadow-blend-fit.ts';
import type { CascadedShadowVec3, PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const SIZE = 32;
const OVERLAP_FRACTION = 0.5;
const NEAR = 1;
const FAR = 9;
const SPLIT = 5;
const RECEIVER_DEPTHS = [4, 4.5, 5, 5.5, 6] as const;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 2,
  aspect: 1,
  nearDistance: NEAR,
  farDistance: FAR,
};
const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function transformWorldToClip(matrix: Float32Array, point: CascadedShadowVec3): readonly [number, number, number, number] {
  const [x, y, z] = point;
  return [
    Math.fround(matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!),
    Math.fround(matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!),
    Math.fround(matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!),
    Math.fround(matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!),
  ];
}

function clipIsInside(clip: readonly [number, number, number, number]): boolean {
  if (!(clip[3] > 0)) return false;
  const x = clip[0] / clip[3];
  const y = clip[1] / clip[3];
  const z = clip[2] / clip[3];
  const u = x * 0.5 + 0.5;
  const v = 0.5 - y * 0.5;
  return u >= 0 && u <= 1 && v >= 0 && v <= 1 && z >= 0 && z <= 1;
}

function makeWorldCaster(): Float32Array {
  // Wide square, in front of all receivers in cascade 0. The upper cascade is
  // intentionally cleared so the shader's transition must blend 0 toward 1.
  const z = -3.5;
  const extent = 3;
  return new Float32Array([
    -extent, -extent, z, extent, -extent, z, -extent, extent, z,
    extent, -extent, z, extent, extent, z, -extent, extent, z,
  ]);
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  const casterBuffers: GPUBuffer[] = [];
  let shadows: Awaited<ReturnType<typeof createCascadedDirectionalShadowMaps>> | undefined;
  let queries: GPUBuffer | undefined;
  let results: GPUBuffer | undefined;
  let readback: GPUBuffer | undefined;
  try {
    const prepared = fitCascadedShadowBlendMaps(camera, [0, 0, -1], {
      nearDistance: NEAR,
      farDistance: FAR,
      cascadeCount: 2,
      logarithmicBlend: 0,
      width: SIZE,
      height: SIZE,
      lightDepthPadding: 0,
      overlapFraction: OVERLAP_FRACTION,
    });
    assert(prepared.splits.boundaries[1] === SPLIT, 'fixture split should be exactly 5');
    assert(prepared.halfWidths[0] === 1, 'blend half width should be 1');
    assert(prepared.receiverRanges[0]!.nearDistance === 1 && prepared.receiverRanges[0]!.farDistance === 6,
      'lower fit should cover [1,6]');
    assert(prepared.receiverRanges[1]!.nearDistance === 4 && prepared.receiverRanges[1]!.farDistance === 9,
      'upper fit should cover [4,9]');

    const worldPoints = RECEIVER_DEPTHS.map(depth => [0, 0, -depth] as const);
    const clips = worldPoints.map(point => prepared.fits.map(fit =>
      transformWorldToClip(fit.lightViewProjection, point)));
    for (let index = 0; index < clips.length; index += 1) {
      assert(clips[index]!.length === 2 &&
        clips[index]!.every(clipIsInside),
      'both fitted maps must cover receiver depth ' + RECEIVER_DEPTHS[index] + ' inside the blend band; clips=' +
        JSON.stringify(clips[index]));
    }

    shadows = await createCascadedDirectionalShadowMaps(device, {
      width: SIZE,
      height: SIZE,
      cascadeCount: 2,
    });
    const casterData = makeWorldCaster();
    const lowerCaster = device.createBuffer({
      label: 'lower-cascade front blocker',
      size: casterData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const emptyCaster = device.createBuffer({
      label: 'empty upper cascade',
      size: 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    casterBuffers.push(lowerCaster, emptyCaster);
    device.queue.writeBuffer(lowerCaster, 0, casterData);
    shadows.renderCastersAndSubmit(
      [
        { positions: lowerCaster, vertexCount: 6 },
        { positions: emptyCaster, vertexCount: 0 },
      ],
      prepared.fits.map(fit => fit.lightViewProjection),
    );

    const queryCount = worldPoints.length;
    const code = createCascadedDirectionalShadowPcfBlendWgsl(2, 'cross5', OVERLAP_FRACTION) + `
struct BlendFitQuery {
  viewDepth: f32,
  receiverBias: f32,
  pad0: u32,
  pad1: u32,
  lowerClip: vec4<f32>,
  upperClip: vec4<f32>,
}
@group(0) @binding(3) var<storage, read> queryRecords: array<BlendFitQuery>;
@group(0) @binding(4) var<storage, read_write> visibilityResults: array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let index = invocation.x;
  if (index >= ${queryCount}u) { return; }
  let query = queryRecords[index];
  let splitDepths = array<f32, 2>(5.0, 9.0);
  let fittedClipPositions = array<vec4<f32>, 2>(query.lowerClip, query.upperClip);
  visibilityResults[index] = terraCascadedDirectionalShadowBlended(
    query.viewDepth, splitDepths, fittedClipPositions, query.receiverBias);
}
`;
    const module = device.createShaderModule({ label: 'fit-driven split blend WGSL', code });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(message => message.type === 'error');
    assert(errors.length === 0, 'fit-driven WGSL compilation failed: ' + errors.map(error => error.message).join(' | '));

    device.pushErrorScope('validation');
    let pipeline: GPUComputePipeline | undefined;
    try {
      pipeline = device.createComputePipeline({
        label: 'fit-driven CSM blend verifier',
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
    } finally {
      const validation = await device.popErrorScope();
      assert(validation === null, 'fit-driven pipeline validation failed: ' + (validation?.message ?? ''));
    }
    assert(pipeline, 'fit-driven CSM pipeline was not created');

    const queryBytes = queryCount * 48;
    const resultBytes = queryCount * 4;
    queries = device.createBuffer({
      label: 'receiver world-point fitted clips',
      size: queryBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    results = device.createBuffer({
      label: 'fitted-map blended visibility',
      size: resultBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    readback = device.createBuffer({
      label: 'fitted-map visibility readback',
      size: resultBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const packed = new Float32Array(queryCount * 12);
    RECEIVER_DEPTHS.forEach((depth, index) => {
      const base = index * 12;
      packed[base] = depth;
      packed[base + 1] = 0;
      packed.set(clips[index]![0]!, base + 4);
      packed.set(clips[index]![1]!, base + 8);
    });
    device.queue.writeBuffer(queries, 0, packed);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: shadows.depthViews[0]! },
        { binding: 1, resource: shadows.depthViews[1]! },
        { binding: 2, resource: shadows.comparisonSampler },
        { binding: 3, resource: { buffer: queries, size: queryBytes } },
        { binding: 4, resource: { buffer: results, size: resultBytes } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: 'fit-driven CSM transition dispatch' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(queryCount / 8));
    pass.end();
    encoder.copyBufferToBuffer(results, 0, readback, 0, resultBytes);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const visibility = Array.from(new Float32Array(readback.getMappedRange().slice(0)));
    readback.unmap();

    const expected = RECEIVER_DEPTHS.map(depth =>
      Math.fround(Math.min(1, Math.max(0, (depth - 4) / 2))));
    for (let index = 0; index < queryCount; index += 1) {
      assert(Math.abs(visibility[index]! - expected[index]!) <= 0.02,
        'fitted-map transition mismatch at receiver depth ' + RECEIVER_DEPTHS[index] +
        ': expected approximately ' + expected[index] + ', got ' + visibility[index]);
      if (index > 0) {
        assert(visibility[index]! + 1e-6 >= visibility[index - 1]!,
          'visibility should increase monotonically through the fitted transition band');
      }
    }
    assert(visibility[0]! < 0.05, 'lower overlap endpoint should be covered by shadowed lower map');
    assert(Math.abs(visibility[2]! - 0.5) < 0.02, 'split midpoint should blend lower shadow to upper clear map');
    assert(visibility[4]! > 0.95, 'upper overlap endpoint should be lit by the clear upper map');
    assert(uncaptured.length === 0, 'uncaptured GPU error: ' + (uncaptured[0]?.message ?? ''));

    output.textContent = JSON.stringify({
      status: 'PASS',
      hardSplitDepth: SPLIT,
      overlapBand: [4, 6],
      receiverRanges: prepared.receiverRanges.map(range => [range.nearDistance, range.farDistance]),
      mapCoverageAtEachProbe: clips.map((pair, index) => ({
        receiverDepth: RECEIVER_DEPTHS[index],
        lower: clipIsInside(pair[0]!),
        upper: clipIsInside(pair[1]!),
      })),
      visibility,
      expectedApproximateVisibility: expected,
      note: 'Actual fitted matrices render into actual CSM maps; clip positions are derived from the same world-space receiver probes and fit matrices. No manual clip-space positions, viewer integration, or performance claim.',
    }, null, 2);
  } finally {
    for (const buffer of [readback, results, queries, ...casterBuffers]) {
      if (!buffer) continue;
      try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* preserve primary failure */ }
      buffer.destroy();
    }
    shadows?.destroy();
    device.destroy();
  }
}

void run().catch(error => {
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error));
});
