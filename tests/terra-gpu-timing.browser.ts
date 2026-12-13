import { createGpuTimingProfiler } from '../src/terra/gpu/gpu-timing.ts';

export interface BrowserGpuTimingReport {
  readonly lines: readonly string[];
  readonly status: 'passed' | 'skipped' | 'failed';
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function renderPasses(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  encoder: GPUCommandEncoder,
  profiler: Awaited<ReturnType<typeof createGpuTimingProfiler>>,
  labels: readonly string[],
): void {
  for (const label of labels) {
    const timestampWrites = profiler.reservePass(label);
    assert(timestampWrites !== undefined, `no timestamp slot available for ${label}`);
    const pass = encoder.beginComputePass({ label: `harness ${label}`, timestampWrites });
    pass.setPipeline(pipeline);
    pass.dispatchWorkgroups(1);
    pass.end();
  }
}

async function checkUnavailableFallback(gpu: GPU): Promise<string> {
  const adapter = await gpu.requestAdapter();
  assert(adapter !== null, 'could not request a fresh adapter for unavailable fallback');
  const device = await adapter.requestDevice();
  try {
    assert(!device.features.has('timestamp-query'), 'fallback device unexpectedly enabled timestamp-query');
    const profiler = await createGpuTimingProfiler(device, { maxPasses: 2 });
    try {
      assert(profiler.status === 'unavailable', 'disabled feature did not report unavailable status');
      assert(profiler.reservePass('fallback') === undefined, 'unavailable profiler reserved a query');
      const result = await profiler.resolveAndReadAsync(device.createCommandEncoder({ label: 'timestamp fallback encoder' }));
      assert(result.status === 'unavailable', 'unavailable profiler returned a timing result');
      assert(/timestamp-query/i.test(result.reason), 'unavailable result did not explain missing feature');
      return 'Unavailable fallback: PASS (N/A, no timing allocated)';
    } finally {
      profiler.dispose();
    }
  } finally {
    device.destroy();
  }
}

async function checkSupportedTimestamps(gpu: GPU): Promise<string[]> {
  const adapter = await gpu.requestAdapter();
  assert(adapter !== null, 'could not request a fresh adapter for timestamp-query testing');
  assert(adapter.features.has('timestamp-query'), 'fresh adapter does not report timestamp-query support');
  const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
  let profiler: Awaited<ReturnType<typeof createGpuTimingProfiler>> | undefined;
  try {
    assert(device.features.has('timestamp-query'), 'requested timestamp-query feature is not enabled on device');
    profiler = await createGpuTimingProfiler(device, { maxPasses: 2 });
    assert(profiler.status === 'supported', 'profiler did not detect enabled timestamp-query feature');

    const shader = device.createShaderModule({
      label: 'timestamp harness no-op compute shader',
      code: '@compute @workgroup_size(1) fn main() {}',
    });
    const pipeline = await device.createComputePipelineAsync({
      label: 'timestamp harness compute pipeline',
      layout: 'auto',
      compute: { module: shader, entryPoint: 'main' },
    });

    const runBatch = async (batch: string): Promise<readonly { label: string; durationNanoseconds: number }[]> => {
      const encoder = device.createCommandEncoder({ label: `timestamp harness ${batch} encoder` });
      renderPasses(device, pipeline, encoder, profiler!, [`${batch} pass A`, `${batch} pass B`]);
      const result = await profiler!.resolveAndReadAsync(encoder);
      assert(result.status === 'available', `${batch} readback was unavailable`);
      assert(result.unit === 'nanoseconds', 'timing result did not report nanoseconds');
      assert(result.passes.length === 2, `${batch} returned ${result.passes.length} timings instead of 2`);
      assert(result.passes[0]!.label === `${batch} pass A`, 'timestamp result order changed for pass A');
      assert(result.passes[1]!.label === `${batch} pass B`, 'timestamp result order changed for pass B');
      for (const timing of result.passes) {
        assert(Number.isFinite(timing.durationNanoseconds), `${timing.label} duration is not finite`);
        assert(timing.durationNanoseconds >= 0, `${timing.label} duration is negative`);
      }
      return result.passes;
    };

    const first = await runBatch('first');
    profiler.resetBatch();
    const repeated = await runBatch('repeat');
    assert(repeated.length === first.length, 'repeat did not return both pass measurements');
    return [
      'Timestamp-enabled GPU passes: PASS (2 compute passes per batch)',
      `First batch durations: ${first.map((timing) => `${timing.label}=${timing.durationNanoseconds} ns`).join(' · ')}`,
      `Repeat batch durations: ${repeated.map((timing) => `${timing.label}=${timing.durationNanoseconds} ns`).join(' · ')}`,
      'Resolve → queue submit → asynchronous map result order: PASS',
      'Finite, non-negative durations: PASS (zero is permitted by timestamp precision)',
    ];
  } finally {
    profiler?.dispose();
    profiler?.dispose();
    device.destroy();
  }
}

/** Run real WebGPU timestamp tests. This checks query correctness, not performance. */
export async function runBrowserGpuTimingHarness(): Promise<BrowserGpuTimingReport> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    return { status: 'skipped', lines: ['SKIP: WebGPU is unavailable in this browser.'] };
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { status: 'skipped', lines: ['SKIP: no WebGPU adapter is available.'] };

  const lines = ['GPU timestamp query correctness harness (not FPS or a performance benchmark).'];
  try {
    lines.push(await checkUnavailableFallback(navigator.gpu));
    if (!adapter.features.has('timestamp-query')) {
      lines.push('SKIP: adapter does not report timestamp-query support; no timing values were requested.');
      return { status: 'skipped', lines };
    }
    lines.push(...await checkSupportedTimestamps(navigator.gpu));
    lines.push('Dispose/idempotent cleanup: PASS');
    return { status: 'passed', lines };
  } catch (error) {
    lines.push(`FAIL: ${error instanceof Error ? error.stack ?? error.message : String(error)}`);
    return { status: 'failed', lines };
  }
}
