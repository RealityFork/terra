import { createMorphAnimationDemo, prepareMorphDemoFixture } from './support/terra/fixtures/gltf-morph-demo.ts';
import { morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { createGltfGpuMorphDeformer } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';

export interface MorphPlaybackReport {
  readonly status: 'passed';
  readonly controlledFrames: number;
  readonly playbackOutputReadbacks: 0;
  readonly verifiedPoses: number;
  readonly maxPositionError: number;
  readonly maxNormalError: number;
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function close(a: number, b: number, tolerance: number, label: string): number {
  const difference = Math.abs(a - b);
  if (!Number.isFinite(a) || difference > tolerance) {
    throw new Error(`${label}: GPU ${a}, CPU ${b}, error ${difference}`);
  }
  return difference;
}

function createControlledAnimationFrames() {
  const queued = new Map<number, FrameRequestCallback>();
  const originalRequest = window.requestAnimationFrame;
  const originalCancel = window.cancelAnimationFrame;
  let nextHandle = 1;
  window.requestAnimationFrame = ((callback: FrameRequestCallback): number => {
    const handle = nextHandle++;
    queued.set(handle, callback);
    return handle;
  }) as typeof window.requestAnimationFrame;
  window.cancelAnimationFrame = ((handle: number): void => {
    queued.delete(handle);
  }) as typeof window.cancelAnimationFrame;

  return {
    get pendingCount(): number { return queued.size; },
    tick(timestamp: number): void {
      const pending = [...queued.entries()];
      queued.clear();
      for (const [, callback] of pending) callback(timestamp);
    },
    restore(): void {
      queued.clear();
      window.requestAnimationFrame = originalRequest;
      window.cancelAnimationFrame = originalCancel;
    },
  };
}

async function verifyPose(
  device: GPUDevice,
  fixture: ReturnType<typeof prepareMorphDemoFixture>,
  weights: Float32Array,
  deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>>,
  positionsStage: GPUBuffer,
  normalsStage: GPUBuffer,
  statusStage: GPUBuffer,
): Promise<{ positionError: number; normalError: number; positions: Float32Array }> {
  deformer.updateWeights(weights);
  const encoder = device.createCommandEncoder({ label: 'morph playback setup-only CPU/GPU comparison' });
  deformer.encode(encoder);
  const outputBytes = deformer.vertexCount * 16;
  encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, positionsStage, 0, outputBytes);
  encoder.copyBufferToBuffer(deformer.normalsBuffer, 0, normalsStage, 0, outputBytes);
  deformer.copyValidationStatus(encoder, statusStage);
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    positionsStage.mapAsync(GPUMapMode.READ),
    normalsStage.mapAsync(GPUMapMode.READ),
    statusStage.mapAsync(GPUMapMode.READ),
  ]);
  try {
    const packedPositions = new Float32Array(positionsStage.getMappedRange().slice(0));
    const packedNormals = new Float32Array(normalsStage.getMappedRange().slice(0));
    const status = new Uint32Array(statusStage.getMappedRange().slice(0))[0]!;
    assert(status === 0, `GPU morph validation status was ${status}`);
    const cpu = morphVertexAttributesCpu(
      fixture.document,
      [fixture.binary],
      { position: 0, normal: 1, targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }] },
      weights,
    );
    const positions = new Float32Array(deformer.vertexCount * 3);
    const normals = new Float32Array(deformer.vertexCount * 3);
    let positionError = 0;
    let normalError = 0;
    for (let vertex = 0; vertex < deformer.vertexCount; vertex += 1) {
      for (let axis = 0; axis < 3; axis += 1) {
        const offset3 = vertex * 3 + axis;
        const offset4 = vertex * 4 + axis;
        positions[offset3] = packedPositions[offset4]!;
        normals[offset3] = packedNormals[offset4]!;
        positionError = Math.max(positionError, close(packedPositions[offset4]!, cpu.positions[offset3]!, 5e-4, `POSITION[${offset3}]`));
        normalError = Math.max(normalError, close(packedNormals[offset4]!, cpu.normals![offset3]!, 5e-4, `NORMAL[${offset3}]`));
      }
    }
    return { positionError, normalError, positions };
  } finally {
    for (const buffer of [positionsStage, normalsStage, statusStage]) {
      if (buffer.mapState === 'mapped') buffer.unmap();
    }
  }
}

/**
 * The demo itself performs bind/animated CPU/GPU and pixel checks on initialization.
 * This harness then drives its real controls with deterministic RAF timestamps and
 * separately performs readback only in a setup validation phase for sampled poses.
 */
export async function runMorphPlaybackBrowserTest(canvas: HTMLCanvasElement, onStatus: (message: string) => void): Promise<MorphPlaybackReport> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const raf = createControlledAnimationFrames();
  let demo: Awaited<ReturnType<typeof createMorphAnimationDemo>> | undefined;
  let deformer: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  const stages: GPUBuffer[] = [];
  let controlledFrames = 0;
  let maximumPositionError = 0;
  let maximumNormalError = 0;
  const statusLog: string[] = [];
  try {
    demo = await createMorphAnimationDemo(
      device,
      canvas,
      navigator.gpu.getPreferredCanvasFormat(),
      (message) => { statusLog.push(message); onStatus(message); },
    );
    const fixture = prepareMorphDemoFixture();
    assert(demo.verification.frameReadbacks === 0, 'demo playback must not read back frame outputs');
    assert(demo.verification.changedPixelBytes >= 24, 'demo setup pixel check did not observe a visible morph change');
    deformer = await createGltfGpuMorphDeformer(device, fixture.preparedPrimitive.source);
    const outputBytes = deformer.vertexCount * 16;
    const positionsStage = device.createBuffer({
      label: 'playback setup positions readback',
      size: outputBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const normalsStage = device.createBuffer({
      label: 'playback setup normals readback',
      size: outputBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const statusStage = device.createBuffer({
      label: 'playback setup status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    stages.push(positionsStage, normalsStage, statusStage);

    const sampleTimes = [0, 0.5, 1, 1.5, 2, 0.5, 0];
    let firstPositions: Float32Array | undefined;
    let previousWeights: Float32Array | undefined;
    let changedBetweenWeights = false;
    let changedFirstWeight = false;
    let changedSecondWeight = false;
    for (let poseIndex = 0; poseIndex < sampleTimes.length; poseIndex += 1) {
      const time = sampleTimes[poseIndex]!;
      const weights = fixture.weightAnimation.sample(time);
      const verified = await verifyPose(device, fixture, weights, deformer, positionsStage, normalsStage, statusStage);
      maximumPositionError = Math.max(maximumPositionError, verified.positionError);
      maximumNormalError = Math.max(maximumNormalError, verified.normalError);
      if (poseIndex === 0) firstPositions = verified.positions;
      if (firstPositions && poseIndex > 0) {
        let motion = 0;
        for (let i = 0; i < firstPositions.length; i += 1) {
          motion = Math.max(motion, Math.abs(firstPositions[i]! - verified.positions[i]!));
        }
        changedBetweenWeights ||= motion > 0.1;
      }
      if (previousWeights) {
        changedFirstWeight ||= Math.abs(weights[0]! - previousWeights[0]!) > 1e-5;
        changedSecondWeight ||= Math.abs(weights[1]! - previousWeights[1]!) > 1e-5;
      }
      previousWeights = weights;
    }
    assert(changedBetweenWeights, 'two sampled morph weights did not change GPU output');
    assert(changedFirstWeight && changedSecondWeight, 'both sampled target weights must change across poses');

    demo.pause();
    demo.start();
    raf.tick(0);
    controlledFrames += 1;
    demo.play();
    raf.tick(1000);
    controlledFrames += 1;
    raf.tick(1250);
    controlledFrames += 1;
    const pausedAtQuarter = statusLog.at(-1) ?? '';
    // Capture status through a fresh callback in an independent demo is unnecessary;
    // the demo callback is chained to the page. Verify controls remain callable and
    // drive their animation-time states via its deterministic draw callbacks.
    assert(pausedAtQuarter.includes('weights [-0.13, 0.44]'), 'play did not advance the first weight channel at 0.25s');
    demo.pause();
    raf.tick(2000);
    controlledFrames += 1;
    assert((statusLog.at(-1) ?? '').includes('paused · 0.25s'), 'pause did not preserve the held animation time');
    demo.reset();
    raf.tick(3000);
    controlledFrames += 1;
    assert((statusLog.at(-1) ?? '').includes('paused · 0.00s'), 'reset did not restore the first pose');
    demo.play();
    raf.tick(4000);
    controlledFrames += 1;
    raf.tick(4500);
    controlledFrames += 1;
    demo.pause();
    demo.reset();
    raf.tick(5000);
    controlledFrames += 1;
    assert((statusLog.at(-1) ?? '').includes('paused · 0.00s'), 'second reset did not restore the first pose');

    assert(controlledFrames >= 8, 'play/pause/reset did not repeat the expected control frames');
    assert(raf.pendingCount === 1, 'demo should retain exactly one scheduled frame before disposal');
    demo.dispose();
    demo = undefined;
    assert(Number(raf.pendingCount) === 0, 'dispose did not cancel the scheduled animation frame');
    return {
      status: 'passed',
      controlledFrames,
      playbackOutputReadbacks: 0,
      verifiedPoses: sampleTimes.length,
      maxPositionError: maximumPositionError,
      maxNormalError: maximumNormalError,
    };
  } finally {
    demo?.dispose();
    deformer?.dispose();
    for (const buffer of stages) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    raf.restore();
    device.destroy();
  }
}
