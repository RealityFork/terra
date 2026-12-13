import { resolveTerraTaaImage, type TerraTaaResolveInput } from '../src/terra/postprocess/taa-resolve.ts';
import {
  createTerraTaaHistoryGpuController,
  type TerraTaaFrameBuffers,
} from '../src/terra/postprocess/taa-history-gpu.ts';

const resultNode = document.querySelector<HTMLElement>('#result');
function report(status: 'pass' | 'fail' | 'skip', details: string): void {
  if (resultNode) {
    resultNode.dataset.status = status;
    resultNode.textContent = status.toUpperCase() + ': ' + details;
  }
}
function byteView(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
}
function maxDifference(a: Float32Array, b: Float32Array): number {
  let maximum = 0;
  for (let i = 0; i < a.length; i++) maximum = Math.max(maximum, Math.abs(a[i]! - b[i]!));
  return maximum;
}

async function run(): Promise<void> {
  if (!navigator.gpu) {
    report('skip', 'WebGPU is unavailable.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    report('skip', 'No adapter available.');
    return;
  }
  const device = await adapter.requestDevice();
  let controller: Awaited<ReturnType<typeof createTerraTaaHistoryGpuController>> | undefined;
  const owned: GPUBuffer[] = [];
  try {
    const width = 3, height = 1, pixels = width * height;
    controller = await createTerraTaaHistoryGpuController(device, {
      width, height, historyWeight: 0.55,
      relativeDepthThreshold: 0.01, neighborhoodExpansion: 0.05,
    });

    const currentColor = device.createBuffer({
      size: pixels * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const currentDepth = device.createBuffer({
      size: pixels * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const motion = device.createBuffer({
      size: pixels * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    owned.push(currentColor, currentDepth, motion);

    async function submitAndRead(
      colors: Float32Array,
      depths: Float32Array,
      vectors: Float32Array,
      historyColor: Float32Array | undefined,
      historyDepth: Float32Array | undefined,
      historyValid: boolean,
    ): Promise<{ readonly color: Float32Array; readonly expected: Float32Array; readonly used: boolean }> {
      device.queue.writeBuffer(currentColor, 0, byteView(colors));
      device.queue.writeBuffer(currentDepth, 0, byteView(depths));
      device.queue.writeBuffer(motion, 0, byteView(vectors));
      const buffers: TerraTaaFrameBuffers = { currentColor, currentDepth, motion };
      const submitted = controller!.submitFrame(buffers);
      if (submitted.bypassed) throw new Error('controller unexpectedly failed open: ' + String(controller!.error));
      const readback = device.createBuffer({
        size: pixels * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(submitted.outputColor, 0, readback, 0, pixels * 16);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      readback.destroy();
      const cpuInput: TerraTaaResolveInput = {
        width, height, historyWidth: width, historyHeight: height, historyValid,
        currentColor: colors, currentDepth: depths, motion: vectors,
        ...(historyColor ? { historyColor } : {}),
        ...(historyDepth ? { historyDepth } : {}),
        historyWeight: 0.55, relativeDepthThreshold: 0.01, neighborhoodExpansion: 0.05,
      };
      return {
        color: actual,
        expected: resolveTerraTaaImage(cpuInput),
        used: submitted.historyUsed,
      };
    }

    const firstColor = new Float32Array([
      0.1, 0.15, 0.2, 1,
      0.5, 0.45, 0.4, 1,
      0.9, 0.8, 0.7, 1,
    ]);
    const firstDepth = new Float32Array([1, 1, 1]);
    const zeroMotion = new Float32Array(6);
    const first = await submitAndRead(firstColor, firstDepth, zeroMotion, undefined, undefined, false);
    if (first.used) throw new Error('first frame unexpectedly reused history');

    const secondColor = new Float32Array([
      0.2, 0.2, 0.2, 1,
      0.4, 0.4, 0.4, 1,
      0.8, 0.7, 0.6, 1,
    ]);
    const secondDepth = new Float32Array([1, 1, 2]);
    const secondMotion = new Float32Array([0, 0, -1, 0, 0, 0]);
    const second = await submitAndRead(secondColor, secondDepth, secondMotion, firstColor, firstDepth, true);
    if (!second.used) throw new Error('second frame failed to reuse valid ping-pong history');

    controller.reset();
    const thirdColor = new Float32Array([
      0.25, 0.2, 0.15, 1,
      0.35, 0.3, 0.25, 1,
      0.45, 0.4, 0.35, 1,
    ]);
    const thirdDepth = new Float32Array([1, 1, 1]);
    const third = await submitAndRead(thirdColor, thirdDepth, zeroMotion, undefined, undefined, false);
    if (third.used) throw new Error('reset did not invalidate history for the next frame');

    const maxDelta = Math.max(
      maxDifference(first.color, first.expected),
      maxDifference(second.color, second.expected),
      maxDifference(third.color, third.expected),
    );
    if (maxDelta > 0.001) throw new Error('sequential GPU/CPU max delta ' + maxDelta + ' > 0.001');

    const resizePromise = controller.resize(2, 1);
    const resized = await resizePromise;
    if (!resized || controller.width !== 2 || controller.height !== 1) {
      throw new Error('transactional resize failed: ' + String(controller.error));
    }
    const resizedPixels = 2;
    const resizedColor = device.createBuffer({
      size: resizedPixels * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const resizedDepth = device.createBuffer({
      size: resizedPixels * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const resizedMotion = device.createBuffer({
      size: resizedPixels * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    owned.push(resizedColor, resizedDepth, resizedMotion);
    const colors = new Float32Array([0.3, 0.4, 0.5, 1, 0.6, 0.5, 0.4, 1]);
    const depths = new Float32Array([1, 1]);
    const vectors = new Float32Array(4);
    device.queue.writeBuffer(resizedColor, 0, byteView(colors));
    device.queue.writeBuffer(resizedDepth, 0, byteView(depths));
    device.queue.writeBuffer(resizedMotion, 0, byteView(vectors));
    const afterResize = controller.submitFrame({
      currentColor: resizedColor, currentDepth: resizedDepth, motion: resizedMotion,
    });
    if (afterResize.bypassed || afterResize.historyUsed) {
      throw new Error('first frame after resize did not reset history');
    }

    await controller.dispose();
    controller = undefined;
    for (const buffer of owned) buffer.destroy();
    device.destroy();
    report('pass', 'Three sequential ping-pong frames, reset, transactional resize and CPU readback passed; max delta ' + maxDelta + '. This is an orchestration fixture, not a quality/performance claim.');
  } catch (error) {
    if (controller) await controller.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* cleanup */ } }
    device.destroy();
    throw error;
  }
}
void run().catch(error => report('fail', error instanceof Error ? error.message : String(error)));
