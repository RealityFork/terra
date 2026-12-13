import { accumulateTerraTemporalRadiance, type TerraTemporalRadianceFrame } from '../../../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import { createTerraTemporalGpuPass, type TerraTemporalGpuBuffers } from '../../../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';

function packNormals(normals: Float32Array): Float32Array {
  const packed = new Float32Array(normals.length / 3 * 4);
  for (let pixel = 0; pixel < normals.length / 3; pixel += 1) {
    packed.set([normals[pixel * 3]!, normals[pixel * 3 + 1]!, normals[pixel * 3 + 2]!, 0], pixel * 4);
  }
  return packed;
}
function makeFrame(radianceValues: readonly number[], depthValues: readonly number[], normalsValues: readonly number[]): TerraTemporalRadianceFrame {
  const pixels = depthValues.length;
  const radiance = new Float32Array(pixels * 4);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    radiance.set([radianceValues[pixel]!, radianceValues[pixel]! * 0.8, radianceValues[pixel]! * 0.6, 0.25 + pixel * 0.1], pixel * 4);
  }
  return { width: 3, height: 2, radiance, depth: new Float32Array(depthValues), normals: new Float32Array(normalsValues) };
}
function identityUv(): Float32Array {
  const uv = new Float32Array(12);
  for (let y = 0; y < 2; y += 1) for (let x = 0; x < 3; x += 1) {
    const pixel = y * 3 + x;
    uv[pixel * 2] = (x + 0.5) / 3;
    uv[pixel * 2 + 1] = (y + 0.5) / 2;
  }
  return uv;
}
function buffer(device: GPUDevice, label: string, size: number): GPUBuffer {
  return device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
}
function write(device: GPUDevice, target: GPUBuffer, values: Float32Array): void {
  device.queue.writeBuffer(target, 0, new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength));
}
function makeBuffers(device: GPUDevice): TerraTemporalGpuBuffers {
  return {
    currentRadiance: buffer(device, 'fixture current radiance', 6 * 16),
    currentDepth: buffer(device, 'fixture current depth', 6 * 4),
    currentNormals: buffer(device, 'fixture current padded normals', 6 * 16),
    historyRadiance: buffer(device, 'fixture history radiance', 6 * 16),
    historyDepth: buffer(device, 'fixture history depth', 6 * 4),
    historyNormals: buffer(device, 'fixture history padded normals', 6 * 16),
    historyUv: buffer(device, 'fixture history reprojection UV', 6 * 8),
  };
}
function uploadFrames(device: GPUDevice, buffers: TerraTemporalGpuBuffers, current: TerraTemporalRadianceFrame, history: TerraTemporalRadianceFrame, uv: Float32Array): void {
  write(device, buffers.currentRadiance, current.radiance);
  write(device, buffers.currentDepth, current.depth);
  write(device, buffers.currentNormals, packNormals(current.normals));
  write(device, buffers.historyRadiance, history.radiance);
  write(device, buffers.historyDepth, history.depth);
  write(device, buffers.historyNormals, packNormals(history.normals));
  write(device, buffers.historyUv, uv);
}
async function readOutput(device: GPUDevice, output: GPUBuffer, byteLength = 6 * 16): Promise<Float32Array> {
  const readback = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder({ label: 'temporal fixture readback only' });
    encoder.copyBufferToBuffer(output, 0, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0));
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}
async function checkUvMultiplyBoundary(device: GPUDevice): Promise<number> {
  const buffers: TerraTemporalGpuBuffers = {
    currentRadiance: buffer(device, 'UV boundary current radiance', 16),
    currentDepth: buffer(device, 'UV boundary current depth', 4),
    currentNormals: buffer(device, 'UV boundary current normals', 16),
    historyRadiance: buffer(device, 'UV boundary history radiance', 6 * 16),
    historyDepth: buffer(device, 'UV boundary history depth', 6 * 4),
    historyNormals: buffer(device, 'UV boundary history normals', 6 * 16),
    historyUv: buffer(device, 'UV boundary reprojection', 8),
  };
  let pass: Awaited<ReturnType<typeof createTerraTemporalGpuPass>> | undefined;
  try {
    const current: TerraTemporalRadianceFrame = {
      width: 1, height: 1,
      radiance: new Float32Array([1, 1, 1, 0.75]),
      depth: new Float32Array([0.5]),
      normals: new Float32Array([0, 0, 1]),
    };
    const historyRadiance = new Float32Array(6 * 4);
    for (let pixel = 0; pixel < 6; pixel += 1) historyRadiance.set([1, 1, 1, 1], pixel * 4);
    historyRadiance.set([0, 0, 0, 1], 4 * 4);
    historyRadiance.set([10, 10, 10, 1], 5 * 4);
    const history: TerraTemporalRadianceFrame = {
      width: 6, height: 1,
      radiance: historyRadiance,
      depth: new Float32Array(6).fill(0.5),
      normals: new Float32Array(18).fill(0).map((_, i) => i % 3 === 2 ? 1 : 0),
    };
    const historyUv = new Float32Array([Math.fround(5 / 6), 0.5]);
    write(device, buffers.currentRadiance, current.radiance);
    write(device, buffers.currentDepth, current.depth);
    write(device, buffers.currentNormals, packNormals(current.normals));
    write(device, buffers.historyRadiance, history.radiance);
    write(device, buffers.historyDepth, history.depth);
    write(device, buffers.historyNormals, packNormals(history.normals));
    write(device, buffers.historyUv, historyUv);
    const options = { historyWeight: 0.5, depthThreshold: 0, normalDotThreshold: 0.8, neighborhoodClampExpansion: 100 };
    pass = await createTerraTemporalGpuPass(device, {
      width: 1, height: 1, historyWidth: 6, historyHeight: 1, buffers, options, historyValid: true,
    });
    const encoder = device.createCommandEncoder({ label: 'temporal Float32 UV multiply boundary' });
    pass.encode(encoder);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    const actual = await readOutput(device, pass.outputBuffer, 16);
    const expected = accumulateTerraTemporalRadiance({ current, history, historyUv }, options).radiance;
    let maxError = 0;
    for (let i = 0; i < actual.length; i += 1) maxError = Math.max(maxError, Math.abs(actual[i]! - expected[i]!));
    if (maxError > 2e-5) throw new Error('Float32 UV multiply boundary: max GPU/CPU component delta ' + maxError);
    return maxError;
  } finally {
    try { pass?.dispose(); } catch (error) { console.error(error); }
    for (const input of Object.values(buffers)) { try { input.destroy(); } catch (error) { console.error(error); } }
  }
}

async function main(): Promise<void> {
  const status = document.querySelector<HTMLElement>('#temporal-gpu-status');
  const details = document.querySelector<HTMLElement>('#temporal-gpu-details');
  if (!status || !details) throw new Error('Temporal GPU fixture UI is missing.');
  let device: GPUDevice | undefined;
  let pass: Awaited<ReturnType<typeof createTerraTemporalGpuPass>> | undefined;
  const inputs: GPUBuffer[] = [];
  try {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    device = await adapter.requestDevice();
    const buffers = makeBuffers(device);
    inputs.push(...Object.values(buffers));
    pass = await createTerraTemporalGpuPass(device, {
      width: 3, height: 2, historyWidth: 3, historyHeight: 2,
      buffers,
      options: { historyWeight: 0.7, depthThreshold: 0.04, normalDotThreshold: 0.8, neighborhoodClampExpansion: 20 },
      historyValid: true,
    });
    const baseNormals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
    const scenarios = [
      {
        name: 'static compatible frame',
        current: makeFrame([1, 2, 3, 4, 5, 6], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], baseNormals),
        history: makeFrame([0.5, 1, 1.5, 2, 2.5, 3], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], baseNormals),
        uv: identityUv(),
      },
      {
        name: 'depth/normal disocclusion',
        current: makeFrame([1, 2, 3, 4, 5, 6], [0.5, 0.9, 0.5, 0.5, 0.5, 0.5], [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 1, 0, 0, 1]),
        history: makeFrame([6, 5, 4, 3, 2, 1], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], baseNormals),
        uv: identityUv(),
      },
      {
        name: 'camera motion reprojection',
        current: makeFrame([1, 2, 3, 4, 5, 6], Array<number>(6).fill(0.5), baseNormals),
        history: makeFrame([10, 20, 30, 40, 50, 60], Array<number>(6).fill(0.5), baseNormals),
        uv: new Float32Array([0.5, 0.25, 0.8333333, 0.25, 0.1666667, 0.25, 0.5, 0.75, 0.8333333, 0.75, 0.1666667, 0.75]),
      },
      {
        name: 'out-of-bounds reprojection',
        current: makeFrame([1, 2, 3, 4, 5, 6], Array<number>(6).fill(0.5), baseNormals),
        history: makeFrame([10, 20, 30, 40, 50, 60], Array<number>(6).fill(0.5), baseNormals),
        uv: new Float32Array([-0.1, 0.5, 1, 0.5, 0.5, -0.1, 0.5, 1, 1.1, 0.5, 0.5, 0.5]),
      },
      {
        name: 'max finite normal normalization',
        current: makeFrame([1, 2, 3, 4, 5, 6], Array<number>(6).fill(0.5), Array<number>(18).fill(0).map((_, i) => i % 3 === 2 ? 3.4028234663852886e38 : 0)),
        history: makeFrame([10, 20, 30, 40, 50, 60], Array<number>(6).fill(0.5), Array<number>(18).fill(0).map((_, i) => i % 3 === 2 ? 3.4028234663852886e38 : 0)),
        uv: identityUv(),
      },
      {
        name: 'Float32 normal threshold equality',
        current: makeFrame([1, 1, 1, 1, 1, 1], Array<number>(6).fill(0.5), baseNormals),
        history: makeFrame([0, 0, 0, 0, 0, 0], Array<number>(6).fill(0.5), Array<number>(18).fill(0).map((_, i) => i % 3 === 1 ? 0 : (i % 3 === 2 ? 0.8 : 0.6))),
        uv: identityUv(),
      },
      {
        name: 'Float32 depth threshold boundary',
        current: makeFrame([1, 2, 3, 4, 5, 6], Array<number>(6).fill(0.1), baseNormals),
        history: makeFrame([10, 20, 30, 40, 50, 60], Array<number>(6).fill(0), baseNormals),
        uv: identityUv(),
      },
    ];
    const errors: string[] = [];
    for (const scenario of scenarios) {
      const options = {
        historyWeight: 0.7,
        depthThreshold: scenario.name === 'Float32 depth threshold boundary' ? 0.1 : 0.04,
        normalDotThreshold: 0.8,
        neighborhoodClampExpansion: 20,
      };
      uploadFrames(device, buffers, scenario.current, scenario.history, scenario.uv);
      pass.update(options, true);
      const encoder = device.createCommandEncoder({ label: 'temporal fixture ' + scenario.name });
      pass.encode(encoder);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      const actual = await readOutput(device, pass.outputBuffer);
      const expected = accumulateTerraTemporalRadiance({
        current: scenario.current,
        history: scenario.history,
        historyUv: scenario.uv,
      }, options).radiance;
      let maxError = 0;
      for (let i = 0; i < actual.length; i += 1) maxError = Math.max(maxError, Math.abs(actual[i]! - expected[i]!));
      if (maxError > 2e-5) errors.push(scenario.name + ': max component delta ' + maxError);
      details.textContent += scenario.name + ': max GPU/CPU component delta ' + maxError.toExponential(3) + '\n';
    }
    const uvBoundaryError = await checkUvMultiplyBoundary(device);
    details.textContent += 'Float32 UV×history-width boundary: max GPU/CPU component delta ' + uvBoundaryError.toExponential(3) + '\n';
    if (errors.length) throw new Error(errors.join('; '));
    status.textContent = 'GPU/CPU parity PASS (static, disocclusion, motion, OOB, threshold boundaries, max normal and UV multiply boundary). Fixture readback only.';
  } catch (error) {
    status.textContent = 'GPU fixture FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
    console.error(error);
  } finally {
    try { pass?.dispose(); } catch (error) { console.error(error); }
    for (const item of inputs) { try { item.destroy(); } catch (error) { console.error(error); } }
    device?.destroy();
  }
}
void main();
