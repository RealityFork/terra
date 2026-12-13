import {
  computeTerraTaaMotionVectors,
  packTerraTaaMotionParams,
  TERRA_TAA_MOTION_WGSL,
  validateTerraTaaMotionGpuConfig,
  type TerraTaaMotionInput,
} from '../src/terra/postprocess/taa-motion-vectors.ts';

type FixtureResult = { status: 'pass' | 'fail' | 'skip'; details: string };
const resultNode = document.querySelector<HTMLElement>('#result');
function report(result: FixtureResult): void {
  if (!resultNode) return;
  resultNode.dataset.status = result.status;
  resultNode.textContent = result.status.toUpperCase() + ': ' + result.details;
}
function bytes(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
}

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function translated(x = 0, y = 0, z = 0): Float32Array {
  const result = identity();
  result[12] = x;
  result[13] = y;
  result[14] = z;
  return result;
}
function makeInput(positions: Float32Array, previousModel = identity()): TerraTaaMotionInput {
  return {
    positions,
    currentModel: translated(0.25, 0.25),
    previousModel,
    currentViewProjection: identity(),
    previousViewProjection: identity(),
    width: 8,
    height: 8,
  };
}
function deviceMotionLimits(device: GPUDevice) {
  return {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  };
}

async function run(): Promise<void> {
  if (!navigator.gpu) {
    report({ status: 'skip', details: 'WebGPU is unavailable.' });
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    report({ status: 'skip', details: 'No WebGPU adapter was returned.' });
    return;
  }
  const device = await adapter.requestDevice();
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const positions = new Float32Array([
    0, 0, 0.5, 1,
    0.25, -0.25, 0.5, 1,
    -0.5, 0.5, 0.25, 1,
    0, 0, 0.5, 0,
  ]);
  const baseInput = makeInput(positions);
  const count = positions.length / 4;
  const positionBuffer = device.createBuffer({ size: positions.byteLength, usage });
  const outputBuffer = device.createBuffer({
    size: count * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const paramsBuffer = device.createBuffer({
    size: 272,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({
    size: count * 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  try {
    validateTerraTaaMotionGpuConfig({
      width: baseInput.width,
      height: baseInput.height,
      sampleCount: count,
      buffers: { positions: positionBuffer, output: outputBuffer },
    }, deviceMotionLimits(device));
    device.queue.writeBuffer(positionBuffer, 0, bytes(positions));

    device.pushErrorScope('validation');
    const module = device.createShaderModule({ label: 'TAA static motion projection', code: TERRA_TAA_MOTION_WGSL });
    const compilation = await module.getCompilationInfo();
    const diagnostics = compilation.messages.filter(message => message.type === 'error');
    if (diagnostics.length) throw new Error('WGSL compilation failed: ' + diagnostics.map(x => x.message).join('; '));
    const pipeline = device.createComputePipeline({
      label: 'TAA static motion pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('pipeline validation failed: ' + pipelineError.message);

    async function dispatch(input: TerraTaaMotionInput): Promise<Float32Array> {
      device.queue.writeBuffer(paramsBuffer, 0, packTerraTaaMotionParams(input));
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: positionBuffer } },
          { binding: 1, resource: { buffer: outputBuffer } },
          { binding: 2, resource: { buffer: paramsBuffer } },
        ],
      });
      const encoder = device.createCommandEncoder({ label: 'TAA motion fixture frame' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(count / 64));
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, count * 16);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      return actual;
    }

    const scenarios: Array<{ name: string; input: TerraTaaMotionInput }> = [
      { name: 'model motion and invalid homogeneous w', input: baseInput },
      { name: 'previous transform behind camera rejection', input: makeInput(positions, translated(0, 0, -1)) },
    ];
    let maximumDelta = 0;
    for (const scenario of scenarios) {
      const actual = await dispatch(scenario.input);
      const expected = computeTerraTaaMotionVectors(scenario.input);
      for (let i = 0; i < actual.length; i += 1) {
        maximumDelta = Math.max(maximumDelta, Math.abs(actual[i]! - expected[i]!));
      }
      for (let i = 0; i < count; i += 1) {
        if (actual[i * 4 + 2] !== expected[i * 4 + 2]) {
          throw new Error(scenario.name + ': valid flag mismatch at sample ' + i);
        }
      }
    }
    if (maximumDelta > 0.002) throw new Error('CPU/GPU max delta ' + maximumDelta + ' exceeds 0.002');
    report({
      status: 'pass',
      details: 'CPU/WGSL projection matched; max delta ' + maximumDelta +
        '. Covers backward pixel motion, top-left Y convention, invalid w, and previous-behind rejection. Static point/vertex projection only; no raster interpolation, skinned/morph motion, TAA quality or performance claim.',
    });
  } finally {
    for (const buffer of [positionBuffer, outputBuffer, paramsBuffer, readback]) {
      try { buffer.destroy(); } catch { /* cleanup on device loss */ }
    }
    device.destroy();
  }
}

void run().catch(error => report({
  status: 'fail',
  details: error instanceof Error ? error.message : String(error),
}));
