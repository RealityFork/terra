import {
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  solveTerraDiffusePatchGiCpu,
  TERRA_PATCH_DIFFUSE_GI_WGSL,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../../../src/terra/gi/patch/patch-diffuse-gi.ts';

const sourceAndReceiver: readonly TerraDiffusePatch[] = [
  {
    center: [0, 0, 10_000],
    area: 1,
    normal: [0, 0, -1],
    albedo: [1, 1, 1],
    radiance: [1, 1, 1],
  },
  {
    center: [0, 0, 9_999],
    area: 1,
    normal: [0, 0, 1],
    albedo: [1, 1, 1],
    radiance: [0, 0, 0],
  },
];

const nearSourceBlocker: TerraGiTriangle = {
  a: [-1, -1, 9_999.9998],
  b: [1, -1, 9_999.9998],
  c: [0, 1, 9_999.9998],
};

function unpackQuantizedInputs(
  patchValues: Float32Array,
  triangleValues: Float32Array,
): { patches: TerraDiffusePatch[]; triangles: TerraGiTriangle[] } {
  const patches = Array.from({ length: 2 }, (_, index): TerraDiffusePatch => {
    const offset = index * 16;
    return {
      center: [patchValues[offset]!, patchValues[offset + 1]!, patchValues[offset + 2]!],
      area: patchValues[offset + 3]!,
      normal: [patchValues[offset + 4]!, patchValues[offset + 5]!, patchValues[offset + 6]!],
      albedo: [patchValues[offset + 8]!, patchValues[offset + 9]!, patchValues[offset + 10]!],
      radiance: [patchValues[offset + 12]!, patchValues[offset + 13]!, patchValues[offset + 14]!],
    };
  });
  const triangles = [0].map((index): TerraGiTriangle => {
    const offset = index * 12;
    return {
      a: [triangleValues[offset]!, triangleValues[offset + 1]!, triangleValues[offset + 2]!],
      b: [triangleValues[offset + 4]!, triangleValues[offset + 5]!, triangleValues[offset + 6]!],
      c: [triangleValues[offset + 8]!, triangleValues[offset + 9]!, triangleValues[offset + 10]!],
    };
  });
  return { patches, triangles };
}

function write(device: GPUDevice, buffer: GPUBuffer, values: Float32Array): void {
  const bytes = new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength);
  device.queue.writeBuffer(buffer, 0, bytes);
}

/**
 * Focused large-coordinate parity case. The source offset and blocker both
 * quantize to z=10000 in f32. The fixture compares GPU output with both the
 * original f64 CPU inputs and CPU inputs reconstructed from the exact packed
 * f32 payloads sent to the GPU.
 */
export async function runTerraPatchDiffuseGiLargeCoordinateGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  try {
    const patchValues = packTerraPatchGiPatches(sourceAndReceiver);
    const triangleValues = packTerraPatchGiTriangles([nearSourceBlocker]);
    const packed = unpackQuantizedInputs(patchValues, triangleValues);
    const originalCpu = solveTerraDiffusePatchGiCpu(sourceAndReceiver, [nearSourceBlocker]);
    const quantizedCpu = solveTerraDiffusePatchGiCpu(packed.patches, packed.triangles);

    const module = device.createShaderModule({
      label: 'Terra patch GI large-coordinate parity fixture',
      code: TERRA_PATCH_DIFFUSE_GI_WGSL,
    });
    const compilation = await module.getCompilationInfo();
    const compileErrors = compilation.messages.filter((message) => message.type === 'error');
    if (compileErrors.length > 0) {
      throw new Error('WGSL compilation failed: ' + compileErrors.map((message) => message.message).join('; '));
    }
    const pipeline = device.createComputePipeline({
      label: 'Terra patch GI large-coordinate parity pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });

    const patchBuffer = device.createBuffer({
      label: 'large-coordinate patch records',
      size: patchValues.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const triangleBuffer = device.createBuffer({
      label: 'large-coordinate blocker record',
      size: triangleValues.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outputBuffer = device.createBuffer({
      label: 'large-coordinate patch output',
      size: sourceAndReceiver.length * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const paramsBuffer = device.createBuffer({
      label: 'large-coordinate patch counts',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const readback = device.createBuffer({
      label: 'large-coordinate patch readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(patchBuffer, triangleBuffer, outputBuffer, paramsBuffer, readback);
    write(device, patchBuffer, patchValues);
    write(device, triangleBuffer, triangleValues);
    device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([sourceAndReceiver.length, 1, 0, 0]));

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: patchBuffer } },
        { binding: 1, resource: { buffer: triangleBuffer } },
        { binding: 2, resource: { buffer: outputBuffer } },
        { binding: 3, resource: { buffer: paramsBuffer } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: 'large-coordinate patch GI encoder' });
    const pass = encoder.beginComputePass({ label: 'large-coordinate patch GI pass' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, sourceAndReceiver.length * 16);
    device.queue.submit([encoder.finish()]);

    await readback.mapAsync(GPUMapMode.READ);
    const gpu = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const gpuReceiver = [gpu[4]!, gpu[5]!, gpu[6]!];
    const expectedQuantized = [quantizedCpu[3]!, quantizedCpu[4]!, quantizedCpu[5]!];
    const expectedOriginal = [originalCpu[3]!, originalCpu[4]!, originalCpu[5]!];
    for (let channel = 0; channel < 3; channel += 1) {
      const tolerance = Math.max(2e-5, Math.abs(expectedQuantized[channel]!) * 2e-4);
      if (Math.abs(gpuReceiver[channel]! - expectedQuantized[channel]!) > tolerance) {
        throw new Error(
          'GPU differs from CPU on packed f32 inputs at channel ' + channel +
          ': GPU=' + gpuReceiver[channel] + ', quantized CPU=' + expectedQuantized[channel] +
          ', tolerance=' + tolerance,
        );
      }
    }
    return [
      'PASS large-coordinate GPU agrees with CPU on packed f32 inputs',
      'packed blocker z=' + triangleValues[2],
      'packed source z=' + patchValues[2],
      'packed source ray-origin z=' + Math.fround(patchValues[2]! + patchValues[6]! * 1e-4),
      'CPU receiver RGB from requested inputs=' + expectedOriginal.join(', '),
      'CPU receiver RGB reconstructed from packed f32 inputs=' + expectedQuantized.join(', '),
      'GPU receiver RGB=' + gpuReceiver.join(', '),
    ].join('\\n');
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch {}
    }
    try { device.destroy(); } catch {}
  }
}
