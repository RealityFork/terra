import {
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  solveTerraDiffusePatchGiCpu,
  TERRA_PATCH_DIFFUSE_GI_WGSL,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../../../src/terra/gi/patch/patch-diffuse-gi.ts';

const patches: TerraDiffusePatch[] = [
  { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0.5, 0.25, 1], radiance: [0, 0, 0] },
  { center: [0, 0, 2], area: 1, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [2, 1, 0.5] },
];
const blocker: TerraGiTriangle = {
  a: [-1, -1, 1], b: [1, -1, 1], c: [0, 1, 1],
};
const cases: readonly { readonly label: string; readonly patches: readonly TerraDiffusePatch[]; readonly triangles: readonly TerraGiTriangle[] }[] = [
  { label: 'visible facing exchange', patches, triangles: [] },
  { label: 'blocked exchange', patches, triangles: [blocker] },
  { label: 'back-facing surfaces', patches: patches.map((patch) => ({ ...patch, normal: [0, 0, 1] as const })), triangles: [] },
];

function write(device: GPUDevice, buffer: GPUBuffer, values: Float32Array): void {
  const bytes = new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength);
  device.queue.writeBuffer(buffer, 0, bytes);
}

export async function runTerraPatchDiffuseGiGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  void device.lost.then((info) => diagnostics.push('device lost: ' + info.message));
  try {
    const module = device.createShaderModule({ label: 'Terra one-bounce patch GI', code: TERRA_PATCH_DIFFUSE_GI_WGSL });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length > 0) throw new Error('WGSL compilation failed: ' + errors.map((message) => message.message).join('; '));
    device.pushErrorScope('validation');
    const pipeline = device.createComputePipeline({
      label: 'Terra bounded patch GI compute',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Pipeline validation failed: ' + pipelineError.message);

    const lines: string[] = [];
    for (const sample of cases) {
      const patchValues = packTerraPatchGiPatches(sample.patches);
      const triangleValues = packTerraPatchGiTriangles(sample.triangles);
      const patchBuffer = device.createBuffer({
        label: sample.label + ' patch records',
        size: patchValues.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const triangleBuffer = device.createBuffer({
        label: sample.label + ' blocker records',
        size: triangleValues.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const outputBuffer = device.createBuffer({
        label: sample.label + ' result records',
        size: sample.patches.length * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const paramsBuffer = device.createBuffer({
        label: sample.label + ' counts',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const readback = device.createBuffer({
        label: sample.label + ' readback',
        size: 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      buffers.push(patchBuffer, triangleBuffer, outputBuffer, paramsBuffer, readback);
      write(device, patchBuffer, patchValues);
      write(device, triangleBuffer, triangleValues);
      device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([sample.patches.length, sample.triangles.length, 0, 0]));
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: patchBuffer } },
          { binding: 1, resource: { buffer: triangleBuffer } },
          { binding: 2, resource: { buffer: outputBuffer } },
          { binding: 3, resource: { buffer: paramsBuffer } },
        ],
      });
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: sample.label + ' GI encoder' });
      const pass = encoder.beginComputePass({ label: sample.label + ' GI pass' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(sample.patches.length / 64));
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, sample.patches.length * 16);
      device.queue.submit([encoder.finish()]);
      const validation = await device.popErrorScope();
      if (validation) throw new Error(sample.label + ' dispatch validation failed: ' + validation.message);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const cpu = solveTerraDiffusePatchGiCpu(sample.patches, sample.triangles);
      for (let patch = 0; patch < sample.patches.length; patch += 1) {
        for (let channel = 0; channel < 3; channel += 1) {
          const expected = cpu[patch * 3 + channel]!;
          const actual = gpu[patch * 4 + channel]!;
          const tolerance = Math.max(2e-5, Math.abs(expected) * 2e-4);
          if (Math.abs(actual - expected) > tolerance) {
            throw new Error(sample.label + ' patch ' + patch + ' channel ' + channel +
              ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
          }
        }
      }
      lines.push('PASS ' + sample.label + ': GPU agrees with independent CPU oracle');
    }
    if (diagnostics.length > 0) throw new Error('GPU diagnostic: ' + diagnostics.join('; '));
    return lines.join('\\n');
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch {}
    }
    try { device.destroy(); } catch {}
  }
}
