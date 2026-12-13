import {
  evaluateTerraPointLightAtPatch,
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  solveTerraDiffusePatchGiCpu,
  TERRA_PATCH_DIFFUSE_GI_WGSL,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../../../src/terra/gi/patch/patch-diffuse-gi.ts';

const bounceBase: TerraDiffusePatch = {
  center: [0, 0, 0],
  area: 0.25,
  normal: [0, 0, 1],
  albedo: [0.8, 0.4, 0.2],
  radiance: [0, 0, 0],
};
const receiver: TerraDiffusePatch = {
  center: [0, 0, 2],
  area: 0.25,
  normal: [0, 0, -1],
  albedo: [0.5, 0.75, 1],
  radiance: [0, 0, 0],
};
const sourceBlocker: TerraGiTriangle = {
  a: [0.25, -1, -1],
  b: [0.25, 1, -1],
  c: [0.25, 0, 1],
};
const receiverBlocker: TerraGiTriangle = {
  a: [-1, -1, 1],
  b: [1, -1, 1],
  c: [0, 1, 1],
};

type Sample = {
  readonly label: string;
  readonly patches: readonly TerraDiffusePatch[];
  readonly triangles: readonly TerraGiTriangle[];
};

function bytes(values: Float32Array | Uint32Array): Uint8Array<ArrayBuffer> {
  return new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength);
}

function assertNear(actual: number, expected: number, label: string): void {
  const tolerance = Math.max(2e-5, Math.abs(expected) * 2e-4);
  if (Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': GPU ' + actual + ' differs from CPU ' + expected + ' (tol ' + tolerance + ')');
  }
}

export async function runTerraPatchDiffuseGiDynamicsGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  void device.lost.then((info) => diagnostics.push('device lost: ' + info.message));

  try {
    const intensity = [2, 1, 0.5] as const;
    const lightA = { position: [0, 0, 1] as const, intensity };
    const lightB = { position: [0, 0, 0.5] as const, intensity };
    const radianceA = evaluateTerraPointLightAtPatch(bounceBase, lightA);
    const radianceB = evaluateTerraPointLightAtPatch(bounceBase, lightB);
    if (!(radianceB[0] > radianceA[0] * 3.99)) {
      throw new Error('Point-light position change did not produce the expected inverse-square change.');
    }

    const samples: readonly Sample[] = [
      { label: 'point light position A', patches: [receiver, { ...bounceBase, radiance: radianceA }], triangles: [] },
      { label: 'point light position B', patches: [receiver, { ...bounceBase, radiance: radianceB }], triangles: [] },
      {
        label: 'source to bounce visibility blocker',
        patches: [receiver, { ...bounceBase, radiance: evaluateTerraPointLightAtPatch(bounceBase, { position: [1, 0, 1], intensity }, [sourceBlocker]) }],
        triangles: [],
      },
      {
        label: 'bounce to receiver visibility blocker',
        patches: [receiver, { ...bounceBase, radiance: radianceB }],
        triangles: [receiverBlocker],
      },
      {
        label: 'close large patch view-factor clamp',
        patches: [
          receiver,
          { ...bounceBase, center: [0, 0, 1], area: 4, radiance: [2, 1, 0.5] },
        ],
        triangles: [],
      },
    ];

    const module = device.createShaderModule({ label: 'Terra dynamic one-bounce patch GI', code: TERRA_PATCH_DIFFUSE_GI_WGSL });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('; '));
    }
    device.pushErrorScope('validation');
    const pipeline = device.createComputePipeline({
      label: 'Terra patch GI dynamics pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Pipeline validation failed: ' + pipelineError.message);

    const patchBuffer = device.createBuffer({
      label: 'Dynamic patch records',
      size: 2 * 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const triangleBuffer = device.createBuffer({
      label: 'Dynamic visibility triangle records',
      size: 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outputBuffer = device.createBuffer({
      label: 'Dynamic one-bounce outputs',
      size: 2 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const paramsBuffer = device.createBuffer({
      label: 'Dynamic patch and blocker counts',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const readback = device.createBuffer({
      label: 'Dynamic patch GI readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(patchBuffer, triangleBuffer, outputBuffer, paramsBuffer, readback);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: patchBuffer } },
        { binding: 1, resource: { buffer: triangleBuffer } },
        { binding: 2, resource: { buffer: outputBuffer } },
        { binding: 3, resource: { buffer: paramsBuffer } },
      ],
    });

    const lines: string[] = [];
    for (const sample of samples) {
      device.queue.writeBuffer(patchBuffer, 0, bytes(packTerraPatchGiPatches(sample.patches)));
      device.queue.writeBuffer(triangleBuffer, 0, bytes(packTerraPatchGiTriangles(sample.triangles)));
      device.queue.writeBuffer(
        paramsBuffer,
        0,
        bytes(new Uint32Array([sample.patches.length, sample.triangles.length, 0, 0])),
      );
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: sample.label + ' command encoder' });
      const pass = encoder.beginComputePass({ label: sample.label + ' compute pass' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, 32);
      device.queue.submit([encoder.finish()]);
      const dispatchError = await device.popErrorScope();
      if (dispatchError) throw new Error(sample.label + ' dispatch failed validation: ' + dispatchError.message);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const cpu = solveTerraDiffusePatchGiCpu(sample.patches, sample.triangles);
      for (let patchIndex = 0; patchIndex < sample.patches.length; patchIndex += 1) {
        for (let channel = 0; channel < 3; channel += 1) {
          assertNear(
            gpu[patchIndex * 4 + channel]!,
            cpu[patchIndex * 3 + channel]!,
            sample.label + ' patch ' + patchIndex + ' channel ' + channel,
          );
        }
      }
      if (sample.label === 'point light position A') {
        lines.push('PASS sequential point-light A: direct bounce radiance ' + radianceA[0].toFixed(6));
      } else if (sample.label === 'point light position B') {
        lines.push('PASS sequential point-light B: direct bounce radiance ' + radianceB[0].toFixed(6));
      } else {
        lines.push('PASS ' + sample.label);
      }
    }
    if (diagnostics.length > 0) throw new Error('GPU runtime diagnostic: ' + diagnostics.join('; '));
    return lines.join('\\n');
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch {}
    }
    try { device.destroy(); } catch {}
  }
}
