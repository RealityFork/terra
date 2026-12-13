import {
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../../../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  createTerraPatchDiffuseGiGpuPass,
  type TerraPatchDiffuseGiGpuPass,
} from '../../../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';

const visiblePatches: TerraDiffusePatch[] = [
  { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0.5, 0.25, 1], radiance: [0, 0, 0] },
  { center: [0, 0, 2], area: 1, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [2, 1, 0.5] },
];
const blocker: TerraGiTriangle = {
  a: [-1, -1, 1], b: [1, -1, 1], c: [0, 1, 1],
};
const samples: readonly {
  readonly label: string;
  readonly patches: readonly TerraDiffusePatch[];
  readonly triangles: readonly TerraGiTriangle[];
}[] = [
  { label: 'visible facing exchange; no blockers', patches: visiblePatches, triangles: [] },
  { label: 'same patches with explicit triangle blocker', patches: visiblePatches, triangles: [blocker] },
  {
    label: 'back-facing patches with explicit blocker input',
    patches: visiblePatches.map((item) => ({ ...item, normal: [0, 0, 1] as const })),
    triangles: [],
  },
];

export async function runTerraPatchDiffuseGiReusableGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let pass: TerraPatchDiffuseGiGpuPass | undefined;
  try {
    pass = await createTerraPatchDiffuseGiGpuPass(device, 2, 1);
    const readback = device.createBuffer({
      label: 'Fixture-only patch GI readback',
      size: pass.capacity.outputBufferBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(readback);
    const lines: string[] = [];
    for (const sample of samples) {
      const output = pass.encode(sample.patches, sample.triangles);
      const encoder = device.createCommandEncoder({ label: sample.label + ' fixture readback' });
      encoder.copyBufferToBuffer(output, 0, readback, 0, sample.patches.length * 16);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const cpu = solveTerraDiffusePatchGiCpu(sample.patches, sample.triangles);
      for (let patchIndex = 0; patchIndex < sample.patches.length; patchIndex += 1) {
        for (let channel = 0; channel < 3; channel += 1) {
          const expected = cpu[patchIndex * 3 + channel]!;
          const actual = gpu[patchIndex * 4 + channel]!;
          const tolerance = Math.max(2e-5, Math.abs(expected) * 2e-4);
          if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
            throw new Error(sample.label + ' patch ' + patchIndex + ' channel ' + channel +
              ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
          }
        }
      }
      lines.push('PASS ' + sample.label + ' — reusable API agrees with CPU reference');
    }
    pass.dispose();
    if (pass.capacity.patchBufferBytes > device.limits.maxStorageBufferBindingSize) {
      throw new Error('Fixture pass allocated beyond device storage binding limit');
    }
    return lines.join('\\n');
  } finally {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* device loss cleanup */ }
    }
    pass?.dispose();
    try { device.destroy(); } catch { /* device loss cleanup */ }
  }
}
