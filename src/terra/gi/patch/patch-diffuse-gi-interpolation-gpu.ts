import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  packTerraPatchGiTriangles,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import {
  TERRA_PATCH_GI_MAX_SURFACE_SAMPLES,
  TerraPatchGiInterpolationError,
  validateTerraPatchGiSurfaceInterpolationInput,
  type TerraPatchGiInterpolationOptions,
  type TerraPatchGiSurfaceSample,
} from './patch-diffuse-gi-interpolation.ts';
import { TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE } from './patch-diffuse-gi-spatial-filter.ts';
import { TERRA_PATCH_DIFFUSE_GI_INTERPOLATION_WGSL } from './patch-diffuse-gi-interpolation-wgsl.ts';

const RECORD_BYTES = 64;
const RGBA_BYTES = 16;
const TRIANGLE_BYTES = 48;
const PARAMS_BYTES = 32;
const WORKGROUP_SIZE = 64;

export class TerraPatchGiInterpolationGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiInterpolationGpuError';
  }
}

export interface TerraPatchGiInterpolationGpuCapacity {
  readonly sampleCapacity: number;
  readonly patchCapacity: number;
  readonly triangleCapacity: number;
  readonly recordsBufferBytes: number;
  readonly radianceBufferBytes: number;
  readonly triangleBufferBytes: number;
  readonly outputBufferBytes: number;
  readonly workgroupsX: number;
}

export interface TerraPatchGiInterpolationGpuPass {
  /** Caller-owned one-bounce solver output: one vec4 per patch, alpha 1=present / 0=missing. */
  readonly patchRadianceBuffer: GPUBuffer;
  readonly outputBuffer: GPUBuffer;
  readonly maxInputRadiance: number;
  readonly capacity: TerraPatchGiInterpolationGpuCapacity;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /** Queue interpolation; copy output before the next encode if this result must be retained. */
  encode(
    samples: readonly TerraPatchGiSurfaceSample[],
    patches: readonly TerraDiffusePatch[],
    triangles: readonly TerraGiTriangle[],
    options: TerraPatchGiInterpolationOptions,
  ): GPUBuffer;
  dispose(): void;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function withScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validation = false;
  let oom = false;
  let failed = false;
  let cause: unknown;
  let value!: T;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validation = true;
    device.pushErrorScope('out-of-memory');
    oom = true;
    value = operation();
  } catch (error) {
    failed = true;
    cause = error;
  }
  const pending: Promise<GPUError | null>[] = [];
  if (oom) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  if (validation) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') errors.push(result.reason);
    else if (result.value) errors.push(result.value);
  }
  if (failed || errors.length) {
    throw new TerraPatchGiInterpolationGpuError(
      label + ' failed' + (errors.length ? ': ' + errors.map(errorMessage).join('; ') : ''),
      { cause: failed ? cause : errors[0] },
    );
  }
  return value;
}

function destroyAll(buffers: readonly GPUBuffer[]): void {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* best-effort cleanup, including device loss */ }
  }
}

function checkedCapacity(
  device: GPUDevice,
  sampleCapacity: number,
  patchCapacity: number,
  triangleCapacity: number,
): TerraPatchGiInterpolationGpuCapacity {
  if (!Number.isSafeInteger(sampleCapacity) || sampleCapacity < 1 ||
      sampleCapacity > TERRA_PATCH_GI_MAX_SURFACE_SAMPLES) {
    throw new TerraPatchGiInterpolationGpuError(
      'sampleCapacity must be in [1, ' + TERRA_PATCH_GI_MAX_SURFACE_SAMPLES + ']',
    );
  }
  if (!Number.isSafeInteger(patchCapacity) || patchCapacity < 1 || patchCapacity > TERRA_PATCH_GI_MAX_PATCHES) {
    throw new TerraPatchGiInterpolationGpuError('patchCapacity must be in [1, ' + TERRA_PATCH_GI_MAX_PATCHES + ']');
  }
  if (!Number.isSafeInteger(triangleCapacity) || triangleCapacity < 0 ||
      triangleCapacity > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiInterpolationGpuError(
      'triangleCapacity must be in [0, ' + TERRA_PATCH_GI_MAX_TRIANGLES + ']',
    );
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 4) {
    throw new TerraPatchGiInterpolationGpuError('surface interpolation requires four storage buffers per shader stage');
  }
  const capacity: TerraPatchGiInterpolationGpuCapacity = {
    sampleCapacity,
    patchCapacity,
    triangleCapacity,
    recordsBufferBytes: (sampleCapacity + patchCapacity) * RECORD_BYTES,
    radianceBufferBytes: patchCapacity * RGBA_BYTES,
    triangleBufferBytes: Math.max(1, triangleCapacity) * TRIANGLE_BYTES,
    outputBufferBytes: sampleCapacity * RGBA_BYTES,
    workgroupsX: Math.ceil(sampleCapacity / WORKGROUP_SIZE),
  };
  const bufferSizes = [
    capacity.recordsBufferBytes,
    capacity.radianceBufferBytes,
    capacity.triangleBufferBytes,
    capacity.outputBufferBytes,
  ];
  if (bufferSizes.some((size) => size > device.limits.maxBufferSize)) {
    throw new TerraPatchGiInterpolationGpuError('surface interpolation buffers exceed maxBufferSize');
  }
  if (bufferSizes.some((size) => size > device.limits.maxStorageBufferBindingSize)) {
    throw new TerraPatchGiInterpolationGpuError('surface interpolation storage binding exceeds maxStorageBufferBindingSize');
  }
  if (PARAMS_BYTES > device.limits.maxBufferSize ||
      PARAMS_BYTES > device.limits.maxUniformBufferBindingSize) {
    throw new TerraPatchGiInterpolationGpuError('surface interpolation parameters exceed device uniform limits');
  }
  if (capacity.workgroupsX > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraPatchGiInterpolationGpuError('surface interpolation dispatch exceeds workgroup limit');
  }
  return capacity;
}

function packRecords(
  samples: readonly TerraPatchGiSurfaceSample[],
  patches: readonly TerraDiffusePatch[],
): Float32Array {
  const records = new Float32Array((samples.length + patches.length) * RECORD_BYTES / 4);
  const writeRecord = (
    offset: number,
    center: readonly [number, number, number],
    area: number,
    normal: readonly [number, number, number],
    albedo: readonly [number, number, number],
  ): void => {
    records.set([center[0], center[1], center[2], area], offset);
    records.set([normal[0], normal[1], normal[2], 0], offset + 4);
    records.set([albedo[0], albedo[1], albedo[2], 0], offset + 8);
    records.set([0, 0, 0, 0], offset + 12);
  };
  for (let index = 0; index < samples.length; index += 1) {
    const sample = samples[index]!;
    writeRecord(index * 16, sample.position, 0, sample.normal, [0, 0, 0]);
  }
  for (let index = 0; index < patches.length; index += 1) {
    const patch = patches[index]!;
    writeRecord((samples.length + index) * 16, patch.center, patch.area, patch.normal, patch.albedo);
  }
  return records;
}

export async function createTerraPatchGiInterpolationGpuPass(
  device: GPUDevice,
  sampleCapacity: number,
  patchCapacity: number,
  triangleCapacity: number,
  patchRadianceBuffer: GPUBuffer,
): Promise<TerraPatchGiInterpolationGpuPass> {
  if (!patchRadianceBuffer ||
      (patchRadianceBuffer.usage & GPUBufferUsage.STORAGE) === 0 ||
      patchRadianceBuffer.size < patchCapacity * RGBA_BYTES) {
    throw new TerraPatchGiInterpolationGpuError(
      'patchRadianceBuffer must have STORAGE usage and space for patchCapacity vec4 values',
    );
  }
  const capacity = checkedCapacity(device, sampleCapacity, patchCapacity, triangleCapacity);
  const buffers: GPUBuffer[] = [];
  let lost = false;
  let lossMessage = '';
  void device.lost.then((info) => {
    lost = true;
    lossMessage = info.message || 'device lost';
    destroyAll(buffers);
  });
  try {
    const initial = await withScopes(device, 'surface interpolation shader and buffer allocation', () => {
      const records = device.createBuffer({
        label: 'Terra GI surface queries and patch geometry',
        size: capacity.recordsBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(records);
      const triangles = device.createBuffer({
        label: 'Terra GI surface interpolation blockers',
        size: capacity.triangleBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(triangles);
      const output = device.createBuffer({
        label: 'Terra GI interpolated surface radiance',
        size: capacity.outputBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      buffers.push(output);
      const params = device.createBuffer({
        label: 'Terra GI surface interpolation parameters',
        size: PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(params);
      const module = device.createShaderModule({
        label: 'Terra bounded patch GI surface interpolation WGSL',
        code: TERRA_PATCH_DIFFUSE_GI_INTERPOLATION_WGSL,
      });
      return { records, triangles, output, params, module };
    });
    const compilation = await initial.module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) {
      throw new TerraPatchGiInterpolationGpuError(
        'surface interpolation WGSL compilation failed: ' + errors.map((item) => item.message).join('; '),
      );
    }
    if (lost) {
      throw new TerraPatchGiInterpolationGpuError('device lost during surface interpolation setup: ' + lossMessage);
    }
    const setup = await withScopes(device, 'surface interpolation pipeline and bind group creation', () => {
      const pipeline = device.createComputePipeline({
        label: 'Terra patch GI surface interpolation pipeline',
        layout: 'auto',
        compute: { module: initial.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra GI surface interpolation buffers',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: initial.records } },
          { binding: 1, resource: { buffer: patchRadianceBuffer, size: capacity.radianceBufferBytes } },
          { binding: 2, resource: { buffer: initial.triangles } },
          { binding: 3, resource: { buffer: initial.output } },
          { binding: 4, resource: { buffer: initial.params } },
        ],
      });
      return { pipeline, bindGroup };
    });
    if (lost) {
      throw new TerraPatchGiInterpolationGpuError('device lost during surface interpolation setup: ' + lossMessage);
    }

    let disposed = false;
    const assertActive = (): void => {
      if (disposed) throw new TerraPatchGiInterpolationGpuError('surface interpolation GPU pass is disposed');
      if (lost) throw new TerraPatchGiInterpolationGpuError('surface interpolation GPU device is lost: ' + lossMessage);
    };
    const pass: TerraPatchGiInterpolationGpuPass = {
      patchRadianceBuffer,
      outputBuffer: initial.output,
      maxInputRadiance: TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE,
      capacity,
      get disposed() { return disposed; },
      get deviceLost() { return lost; },
      encode(samples, patches, triangles, options): GPUBuffer {
        assertActive();
        if (samples.length > capacity.sampleCapacity || patches.length > capacity.patchCapacity ||
            triangles.length > capacity.triangleCapacity) {
          throw new TerraPatchGiInterpolationGpuError('surface interpolation input exceeds its allocated capacity');
        }
        let checked;
        try {
          checked = validateTerraPatchGiSurfaceInterpolationInput(
            samples,
            patches,
            new Float32Array(patches.length * 3),
            options,
            triangles,
          );
        } catch (error) {
          if (error instanceof TerraPatchGiInterpolationError) {
            throw new TerraPatchGiInterpolationGpuError(error.message, { cause: error });
          }
          throw error;
        }
        const records = packRecords(checked.samples, checked.patches);
        const packedTriangles = packTerraPatchGiTriangles(checked.triangles);
        const paramsData = new ArrayBuffer(PARAMS_BYTES);
        const params = new DataView(paramsData);
        params.setUint32(0, checked.samples.length, true);
        params.setUint32(4, checked.patches.length, true);
        params.setUint32(8, checked.triangles.length, true);
        params.setFloat32(12, checked.radius, true);
        params.setFloat32(16, checked.minNormalDot, true);
        try {
          device.queue.writeBuffer(initial.records, 0, new Uint8Array(
            records.buffer as ArrayBuffer, records.byteOffset, records.byteLength,
          ));
          device.queue.writeBuffer(initial.triangles, 0, new Uint8Array(
            packedTriangles.buffer as ArrayBuffer, packedTriangles.byteOffset, packedTriangles.byteLength,
          ));
          device.queue.writeBuffer(initial.params, 0, paramsData);
          const encoder = device.createCommandEncoder({ label: 'Terra GI surface interpolation dispatch' });
          const compute = encoder.beginComputePass({ label: 'Terra bounded patch GI surface interpolation' });
          compute.setPipeline(setup.pipeline);
          compute.setBindGroup(0, setup.bindGroup);
          compute.dispatchWorkgroups(Math.ceil(checked.samples.length / WORKGROUP_SIZE));
          compute.end();
          device.queue.submit([encoder.finish()]);
          return initial.output;
        } catch (error) {
          pass.dispose();
          throw new TerraPatchGiInterpolationGpuError(
            'surface interpolation dispatch failed; owned buffers released',
            { cause: error },
          );
        }
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        destroyAll(buffers);
      },
    };
    return pass;
  } catch (error) {
    destroyAll(buffers);
    if (error instanceof TerraPatchGiInterpolationGpuError) throw error;
    throw new TerraPatchGiInterpolationGpuError(
      'could not initialize surface interpolation GPU pass: ' + errorMessage(error),
      { cause: error },
    );
  }
}
