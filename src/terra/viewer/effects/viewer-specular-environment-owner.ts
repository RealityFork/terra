import { TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID, type TerraEnvironmentGenerationResult } from '../../lighting/environment/environment-generation-worker.ts';
import { createTerraSpecularIblGpuResources, type TerraSpecularIblGpuResources } from '../../lighting/environment/specular-ibl-gpu.ts';

const DIFFUSE_SH_UNIFORM_BYTES = 160;

export interface ViewerSpecularEnvironmentState {
  readonly generation: number;
  readonly sourceRevision: number;
  readonly yawRadians: number;
  readonly diffuseCoefficients: Float32Array;
  readonly gpu: TerraSpecularIblGpuResources;
  readonly diffuseShBuffer: GPUBuffer;
  readonly controlsBuffer: GPUBuffer;
  readonly bindGroup: GPUBindGroup;
}

export interface ViewerSpecularEnvironmentBuildOptions {
  readonly device: GPUDevice;
  readonly sceneUniformBuffer: GPUBuffer;
  readonly shadowUniformBuffer: GPUBuffer;
  readonly specularDirectSceneLayout: GPUBindGroupLayout;
  readonly existingTextureBytes: number;
  readonly writeDiffuseIblBuffer: (buffer: GPUBuffer, coefficients: Float32Array) => void;
}

export function disposeViewerSpecularEnvironment(state: ViewerSpecularEnvironmentState | undefined): void {
  if (!state) return;
  try { state.diffuseShBuffer.destroy(); } catch { /* device loss cleanup */ }
  try { state.controlsBuffer.destroy(); } catch { /* device loss cleanup */ }
  state.gpu.dispose();
}

async function captureViewerSpecularGpuOperation<T>(
  device: GPUDevice,
  label: string,
  operation: () => T,
): Promise<T> {
  let pushed = 0;
  let result!: T;
  let operationError: unknown;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    pushed += 1;
    device.pushErrorScope('out-of-memory');
    pushed += 1;
    result = operation();
  } catch (error) {
    operationError = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (pushed > 0) {
    pushed -= 1;
    try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  for (const pop of await Promise.allSettled(pops)) {
    if (pop.status === 'rejected') errors.push(pop.reason);
    else if (pop.value) errors.push(pop.value);
  }
  if (operationError || errors.length > 0) {
    const cause = operationError ?? errors[0];
    const details = [operationError, ...errors].filter(Boolean)
      .map((error) => error instanceof Error ? error.message : String(error)).join('; ');
    throw new Error(label + ' failed' + (details ? ': ' + details : ''), { cause });
  }
  return result;
}

export async function buildViewerSpecularEnvironment(
  result: TerraEnvironmentGenerationResult,
  sourceRevision: number,
  options: ViewerSpecularEnvironmentBuildOptions,
): Promise<ViewerSpecularEnvironmentState> {
  const { device, sceneUniformBuffer, shadowUniformBuffer, specularDirectSceneLayout } = options;
  if (result.colorTransformId !== TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID ||
      result.sourceColorSpace !== 'Radiance-standard-RGB' ||
      result.specularColorSpace !== 'Radiance-standard-RGB' ||
      result.diffuseColorSpace !== 'linear-sRGB' ||
      !Number.isFinite(result.yawRadians) || !Number.isFinite(Math.fround(result.yawRadians))) {
    throw new Error('Worker environment metadata does not match the viewer color/yaw contract.');
  }
  const gpu = await createTerraSpecularIblGpuResources(device, {
    prefilter: result.specular.prefilter,
    lut: result.specular.lut,
    sampleWorkUnits: result.specular.sampleWorkUnits,
    cpuArrayBytes: result.specular.cpuArrayBytes,
  }, {
    existingTextureBytes: options.existingTextureBytes,
  });
  let diffuseShBuffer: GPUBuffer | undefined;
  let controlsBuffer: GPUBuffer | undefined;
  try {
    const bindGroup = await captureViewerSpecularGpuOperation(device, 'specular group-0 setup', () => {
      diffuseShBuffer = device.createBuffer({
        label: 'Terra specular environment paired diffuse SH',
        size: DIFFUSE_SH_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      controlsBuffer = device.createBuffer({
        label: 'Terra specular environment controls',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      options.writeDiffuseIblBuffer(diffuseShBuffer, result.diffuseCoefficients);
      const controls = new Float32Array([1, result.yawRadians, result.specular.prefilter.levels.length - 1, 0]);
      device.queue.writeBuffer(
        controlsBuffer,
        0,
        new Uint8Array(controls.buffer as ArrayBuffer, controls.byteOffset, controls.byteLength),
      );
      return device.createBindGroup({
        label: 'Terra atomic diffuse/specular environment group 0',
        layout: specularDirectSceneLayout!,
        entries: [
          { binding: 0, resource: { buffer: sceneUniformBuffer! } },
          { binding: 1, resource: { buffer: diffuseShBuffer! } },
          { binding: 2, resource: { buffer: shadowUniformBuffer! } },
          { binding: 3, resource: gpu.cubeView },
          { binding: 4, resource: gpu.cubeSampler },
          { binding: 5, resource: gpu.brdfView },
          { binding: 6, resource: gpu.brdfSampler },
          { binding: 7, resource: { buffer: controlsBuffer! } },
        ],
      });
    });
    return Object.freeze({
      generation: result.generation,
      sourceRevision,
      yawRadians: result.yawRadians,
      diffuseCoefficients: result.diffuseCoefficients,
      gpu,
      diffuseShBuffer: diffuseShBuffer!,
      controlsBuffer: controlsBuffer!,
      bindGroup,
    });
  } catch (error) {
    try { diffuseShBuffer?.destroy(); } catch { /* best-effort candidate cleanup */ }
    try { controlsBuffer?.destroy(); } catch { /* best-effort candidate cleanup */ }
    gpu.dispose();
    throw error;
  }
}

