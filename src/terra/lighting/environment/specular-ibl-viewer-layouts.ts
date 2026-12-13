import { TERRA_SPECULAR_IBL_BINDINGS } from './specular-ibl-shader.ts';

export interface TerraSpecularIblViewerLayoutSizes {
  readonly sceneUniformBytes: number;
  readonly diffuseShUniformBytes: number;
  readonly shadowUniformBytes: number;
  readonly controlsUniformBytes: number;
}

export interface TerraSpecularIblViewerLayouts {
  readonly scene: GPUBindGroupLayout;
  readonly pipeline: GPUPipelineLayout;
}

/**
 * Creates the opt-in direct PBR layout that adds cube/LUT resources to group 0.
 * Baseline viewer layouts remain unchanged; this variant has three groups total.
 */
export function createTerraSpecularIblViewerLayouts(
  device: GPUDevice,
  base: {
    readonly material: GPUBindGroupLayout;
    readonly model: GPUBindGroupLayout;
  },
  sizes: TerraSpecularIblViewerLayoutSizes,
): TerraSpecularIblViewerLayouts {
  if (!device || !device.limits || device.limits.maxBindGroups < TERRA_SPECULAR_IBL_BINDINGS.requiredBindGroupCount) {
    throw new Error('Specular IBL requires the viewer four-bind-group device baseline.');
  }
  for (const [label, size] of Object.entries(sizes)) {
    if (!Number.isSafeInteger(size) || size <= 0) {
      throw new Error(label + ' must be a positive safe integer.');
    }
  }
  const scene = device.createBindGroupLayout({
    label: 'Terra viewer specular IBL direct scene bindings',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.sceneUniformBytes } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.diffuseShUniformBytes } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.shadowUniformBytes } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: 'cube' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.controlsUniformBytes } },
    ],
  });
  const pipeline = device.createPipelineLayout({
    label: 'Terra viewer direct PBR with specular IBL',
    bindGroupLayouts: [scene, base.material, base.model],
  });
  return { scene, pipeline };
}
