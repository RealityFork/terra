/** Viewer-only bind-group layouts for opt-in SSAO pipeline variants.
 * The shadowed layout merges directional shadow resources and AO visibility in
 * group 3 so it stays within WebGPU's four-group baseline limit.
 */
export interface TerraViewerSsaoLayouts {
  readonly visibility: GPUBindGroupLayout;
  readonly shadowedVisibility: GPUBindGroupLayout;
  readonly direct: GPUPipelineLayout;
  readonly shadowed: GPUPipelineLayout;
}

export function createTerraViewerSsaoLayouts(
  device: GPUDevice,
  base: {
    readonly scene: GPUBindGroupLayout;
    readonly material: GPUBindGroupLayout;
    readonly model: GPUBindGroupLayout;
  },
): TerraViewerSsaoLayouts {
  const visibility = device.createBindGroupLayout({
    label: 'Terra viewer SSAO visibility input',
    entries: [{
      binding: 0,
      visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: 'float', viewDimension: '2d' },
    }],
  });
  const shadowedVisibility = device.createBindGroupLayout({
    label: 'Terra viewer shadow and SSAO inputs',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  });
  return {
    visibility,
    shadowedVisibility,
    direct: device.createPipelineLayout({
      label: 'Terra viewer SSAO PBR layout',
      bindGroupLayouts: [base.scene, base.material, base.model, visibility],
    }),
    shadowed: device.createPipelineLayout({
      label: 'Terra viewer SSAO shadowed PBR layout',
      bindGroupLayouts: [base.scene, base.material, base.model, shadowedVisibility],
    }),
  };
}
