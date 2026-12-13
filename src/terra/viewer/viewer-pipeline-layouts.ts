export interface ViewerPipelineLayoutSizes {
  readonly sceneUniformBytes: number;
  readonly diffuseShUniformBytes: number;
  readonly shadowUniformBytes: number;
  readonly materialUniformBytes: number;
  readonly modelUniformBytes: number;
}

export interface ViewerPbrPipelineLayouts {
  readonly scene: GPUBindGroupLayout;
  readonly material: GPUBindGroupLayout;
  readonly model: GPUBindGroupLayout;
  readonly shadowMap: GPUBindGroupLayout;
  readonly directPipeline: GPUPipelineLayout;
  readonly shadowPipeline: GPUPipelineLayout;
}

/** Shared binding and pipeline layouts used by the viewer and its GPU regression fixture. */
export function createViewerPbrPipelineLayouts(
  device: GPUDevice,
  sizes: ViewerPipelineLayoutSizes,
): ViewerPbrPipelineLayouts {
  const scene = device.createBindGroupLayout({
    label: 'Terra viewer scene and diffuse environment bindings',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.sceneUniformBytes } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.diffuseShUniformBytes } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: sizes.shadowUniformBytes } },
    ],
  });
  const materialEntries: GPUBindGroupLayoutEntry[] = [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform', minBindingSize: sizes.materialUniformBytes } },
  ];
  for (let binding = 1; binding <= 10; binding += 1) {
    if (binding % 2 === 1) {
      materialEntries.push({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } });
    } else {
      materialEntries.push({ binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } });
    }
  }
  const material = device.createBindGroupLayout({
    label: 'Terra viewer material bindings',
    entries: materialEntries,
  });
  const model = device.createBindGroupLayout({
    label: 'Terra viewer model transform bindings',
    entries: [{
      binding: 0,
      visibility: GPUShaderStage.VERTEX,
      buffer: { type: 'uniform', minBindingSize: sizes.modelUniformBytes },
    }],
  });
  const shadowMap = device.createBindGroupLayout({
    label: 'Terra viewer directional shadow map bindings',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
    ],
  });
  const directPipeline = device.createPipelineLayout({
    label: 'Terra viewer pipeline layout',
    bindGroupLayouts: [scene, material, model],
  });
  const shadowPipeline = device.createPipelineLayout({
    label: 'Terra viewer directional shadow pipeline layout',
    bindGroupLayouts: [scene, material, model, shadowMap],
  });
  return { scene, material, model, shadowMap, directPipeline, shadowPipeline };
}
