import type { createViewerPipelineFactory, ViewerPbrUv1PipelineVariants, ViewerNormalOcclusionPipelineVariants } from './viewer-pipeline-factory.ts';

export type ViewerMainPipelineFactory = ReturnType<typeof createViewerPipelineFactory>;
export type ViewerFourPipelines = readonly [GPURenderPipeline, GPURenderPipeline, GPURenderPipeline, GPURenderPipeline];
export interface ViewerSpecularPipelineSet {
  readonly opaque: GPURenderPipeline; readonly mirrored: GPURenderPipeline;
  readonly doubleSided: GPURenderPipeline; readonly mirroredDoubleSided: GPURenderPipeline;
  readonly transparent: GPURenderPipeline; readonly mirroredTransparent: GPURenderPipeline;
  readonly doubleSidedTransparent: GPURenderPipeline; readonly mirroredDoubleSidedTransparent: GPURenderPipeline;
}
export interface ViewerMainPipelineBootstrapInput {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly factory: ViewerMainPipelineFactory;
  readonly specularAvailable: boolean;
  isCurrent(): boolean;
  setBase(pipelines: ViewerFourPipelines): void;
  setPbrUv1(pipelines: ViewerPbrUv1PipelineVariants | undefined, error?: unknown): void;
  setNormalOcclusion(pipelines: ViewerNormalOcclusionPipelineVariants | undefined, error?: unknown): void;
  setSpecular(pipelines: ViewerSpecularPipelineSet | undefined, error?: unknown): void;
  setDirectionalShadow(pipelines: ViewerFourPipelines | undefined, error?: unknown): void;
}

/** Initializes required direct pipelines and independent optional paths without publishing stale candidates. */
export async function bootstrapViewerMainPipelines(input: ViewerMainPipelineBootstrapInput): Promise<boolean> {
  const { device, format, factory } = input;
  const create = factory.createPipeline;
  const base: ViewerFourPipelines = [
    await create(device, format, false, false),
    await create(device, format, false, true),
    await create(device, format, true, false),
    await create(device, format, true, true),
  ];
  if (!input.isCurrent()) return false;
  input.setBase(base);
  try {
    const variants = await factory.createViewerPbrUv1PipelineVariants(device);
    if (!input.isCurrent()) return false;
    input.setPbrUv1(variants);
  } catch (error) {
    if (!input.isCurrent()) return false;
    input.setPbrUv1(undefined, error);
  }
  try {
    const variants = await factory.createViewerNormalOcclusionPipelineVariants(device);
    if (!input.isCurrent()) return false;
    input.setNormalOcclusion(variants);
  } catch (error) {
    if (!input.isCurrent()) return false;
    input.setNormalOcclusion(undefined, error);
  }
  if (input.specularAvailable) {
    try {
      const [opaque, mirrored, doubleSided, mirroredDoubleSided,
        transparent, mirroredTransparent, doubleSidedTransparent, mirroredDoubleSidedTransparent] = await Promise.all([
        create(device, format, false, false, false, false, false, true),
        create(device, format, false, true, false, false, false, true),
        create(device, format, true, false, false, false, false, true),
        create(device, format, true, true, false, false, false, true),
        create(device, format, false, false, true, false, false, true),
        create(device, format, false, true, true, false, false, true),
        create(device, format, true, false, true, false, false, true),
        create(device, format, true, true, true, false, false, true),
      ]);
      if (!input.isCurrent()) return false;
      input.setSpecular({ opaque: opaque!, mirrored: mirrored!, doubleSided: doubleSided!, mirroredDoubleSided: mirroredDoubleSided!,
        transparent: transparent!, mirroredTransparent: mirroredTransparent!, doubleSidedTransparent: doubleSidedTransparent!,
        mirroredDoubleSidedTransparent: mirroredDoubleSidedTransparent! });
    } catch (error) {
      if (!input.isCurrent()) return false;
      input.setSpecular(undefined, error);
    }
  }
  try {
    const shadow: ViewerFourPipelines = [
      await create(device, format, false, false, false, true),
      await create(device, format, false, true, false, true),
      await create(device, format, true, false, false, true),
      await create(device, format, true, true, false, true),
    ];
    if (!input.isCurrent()) return false;
    input.setDirectionalShadow(shadow);
  } catch (error) {
    if (!input.isCurrent()) return false;
    input.setDirectionalShadow(undefined, error);
  }
  return true;
}
