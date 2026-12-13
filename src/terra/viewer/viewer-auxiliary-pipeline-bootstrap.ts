import type { ViewerFourPipelines, ViewerMainPipelineFactory } from './viewer-main-pipeline-bootstrap.ts';

export type ViewerSsaoPipelineVariants = readonly [
  GPURenderPipeline, GPURenderPipeline, GPURenderPipeline, GPURenderPipeline,
  GPURenderPipeline, GPURenderPipeline, GPURenderPipeline, GPURenderPipeline,
];
export interface ViewerAuxiliaryPipelineBootstrapInput {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly createPipeline: ViewerMainPipelineFactory['createPipeline'];
  isCurrent(): boolean;
  setSsao(pipelines: ViewerSsaoPipelineVariants | undefined, error?: unknown): void;
  setTransparent(pipelines: ViewerFourPipelines): void;
  setSkinning(pipelines: ViewerFourPipelines | undefined, error?: unknown): void;
  setSkinningPnt(pipelines: ViewerFourPipelines | undefined, error?: unknown): void;
}

/** Build required transparency and independent optional SSAO/skinning variants. */
export async function bootstrapViewerAuxiliaryPipelines(input: ViewerAuxiliaryPipelineBootstrapInput): Promise<boolean> {
  const { device, format, createPipeline: create } = input;
  try {
    const variants: GPURenderPipeline[] = [];
    for (const shadowed of [false, true]) {
      for (const [doubleSided, mirrored] of [[false, false], [false, true], [true, false], [true, true]] as const) {
        variants.push(await create(device, format, doubleSided, mirrored, false, shadowed, true));
        if (!input.isCurrent()) return false;
      }
    }
    input.setSsao(variants as unknown as ViewerSsaoPipelineVariants);
  } catch (error) {
    if (!input.isCurrent()) return false;
    input.setSsao(undefined, error);
  }
  try {
    const transparent: GPURenderPipeline[] = [];
    for (const [doubleSided, mirrored] of [[false, false], [false, true], [true, false], [true, true]] as const) {
      transparent.push(await create(device, format, doubleSided, mirrored, true));
      if (!input.isCurrent()) return false;
    }
    input.setTransparent(transparent as unknown as ViewerFourPipelines);
  } catch (error) {
    if (!input.isCurrent()) return false;
    throw error;
  }
  try {
    const variants = await Promise.all([
      create(device, format, false, false, false, false, false, false, true),
      create(device, format, false, true, false, false, false, false, true),
      create(device, format, true, false, false, false, false, false, true),
      create(device, format, true, true, false, false, false, false, true),
    ]);
    if (!input.isCurrent()) return false;
    input.setSkinning(variants as ViewerFourPipelines);
  } catch (error) {
    if (!input.isCurrent()) return false;
    input.setSkinning(undefined, error);
  }
  try {
    const variants = await Promise.all([
      create(device, format, false, false, false, false, false, false, true, false, 'box9', true),
      create(device, format, false, true, false, false, false, false, true, false, 'box9', true),
      create(device, format, true, false, false, false, false, false, true, false, 'box9', true),
      create(device, format, true, true, false, false, false, false, true, false, 'box9', true),
    ]);
    if (!input.isCurrent()) return false;
    input.setSkinningPnt(variants as ViewerFourPipelines);
  } catch (error) {
    if (!input.isCurrent()) return false;
    input.setSkinningPnt(undefined, error);
  }
  return true;
}
