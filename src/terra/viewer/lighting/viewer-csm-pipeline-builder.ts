import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';
import { createTerraViewerCsmPcfBlendShader } from './viewer-csm-filter-shader.ts';

export const TERRA_VIEWER_CSM_PIPELINE_VARIANTS = [
  'opaque',
  'mirrored',
  'doubleSided',
  'mirroredDoubleSided',
] as const;

export type TerraViewerCsmPipelineVariant = typeof TERRA_VIEWER_CSM_PIPELINE_VARIANTS[number];

export interface TerraViewerCsmPipelineGroup<TPipeline> {
  readonly pattern: TerraDirectionalShadowPcfPattern;
  /** Exact Float32 overlap constant compiled into shaderSource and every pipeline. */
  readonly overlapFraction: number;
  readonly shaderSource: string;
  /** Published only when all material/sidedness variants have completed successfully. */
  readonly pipelines: Readonly<Record<TerraViewerCsmPipelineVariant, TPipeline>>;
}

/**
 * Builds one atomic receiver pipeline group for a filter pattern and overlap
 * fraction. Pipeline creation is started for all four viewer variants, but a
 * group is returned only if every variant succeeds. A rejected candidate does
 * not replace caller-owned hard-split groups.
 */
export async function createTerraViewerCsmPipelineGroup<TPipeline>(
  pattern: TerraDirectionalShadowPcfPattern,
  overlapFraction: number,
  createVariant: (
    shaderSource: string,
    variant: TerraViewerCsmPipelineVariant,
  ) => Promise<TPipeline>,
): Promise<TerraViewerCsmPipelineGroup<TPipeline>> {
  const packedFraction = Math.fround(overlapFraction);
  const shaderSource = createTerraViewerCsmPcfBlendShader(pattern, packedFraction);
  const settled = await Promise.allSettled(
    TERRA_VIEWER_CSM_PIPELINE_VARIANTS.map(variant =>
      Promise.resolve().then(() => createVariant(shaderSource, variant)),
    ),
  );
  const failure = settled.find(result => result.status === 'rejected');
  if (failure?.status === 'rejected') throw failure.reason;

  const pipelines = {} as Record<TerraViewerCsmPipelineVariant, TPipeline>;
  for (let index = 0; index < TERRA_VIEWER_CSM_PIPELINE_VARIANTS.length; index += 1) {
    const result = settled[index]!;
    if (result.status !== 'fulfilled') {
      throw new Error('CSM pipeline group did not finish every variant');
    }
    pipelines[TERRA_VIEWER_CSM_PIPELINE_VARIANTS[index]!] = result.value;
  }
  return {
    pattern,
    overlapFraction: packedFraction,
    shaderSource,
    pipelines: Object.freeze(pipelines),
  };
}
