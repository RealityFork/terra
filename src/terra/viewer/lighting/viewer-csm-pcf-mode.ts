import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';

export interface TerraViewerCsmPcfSelection<T> {
  readonly requestedPattern: TerraDirectionalShadowPcfPattern;
  readonly activePattern: TerraDirectionalShadowPcfPattern;
  readonly pipeline: T | undefined;
  readonly fellBack: boolean;
}

/**
 * Selects a prepared CSM receiver pipeline without allowing an unavailable
 * experimental candidate to displace the caller's baseline.
 */
export function resolveTerraViewerCsmPcfSelection<T>(
  requestedPattern: TerraDirectionalShadowPcfPattern,
  box9Pipeline: T | undefined,
  cross5Pipeline: T | undefined,
): TerraViewerCsmPcfSelection<T> {
  if (requestedPattern === 'cross5' && cross5Pipeline !== undefined) {
    return { requestedPattern, activePattern: 'cross5', pipeline: cross5Pipeline, fellBack: false };
  }
  return {
    requestedPattern,
    activePattern: 'box9',
    pipeline: box9Pipeline,
    fellBack: requestedPattern === 'cross5',
  };
}
