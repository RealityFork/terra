export interface ViewerCsmEligibilityInput {
  readonly resourcesReady: boolean;
  readonly shadowsEnabled: boolean;
  readonly animated: boolean;
  readonly hasSingularInstances: boolean;
  readonly skinned: boolean;
  readonly morphed: boolean;
  readonly ssao: boolean;
  readonly specularIbl: boolean;
  readonly cluster: boolean;
  readonly compact: boolean;
  readonly lod: boolean;
}

export function viewerCsmBlockReason(input: ViewerCsmEligibilityInput): string | undefined {
  if (!input.resourcesReady) return 'CSM resources are not ready.';
  if (!input.shadowsEnabled) return 'Enable the directional-shadow checkbox to use CSM.';
  if (input.animated) return 'animation is active';
  if (input.hasSingularInstances) return 'scene contains singular transforms skipped by the viewer';
  if (input.skinned) return 'GPU skinning is active';
  if (input.morphed) return 'GPU morphing is active';
  if (input.ssao) return 'SSAO is enabled';
  if (input.specularIbl) return 'specular IBL is enabled';
  if (input.cluster || input.compact) return 'Cluster/Workgroup compact drawing is active';
  if (input.lod) return 'attribute-aware LOD is active';
  return undefined;
}
