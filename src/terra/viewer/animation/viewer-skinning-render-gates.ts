/**
 * Mode predicates shared by viewer setup and frame encoding so skinned
 * geometry cannot fall back to source buffers in source-only draw paths.
 */
export function canPrepareViewerClusterScene(hasSkinnedScene: boolean): boolean {
  return !hasSkinnedScene;
}

export function shouldEncodeViewerClusterDraw(
  hasSkinnedScene: boolean,
  enabled: boolean,
  resourcesAvailable: boolean,
): boolean {
  return !hasSkinnedScene && enabled && resourcesAvailable;
}

export function shouldEncodeViewerCompactDraw(
  hasSkinnedScene: boolean,
  enabled: boolean,
  resourcesAvailable: boolean,
): boolean {
  return !hasSkinnedScene && enabled && resourcesAvailable;
}
