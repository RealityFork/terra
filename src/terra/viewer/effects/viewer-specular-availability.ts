export function isViewerSpecularIblAvailable(
  pipelinesReady: boolean,
  hasHdrEnvironment: boolean,
  hasSkinnedScene: boolean,
): boolean {
  return pipelinesReady && hasHdrEnvironment && !hasSkinnedScene;
}
