export const VIEWER_BLOOM_RESIZE_RETRY_LIMIT = 1;

export function shouldRetryViewerBloomSetupAfterResize(
  attempt: number,
  sourceChanged: boolean,
  requestIsCurrent: boolean,
  enabled: boolean,
  deviceIsActive: boolean,
): boolean {
  return Number.isSafeInteger(attempt) &&
    attempt >= 0 &&
    attempt < VIEWER_BLOOM_RESIZE_RETRY_LIMIT &&
    sourceChanged &&
    requestIsCurrent &&
    enabled &&
    deviceIsActive;
}
