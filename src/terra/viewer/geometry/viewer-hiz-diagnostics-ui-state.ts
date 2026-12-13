import type { ViewerHiZGpuDiagnosticSample } from './viewer-hiz-gpu-diagnostics.ts';

export type ViewerHiZDiagnosticsAvailability = 'enabled' | 'disabled' | 'unsupported';

export interface ViewerHiZDiagnosticsCaptureToken {
  readonly generation: number;
  readonly captureId: number;
}

export interface ViewerHiZDiagnosticsUiSnapshot {
  readonly availability: ViewerHiZDiagnosticsAvailability;
  readonly generation: number;
  readonly unsupportedReason?: string;
  readonly pendingReadbacks: number;
  readonly droppedCaptures: number;
  readonly staleResults: number;
  readonly latestSample?: ViewerHiZGpuDiagnosticSample;
}

export type ViewerHiZDiagnosticsResultDisposition = 'accepted' | 'stale';

function requireCaptureId(captureId: number): void {
  if (!Number.isSafeInteger(captureId) || captureId <= 0) {
    throw new RangeError('captureId must be a positive safe integer');
  }
}

function validLodBreakdown(sample: ViewerHiZGpuDiagnosticSample): boolean {
  const levels = sample.lodLevels;
  if (levels === undefined) return true;
  if (!Array.isArray(levels) || levels.length < 1 || levels.length > 32) return false;
  let commands = 0;
  let visible = 0;
  let triangles = 0;
  let previousLevel = -1;
  for (const level of levels) {
    if (!level || !Number.isSafeInteger(level.levelIndex) || level.levelIndex <= previousLevel ||
        level.levelIndex < 0 || level.levelIndex > 31 ||
        !Number.isSafeInteger(level.commandCount) || level.commandCount <= 0 ||
        !Number.isSafeInteger(level.visibleCommandCount) || level.visibleCommandCount < 0 ||
        level.visibleCommandCount > level.commandCount ||
        !Number.isSafeInteger(level.culledCommandCount) || level.culledCommandCount < 0 ||
        level.visibleCommandCount + level.culledCommandCount !== level.commandCount ||
        !Number.isSafeInteger(level.submittedTriangleCount) || level.submittedTriangleCount < 0) return false;
    previousLevel = level.levelIndex;
    commands += level.commandCount;
    visible += level.visibleCommandCount;
    triangles += level.submittedTriangleCount;
    if (!Number.isSafeInteger(commands) || !Number.isSafeInteger(visible) || !Number.isSafeInteger(triangles)) return false;
  }
  return commands === sample.clusterCount &&
    visible === sample.visibleClusterCount &&
    triangles === sample.submittedTriangleCount;
}

/**
 * Pure presentation state for asynchronous Hi-Z diagnostics. A generation
 * invalidates samples from an earlier scene/device/configuration, and capture
 * IDs prevent slower older readbacks from replacing newer results.
 */
export class ViewerHiZDiagnosticsUiState {
  private currentGeneration = 1;
  private availability: ViewerHiZDiagnosticsAvailability = 'enabled';
  private unsupportedReason: string | undefined;
  private readonly pending = new Set<number>();
  private latest: ViewerHiZGpuDiagnosticSample | undefined;
  private dropped = 0;
  private stale = 0;

  get generation(): number {
    return this.currentGeneration;
  }

  setAvailability(supported: boolean, reason?: string): void {
    const cleanReason = reason?.trim();
    if (!supported && !cleanReason) throw new TypeError('unsupported diagnostics require a reason');
    this.invalidateGeneration();
    if (supported) {
      this.availability = 'enabled';
      this.unsupportedReason = undefined;
    } else {
      this.availability = 'unsupported';
      this.unsupportedReason = cleanReason;
    }
  }

  setEnabled(enabled: boolean): void {
    this.invalidateGeneration();
    if (this.availability === 'unsupported') return;
    this.availability = enabled ? 'enabled' : 'disabled';
  }

  /** Start a new scene/device/config generation and invalidate old readbacks. */
  resetGeneration(): number {
    this.invalidateGeneration();
    return this.currentGeneration;
  }

  beginCapture(captureId: number): ViewerHiZDiagnosticsCaptureToken | undefined {
    requireCaptureId(captureId);
    if (this.availability !== 'enabled') return undefined;
    if (this.pending.has(captureId)) throw new Error('captureId is already pending in this generation');
    this.pending.add(captureId);
    return Object.freeze({ generation: this.currentGeneration, captureId });
  }

  /** Record a readback-ring busy skip; no readback is pending for that frame. */
  recordDroppedCapture(generation = this.currentGeneration): boolean {
    if (generation !== this.currentGeneration) {
      this.stale += 1;
      return false;
    }
    if (this.availability !== 'enabled') return false;
    this.dropped += 1;
    return true;
  }

  acceptResult(
    token: ViewerHiZDiagnosticsCaptureToken,
    sample: ViewerHiZGpuDiagnosticSample,
  ): ViewerHiZDiagnosticsResultDisposition {
    if (!token || typeof token !== 'object' || !sample || typeof sample !== 'object') {
      throw new TypeError('capture token and sample are required');
    }
    if (token.generation !== this.currentGeneration || this.availability !== 'enabled') {
      this.stale += 1;
      return 'stale';
    }
    if (!this.pending.has(token.captureId)) {
      this.stale += 1;
      return 'stale';
    }
    this.pending.delete(token.captureId);
    if (sample.captureId !== token.captureId || sample.clusterCount <= 0 ||
        sample.visibleClusterCount < 0 || sample.culledClusterCount < 0 ||
        sample.visibleClusterCount + sample.culledClusterCount !== sample.clusterCount ||
        !Number.isSafeInteger(sample.submittedTriangleCount) || sample.submittedTriangleCount < 0 ||
        !validLodBreakdown(sample) ||
        !Number.isFinite(sample.readbackMs) || sample.readbackMs < 0) {
      this.stale += 1;
      return 'stale';
    }
    if (this.latest && sample.captureId <= this.latest.captureId) {
      this.stale += 1;
      return 'stale';
    }
    this.latest = Object.freeze({
      ...sample,
      ...(sample.lodLevels === undefined
        ? {}
        : { lodLevels: Object.freeze(sample.lodLevels.map(level => Object.freeze({ ...level }))) }),
    });
    return 'accepted';
  }

  rejectResult(token: ViewerHiZDiagnosticsCaptureToken): boolean {
    if (token.generation !== this.currentGeneration || !this.pending.delete(token.captureId)) {
      this.stale += 1;
      return false;
    }
    return true;
  }

  snapshot(): ViewerHiZDiagnosticsUiSnapshot {
    return Object.freeze({
      availability: this.availability,
      generation: this.currentGeneration,
      ...(this.unsupportedReason === undefined ? {} : { unsupportedReason: this.unsupportedReason }),
      pendingReadbacks: this.pending.size,
      droppedCaptures: this.dropped,
      staleResults: this.stale,
      ...(this.latest === undefined ? {} : { latestSample: this.latest }),
    });
  }

  format(): string {
    const snapshot = this.snapshot();
    const counts = `pending ${snapshot.pendingReadbacks}, dropped ${snapshot.droppedCaptures}, stale ${snapshot.staleResults}`;
    if (snapshot.availability === 'unsupported') {
      return `Hi-Z diagnostics unsupported: ${snapshot.unsupportedReason}. ${counts}.`;
    }
    if (snapshot.availability === 'disabled') {
      return `Hi-Z diagnostics disabled. ${counts}.`;
    }
    const latest = snapshot.latestSample;
    if (!latest) {
      return snapshot.pendingReadbacks > 0
        ? `Hi-Z diagnostics awaiting asynchronous indirect-argument readback. ${counts}. These counts are not measurements of completed pixels.`
        : `Hi-Z diagnostics ready; no completed indirect-argument sample yet. ${counts}.`;
    }
    const lodSummary = latest.lodLevels?.map(level =>
      `L${level.levelIndex}: ${level.submittedTriangleCount} triangles, ${level.visibleCommandCount}/${level.commandCount} commands visible`,
    ).join('; ');
    return [
      `Hi-Z indirect arguments: ${latest.visibleClusterCount} visible clusters, ${latest.culledClusterCount} culled clusters, ${latest.submittedTriangleCount} submitted triangles.`,
      ...(lodSummary ? [`Selected LOD breakdown: ${lodSummary}.`] : []),
      `Readback wait/map ${latest.readbackMs.toFixed(2)} ms; ${counts}.`,
      'Counts come from indirect draw arguments, not rasterized pixel results.',
    ].join(' ');
  }

  private invalidateGeneration(): void {
    this.currentGeneration += 1;
    this.pending.clear();
    this.latest = undefined;
    this.dropped = 0;
    this.stale = 0;
  }
}
