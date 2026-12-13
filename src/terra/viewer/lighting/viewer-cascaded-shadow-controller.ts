/**
 * Viewer-facing orchestration seam for a perspective-camera CSM prototype.
 *
 * The caller packs one bounded world-space float32x3 triangle list once, with
 * supported static OPAQUE casters. Transforms, index expansion, mesh filtering,
 * dynamic/skinned casters and BLEND are caller-owned. An optional synchronous
 * extra-caster callback can encode supported alpha-tested MASK draws into the
 * same per-cascade depth passes. Per frame, this controller computes splits/fits
 * and submits depth passes from those inputs.
 *
 * Reconfigure/resize builds a candidate map set while retaining the old one,
 * then waits for prior submitted queue work before swapping. Resize preserves
 * the latest requested non-size fields while requests are pending. One candidate
 * is allocated at a time; active plus candidate logical depth storage is therefore
 * at most 256 MiB under the GPU helper's 128 MiB per-set cap (excluding driver
 * overhead). submitFrame synchronously records and submits receiver/frame work
 * after its depth submission, so reconfigure fences cover both. Do not retain
 * the plan's GPU handles for later encoding.
 * Optional overlapFraction widens neighboring receiver slices so both maps cover
 * the blend band's full depth interval; 0 preserves the exact hard-split fits.
 * Optional frame casterBounds are applied after receiver-slice fitting. Omitted
 * or rejected bounds keep those receiver fits plus lightDepthPadding; they do not
 * discover off-camera casters or guarantee caster coverage.
 * This is not wired to the viewer and makes no performance claim.
 */
import {
  type CascadedShadowFit,
  type CascadedShadowSplitRange,
  type CascadedShadowSplits,
  type PerspectiveShadowCamera,
  type CascadedShadowVec3,
} from '../../lighting/shadows/cascaded-shadow.ts';
import { fitCascadedShadowBlendMaps } from '../../lighting/shadows/cascaded-shadow-blend-fit.ts';
import {
  createCascadedDirectionalShadowMaps,
  estimateCascadedShadowGpuBytes,
  validateCascadedShadowGpuOptions,
  type CascadedShadowExtraCasterEncoder,
  type CascadedShadowGpuMapSet,
  type CascadedShadowGpuOptions,
} from '../../lighting/shadows/cascaded-shadow-gpu.ts';
import {
  expandCascadeForCasterAabbs,
  type CascadedShadowWorldAabb,
} from '../../lighting/shadows/cascaded-shadow-caster-expansion.ts';

export const VIEWER_CSM_MAX_PACKED_CASTER_COUNT = 8192;
export const VIEWER_CSM_MAX_PACKED_CASTER_VERTICES = 1_000_000;
export const VIEWER_CSM_MAX_PACKED_CASTER_BYTES = VIEWER_CSM_MAX_PACKED_CASTER_VERTICES * 12;

export type ViewerCsmStatus = 'ready' | 'reconfiguring' | 'retained-old' | 'device-lost' | 'disposed';

export interface ViewerCsmConfig extends CascadedShadowGpuOptions {
  /** 0 selects uniform, 1 logarithmic, and intermediate values blend both. */
  readonly logarithmicBlend: number;
  /** Depth padding extends maps in both light-ray directions; it must fit needed off-camera casters. */
  readonly lightDepthPadding: number;
  /** Full blend-band width as a fraction of the smaller adjacent cascade span; defaults to the hard-split baseline (0). */
  readonly overlapFraction?: number;
}

export interface ViewerCsmCasterBatch {
  /** Caller-packed world-space float32x3 triangle list, already filtered to supported static OPAQUE casters. */
  readonly positions: GPUBuffer;
  readonly vertexCount: number;
  readonly casterCount: number;
}

export interface ViewerCsmFramePlan {
  readonly config: ViewerCsmConfig;
  readonly splits: CascadedShadowSplits;
  readonly farDepths: readonly number[];
  /** Hard routing intervals; farDepths remain their exact upper boundaries. */
  readonly ranges: readonly CascadedShadowSplitRange[];
  /** Receiver slices fitted to cover the optional overlap bands before caster-bound expansion. */
  readonly receiverRanges: readonly CascadedShadowSplitRange[];
  readonly blendHalfWidths: readonly number[];
  readonly fits: readonly CascadedShadowFit[];
  readonly receiverBindGroup: GPUBindGroup;
  readonly receiverBindGroupLayout: GPUBindGroupLayout;
  readonly casterCount: number;
  readonly casterBoundsStatus: 'not-requested' | 'applied' | 'baseline-fallback';
  /** Present when malformed/over-limit bounds caused the controller to keep unexpanded baseline fits. */
  readonly casterBoundsFallbackReason?: string;
}

export interface ViewerCsmGpuResourceFactory {
  (device: GPUDevice, options: CascadedShadowGpuOptions): Promise<CascadedShadowGpuMapSet>;
}

export interface ViewerCsmControllerOptions {
  readonly resourceFactory?: ViewerCsmGpuResourceFactory;
}

/**
 * Caller-owned one-encoder CSM recording lease. Encode PNT deformation first,
 * record depth cascades, then receiver/color work into the same encoder, submit,
 * and commit. On any partial failure discard the encoder before cancel().
 * The lease holds the active map set against reconfigure/dispose until closed.
 */
export interface ViewerCsmFrameRecording {
  readonly plan: ViewerCsmFramePlan;
  encodeDepth(
    encoder: GPUCommandEncoder,
    encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder,
  ): void;
  encodeReceiver(
    encoder: GPUCommandEncoder,
    encodeReceiver: (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan) => void,
  ): void;
  commit(): void;
  cancel(): void;
}

export interface ViewerCsmController {
  readonly enabled: boolean;
  readonly status: ViewerCsmStatus;
  readonly error: unknown;
  readonly config: ViewerCsmConfig;
  readonly mapBytes: number;
  /** Current explicit receiver layout; invalid after successful reconfigure/dispose. */
  readonly receiverBindGroupLayout: GPUBindGroupLayout | undefined;
  /** Exact light-matrix layout for extra depth casters; invalid after successful reconfigure/dispose. */
  readonly casterMatrixBindGroupLayout: GPUBindGroupLayout | undefined;
  setEnabled(enabled: boolean): void;
  /** Transactionally swaps dimensions/count/settings after the candidate maps are ready. */
  reconfigure(config: ViewerCsmConfig): Promise<boolean>;
  /** Transactionally resizes maps while retaining the previous map set on failure. */
  resize(width: number, height: number): Promise<boolean>;
  /**
   * Builds a one-encoder recording lease. Unlike submitFrame, this does not
   * create or submit encoders; caller records deformation, this controller's
   * cascade depth passes, and receiver/color work, then submits exactly once.
   */
  beginFrameRecording(
    camera: PerspectiveShadowCamera,
    lightDirection: CascadedShadowVec3,
    casters: ViewerCsmCasterBatch,
    casterBounds?: readonly CascadedShadowWorldAabb[],
  ): ViewerCsmFrameRecording | undefined;
  /**
   * Computes hard routing splits, fits receiver slices (including optional
   * overlap bands), then optionally expands those fits using bounded world-space
   * caster AABBs. It submits the depth-only command buffer, calls encodeReceiver
   * synchronously with those exact same fits, then submits receiver/frame work.
   * Optional encodeAdditionalCasters runs in each existing cascade depth pass
   * after the baseline OPAQUE draw, with that pass's matrix bind group. If it
   * fails, the depth map set rejects the command buffer; this method records the
   * error and returns undefined without receiver submission. If caster expansion
   * rejects malformed/over-limit input, the frame keeps the pre-caster receiver
   * fits and reports baseline-fallback. Overlap coverage is preserved; off-camera
   * caster coverage is not guaranteed. Omitting bounds preserves receiver fits.
   * Callbacks must be synchronous and must not retain pass/plan GPU handles.
   * Returns undefined while disabled, lost, fenced, or when depth encoding fails.
   */
  submitFrame(
    camera: PerspectiveShadowCamera,
    lightDirection: CascadedShadowVec3,
    casters: ViewerCsmCasterBatch,
    encodeReceiver: (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan) => void,
    casterBounds?: readonly CascadedShadowWorldAabb[],
    encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder,
  ): ViewerCsmFramePlan | undefined;
  dispose(): void;
}

function gpuOptions(config: ViewerCsmConfig): CascadedShadowGpuOptions {
  return {
    width: config.width,
    height: config.height,
    cascadeCount: config.cascadeCount,
    depthBias: config.depthBias,
    depthBiasSlopeScale: config.depthBiasSlopeScale,
    maxDepthBytes: config.maxDepthBytes,
  };
}

function validateConfig(config: ViewerCsmConfig, device: GPUDevice): void {
  validateCascadedShadowGpuOptions(gpuOptions(config), device.limits);
  if (!Number.isFinite(config.logarithmicBlend) || config.logarithmicBlend < 0 || config.logarithmicBlend > 1) {
    throw new RangeError('logarithmicBlend must be in [0, 1]');
  }
  if (!Number.isFinite(config.lightDepthPadding) || config.lightDepthPadding < 0) {
    throw new RangeError('lightDepthPadding must be finite and non-negative');
  }
  const overlapFraction = config.overlapFraction ?? 0;
  const packedOverlapFraction = Math.fround(overlapFraction);
  if (!Number.isFinite(overlapFraction) || !Number.isFinite(packedOverlapFraction) ||
      packedOverlapFraction < 0 || packedOverlapFraction > 0.5) {
    throw new RangeError('overlapFraction must be in [0, 0.5]');
  }
}

function normalizeConfig(config: ViewerCsmConfig): ViewerCsmConfig {
  return { ...config, overlapFraction: Math.fround(config.overlapFraction ?? 0) };
}

function sameGpuOptions(a: ViewerCsmConfig, b: ViewerCsmConfig): boolean {
  return a.width === b.width && a.height === b.height && a.cascadeCount === b.cascadeCount &&
    (a.depthBias ?? 0) === (b.depthBias ?? 0) &&
    (a.depthBiasSlopeScale ?? 0) === (b.depthBiasSlopeScale ?? 0) &&
    (a.maxDepthBytes ?? 0) === (b.maxDepthBytes ?? 0);
}

function validateCasterBatch(casters: ViewerCsmCasterBatch): void {
  if (!Number.isSafeInteger(casters.casterCount) || casters.casterCount < 0 ||
      casters.casterCount > VIEWER_CSM_MAX_PACKED_CASTER_COUNT) {
    throw new RangeError('casterCount exceeds the bounded packed-scene input limit');
  }
  if (!Number.isSafeInteger(casters.vertexCount) || casters.vertexCount < 0 ||
      casters.vertexCount > VIEWER_CSM_MAX_PACKED_CASTER_VERTICES || casters.vertexCount % 3 !== 0) {
    throw new RangeError('vertexCount must be a bounded float32x3 triangle-list count');
  }
  if (casters.positions.size > VIEWER_CSM_MAX_PACKED_CASTER_BYTES) {
    throw new RangeError('packed caster GPUBuffer exceeds the 12,000,000-byte input limit');
  }
  if (typeof GPUBufferUsage !== 'undefined' && (casters.positions.usage & GPUBufferUsage.VERTEX) === 0) {
    throw new RangeError('packed caster GPUBuffer must include VERTEX usage');
  }
  if (casters.vertexCount * 12 > casters.positions.size) {
    throw new RangeError('vertexCount exceeds the packed caster GPUBuffer byte size');
  }
  if ((casters.casterCount === 0) !== (casters.vertexCount === 0)) {
    throw new RangeError('empty casterCount and vertexCount must agree');
  }
}

class ViewerCsmControllerImpl implements ViewerCsmController {
  private currentConfig: ViewerCsmConfig;
  private requestedConfig: ViewerCsmConfig;
  private maps: CascadedShadowGpuMapSet | undefined;
  private currentlyEnabled = false;
  private permanentlyDisposed = false;
  private deviceLost = false;
  private commitFence = false;
  private frameSubmissionInProgress = false;
  private deferredMapRelease = false;
  private recordingReleased: Promise<void> | undefined;
  private resolveRecordingReleased: (() => void) | undefined;
  private hasSubmittedRecordedFrame = false;
  private statusValue: ViewerCsmStatus = 'ready';
  private failure: unknown;
  private frameFailure: unknown;
  private generation = 0;
  private serial: Promise<void> = Promise.resolve();

  constructor(
    private readonly device: GPUDevice,
    initialConfig: ViewerCsmConfig,
    initialMaps: CascadedShadowGpuMapSet,
    private readonly resourceFactory: ViewerCsmGpuResourceFactory,
  ) {
    this.currentConfig = normalizeConfig(initialConfig);
    this.requestedConfig = normalizeConfig(initialConfig);
    this.maps = initialMaps;
  }

  get enabled(): boolean { return this.currentlyEnabled; }
  get status(): ViewerCsmStatus { return this.statusValue; }
  get error(): unknown { return this.frameFailure ?? this.failure; }
  get config(): ViewerCsmConfig { return { ...this.currentConfig }; }
  get receiverBindGroupLayout(): GPUBindGroupLayout | undefined { return this.maps?.receiverBindGroupLayout; }
  get casterMatrixBindGroupLayout(): GPUBindGroupLayout | undefined { return this.maps?.casterMatrixBindGroupLayout; }
  get mapBytes(): number {
    if (!this.maps) return 0;
    return estimateCascadedShadowGpuBytes(gpuOptions(this.currentConfig)).depthBytes;
  }

  setEnabled(enabled: boolean): void {
    this.assertNotDisposed();
    if (this.deviceLost) return;
    this.currentlyEnabled = enabled;
  }

  resize(width: number, height: number): Promise<boolean> {
    return this.reconfigure({ ...this.requestedConfig, width, height });
  }

  beginFrameRecording(
    camera: PerspectiveShadowCamera,
    lightDirection: CascadedShadowVec3,
    casters: ViewerCsmCasterBatch,
    casterBounds?: readonly CascadedShadowWorldAabb[],
  ): ViewerCsmFrameRecording | undefined {
    this.assertNotDisposed();
    if (!this.currentlyEnabled || this.deviceLost || this.commitFence || this.frameSubmissionInProgress || !this.maps) return undefined;
    const maps = this.maps;
    if (typeof maps.encodeCasters !== 'function') {
      throw new Error('active CSM map set does not support caller-owned encoder recording');
    }
    validateCasterBatch(casters);
    this.frameFailure = undefined;

    const blendFits = fitCascadedShadowBlendMaps(camera, lightDirection, {
      nearDistance: camera.nearDistance,
      farDistance: camera.farDistance,
      cascadeCount: this.currentConfig.cascadeCount,
      logarithmicBlend: this.currentConfig.logarithmicBlend,
      width: this.currentConfig.width,
      height: this.currentConfig.height,
      lightDepthPadding: this.currentConfig.lightDepthPadding,
      overlapFraction: this.currentConfig.overlapFraction ?? 0,
    });
    const { splits, receiverRanges, halfWidths: blendHalfWidths } = blendFits;
    const receiverFits = blendFits.fits;
    let fits = receiverFits;
    let casterBoundsStatus: ViewerCsmFramePlan['casterBoundsStatus'] = 'not-requested';
    let casterBoundsFallbackReason: string | undefined;
    if (casterBounds !== undefined) {
      try {
        fits = receiverFits.map(fit => expandCascadeForCasterAabbs(fit, casterBounds).fit);
        casterBoundsStatus = 'applied';
      } catch (error) {
        fits = receiverFits;
        casterBoundsStatus = 'baseline-fallback';
        casterBoundsFallbackReason = error instanceof Error ? error.message : String(error);
      }
    }
    const plan: ViewerCsmFramePlan = Object.freeze({
      config: { ...this.currentConfig },
      splits,
      farDepths: splits.boundaries.slice(1),
      ranges: splits.ranges,
      receiverRanges,
      blendHalfWidths,
      fits,
      receiverBindGroup: maps.receiverBindGroup,
      receiverBindGroupLayout: maps.receiverBindGroupLayout,
      casterCount: casters.casterCount,
      casterBoundsStatus,
      ...(casterBoundsFallbackReason === undefined ? {} : { casterBoundsFallbackReason }),
    });
    const cascadeCasters = fits.map(() => ({ positions: casters.positions, vertexCount: casters.vertexCount }));
    const matrices = fits.map(fit => fit.lightViewProjection);
    this.frameSubmissionInProgress = true;
    this.recordingReleased = new Promise<void>(resolve => { this.resolveRecordingReleased = resolve; });

    let encoderIdentity: GPUCommandEncoder | undefined;
    let depthRecorded = false;
    let receiverRecorded = false;
    let failed = false;
    let closed = false;
    const release = (): void => {
      if (closed) return;
      closed = true;
      this.frameSubmissionInProgress = false;
      const resolve = this.resolveRecordingReleased;
      this.resolveRecordingReleased = undefined;
      this.recordingReleased = undefined;
      resolve?.();
      if (this.deferredMapRelease) {
        this.deferredMapRelease = false;
        const maps = this.maps;
        this.maps = undefined;
        this.releaseMapsAfterSubmittedWork(maps);
      }
    };
    const ensureOpen = (encoder: GPUCommandEncoder): void => {
      this.assertNotDisposed();
      if (this.deviceLost) throw new Error('GPU device was lost during CSM frame recording');
      if (closed || failed || !this.frameSubmissionInProgress) throw new Error('CSM frame recording is closed or failed');
      if (!encoder || typeof encoder !== 'object') throw new TypeError('caller-owned command encoder is required');
      if (encoderIdentity && encoderIdentity !== encoder) throw new Error('CSM recording roles must use one command encoder');
      encoderIdentity = encoder;
    };
    return Object.freeze({
      plan,
      encodeDepth: (encoder: GPUCommandEncoder, encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder): void => {
        ensureOpen(encoder);
        if (depthRecorded) throw new Error('CSM depth cascades were already recorded');
        try {
          maps.encodeCasters!(encoder, cascadeCasters, matrices, encodeAdditionalCasters);
          depthRecorded = true;
        } catch (error) {
          failed = true;
          this.frameFailure = error;
          throw error;
        }
      },
      encodeReceiver: (
        encoder: GPUCommandEncoder,
        encodeReceiver: (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan) => void,
      ): void => {
        ensureOpen(encoder);
        if (!depthRecorded) throw new Error('record CSM depth cascades before receiver/color work');
        if (receiverRecorded) throw new Error('CSM receiver/color work was already recorded');
        if (typeof encodeReceiver !== 'function') throw new TypeError('receiver encoder callback is required');
        try {
          const result: unknown = encodeReceiver(encoder, plan);
          if (result !== undefined && result !== null &&
              (typeof result === 'object' || typeof result === 'function') &&
              typeof (result as { then?: unknown }).then === 'function') {
            throw new TypeError('CSM receiver callback must finish synchronously in the shared encoder');
          }
          receiverRecorded = true;
        } catch (error) {
          failed = true;
          this.frameFailure = error;
          throw error;
        }
      },
      commit: (): void => {
        this.assertNotDisposed();
        if (this.deviceLost) throw new Error('GPU device was lost during CSM frame recording');
        if (closed || failed || !depthRecorded || !receiverRecorded) {
          throw new Error('CSM commit requires successful depth and receiver/color recording');
        }
        this.hasSubmittedRecordedFrame = true;
        release();
        this.frameFailure = undefined;
      },
      cancel: (): void => {
        release();
      },
    });
  }

  reconfigure(nextConfig: ViewerCsmConfig): Promise<boolean> {
    this.assertNotDisposed();
    if (this.deviceLost) return Promise.resolve(false);
    validateConfig(nextConfig, this.device);
    const snapshot = normalizeConfig(nextConfig);
    this.requestedConfig = { ...snapshot };
    const token = ++this.generation;
    this.statusValue = 'reconfiguring';
    this.failure = undefined;

    const operation = this.serial.then(
      () => this.performReconfigure(token, snapshot),
      () => this.performReconfigure(token, snapshot),
    );
    this.serial = operation.then(() => undefined, () => undefined);
    return operation;
  }

  submitFrame(
    camera: PerspectiveShadowCamera,
    lightDirection: CascadedShadowVec3,
    casters: ViewerCsmCasterBatch,
    encodeReceiver: (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan) => void,
    casterBounds?: readonly CascadedShadowWorldAabb[],
    encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder,
  ): ViewerCsmFramePlan | undefined {
    this.assertNotDisposed();
    if (!this.currentlyEnabled || this.deviceLost || this.commitFence || this.frameSubmissionInProgress || !this.maps) return undefined;
    validateCasterBatch(casters);
    this.frameFailure = undefined;
    if (encodeAdditionalCasters !== undefined && typeof encodeAdditionalCasters !== 'function') {
      throw new TypeError('encodeAdditionalCasters must be a synchronous function');
    }

    const blendFits = fitCascadedShadowBlendMaps(camera, lightDirection, {
      nearDistance: camera.nearDistance,
      farDistance: camera.farDistance,
      cascadeCount: this.currentConfig.cascadeCount,
      logarithmicBlend: this.currentConfig.logarithmicBlend,
      width: this.currentConfig.width,
      height: this.currentConfig.height,
      lightDepthPadding: this.currentConfig.lightDepthPadding,
      overlapFraction: this.currentConfig.overlapFraction ?? 0,
    });
    const { splits, receiverRanges, halfWidths: blendHalfWidths } = blendFits;
    const receiverFits = blendFits.fits;
    let fits = receiverFits;
    let casterBoundsStatus: ViewerCsmFramePlan['casterBoundsStatus'] = 'not-requested';
    let casterBoundsFallbackReason: string | undefined;
    if (casterBounds !== undefined) {
      try {
        fits = receiverFits.map(fit => expandCascadeForCasterAabbs(fit, casterBounds).fit);
        casterBoundsStatus = 'applied';
      } catch (error) {
        fits = receiverFits;
        casterBoundsStatus = 'baseline-fallback';
        casterBoundsFallbackReason = error instanceof Error ? error.message : String(error);
      }
    }
    const cascadeCasters = fits.map(() => ({ positions: casters.positions, vertexCount: casters.vertexCount }));
    const maps = this.maps;
    this.frameSubmissionInProgress = true;
    try {
      try {
        maps.renderCastersAndSubmit(
          cascadeCasters,
          fits.map(fit => fit.lightViewProjection),
          encodeAdditionalCasters,
        );
        // The depth submission is already queued even if receiver recording fails.
        this.hasSubmittedRecordedFrame = true;
      } catch (error) {
        this.frameFailure = error;
        return undefined;
      }
      const plan: ViewerCsmFramePlan = {
        config: { ...this.currentConfig },
        splits,
        farDepths: splits.boundaries.slice(1),
        ranges: splits.ranges,
        receiverRanges,
        blendHalfWidths,
        fits,
        receiverBindGroup: maps.receiverBindGroup,
        receiverBindGroupLayout: maps.receiverBindGroupLayout,
        casterCount: casters.casterCount,
        casterBoundsStatus,
        ...(casterBoundsFallbackReason === undefined ? {} : { casterBoundsFallbackReason }),
      };
      const receiverEncoder = this.device.createCommandEncoder({ label: 'Terra CSM receiver frame' });
      encodeReceiver(receiverEncoder, plan);
      this.device.queue.submit([receiverEncoder.finish()]);
      this.hasSubmittedRecordedFrame = true;
      return plan;
    } finally {
      this.frameSubmissionInProgress = false;
      if (this.deferredMapRelease) {
        this.deferredMapRelease = false;
        const maps = this.maps;
        this.maps = undefined;
        this.releaseMapsAfterSubmittedWork(maps);
      }
    }
  }

  dispose(): void {
    if (this.permanentlyDisposed) return;
    this.generation += 1;
    this.permanentlyDisposed = true;
    this.currentlyEnabled = false;
    this.statusValue = 'disposed';
    if (this.frameSubmissionInProgress) {
      this.deferredMapRelease = true;
      return;
    }
    const maps = this.maps;
    this.maps = undefined;
    this.releaseMapsAfterSubmittedWork(maps);
  }

  handleDeviceLoss(): void {
    if (this.permanentlyDisposed || this.deviceLost) return;
    this.deviceLost = true;
    this.generation += 1;
    this.currentlyEnabled = false;
    this.statusValue = 'device-lost';
    this.release(this.maps);
    this.maps = undefined;
    this.hasSubmittedRecordedFrame = false;
  }

  private async performReconfigure(token: number, next: ViewerCsmConfig): Promise<boolean> {
    if (!this.isCurrent(token)) return false;
    if (sameGpuOptions(this.currentConfig, next)) {
      this.currentConfig = normalizeConfig(next);
      this.statusValue = this.maps ? 'ready' : 'device-lost';
      this.failure = undefined;
      return true;
    }

    let candidate: CascadedShadowGpuMapSet;
    try {
      candidate = await this.resourceFactory(this.device, gpuOptions(next));
    } catch (error) {
      if (this.isCurrent(token)) {
        this.failure = error;
        this.statusValue = this.maps ? 'retained-old' : 'device-lost';
      }
      return false;
    }

    if (!this.isCurrent(token)) {
      if (candidate !== this.maps) this.release(candidate);
      return false;
    }
    if (candidate === this.maps ||
        candidate.width !== next.width || candidate.height !== next.height ||
        candidate.cascadeCount !== next.cascadeCount) {
      if (candidate !== this.maps) this.release(candidate);
      this.failure = new Error('CSM resource factory returned a resource set that does not match the requested dimensions/cascade count');
      this.statusValue = this.maps ? 'retained-old' : 'device-lost';
      return false;
    }

    const previous = this.maps;
    if (previous) {
      this.commitFence = true;
      try {
        const recording = this.recordingReleased;
        if (recording) await recording;
        await this.device.queue.onSubmittedWorkDone();
      } catch (error) {
        this.release(candidate);
        this.commitFence = false;
        if (this.isCurrent(token)) {
          this.failure = error;
          this.statusValue = this.maps ? 'retained-old' : 'device-lost';
        }
        return false;
      }
    }

    if (!this.isCurrent(token)) {
      this.release(candidate);
      this.commitFence = false;
      return false;
    }

    this.maps = candidate;
    this.hasSubmittedRecordedFrame = false;
    this.currentConfig = normalizeConfig(next);
    this.failure = undefined;
    this.statusValue = 'ready';
    this.commitFence = false;
    if (previous !== candidate) this.release(previous);
    return true;
  }

  private isCurrent(token: number): boolean {
    return !this.permanentlyDisposed && !this.deviceLost && token === this.generation;
  }

  private assertNotDisposed(): void {
    if (this.permanentlyDisposed) throw new Error('viewer CSM controller is disposed');
  }

  private releaseMapsAfterSubmittedWork(resource: CascadedShadowGpuMapSet | undefined): void {
    if (!resource) {
      this.hasSubmittedRecordedFrame = false;
      return;
    }
    if (this.hasSubmittedRecordedFrame && !this.deviceLost) {
      this.hasSubmittedRecordedFrame = false;
      try {
        void this.device.queue.onSubmittedWorkDone().then(
          () => this.release(resource),
          () => this.release(resource),
        );
      } catch {
        this.release(resource);
      }
      return;
    }
    this.hasSubmittedRecordedFrame = false;
    this.release(resource);
  }

  private release(resource: CascadedShadowGpuMapSet | undefined): void {
    try { resource?.destroy(); } catch { /* Keep controller state and replacement cleanup reliable. */ }
  }
}

export async function createViewerCascadedShadowController(
  device: GPUDevice,
  config: ViewerCsmConfig,
  options: ViewerCsmControllerOptions = {},
): Promise<ViewerCsmController> {
  validateConfig(config, device);
  const factory = options.resourceFactory ?? createCascadedDirectionalShadowMaps;
  let lost = false;
  let controller: ViewerCsmControllerImpl | undefined;
  void device.lost.then(() => {
    lost = true;
    controller?.handleDeviceLoss();
  });
  const maps = await factory(device, gpuOptions(config));
  if (lost) {
    try { maps.destroy(); } catch { /* preserve device-loss failure */ }
    throw new Error('GPU device was lost while creating viewer CSM controller');
  }
  if (maps.width !== config.width || maps.height !== config.height || maps.cascadeCount !== config.cascadeCount) {
    try { maps.destroy(); } catch { /* preserve resource mismatch failure */ }
    throw new Error('CSM resource factory returned a resource set that does not match the initial config');
  }
  controller = new ViewerCsmControllerImpl(device, config, maps, factory);
  return controller;
}
