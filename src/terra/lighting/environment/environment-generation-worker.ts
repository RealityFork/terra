import {
  MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES,
  MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS,
  TerraEnvironmentGenerationError,
  estimateTerraEnvironmentGeneration,
  inspectTerraEnvironmentRgbeDimensions,
  normalizeTerraEnvironmentGenerationProfile,
  normalizeTerraEnvironmentYawRadians,
  type TerraEnvironmentGenerationEstimate,
  type TerraEnvironmentGenerationOptions,
  type TerraEnvironmentGenerationProfile,
} from './environment-generation-contract.ts';
import type {
  TerraEnvironmentGenerationFailure,
  TerraEnvironmentGenerationRequest,
  TerraEnvironmentGenerationResult,
} from './environment-generation-core.ts';

export {
  MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES,
  MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS,
  MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES,
  MAX_TERRA_ENVIRONMENT_PIXELS,
  TERRA_ENVIRONMENT_DIFFUSE_COLOR_SPACE,
  TERRA_ENVIRONMENT_SOURCE_COLOR_SPACE,
  TERRA_ENVIRONMENT_SPECULAR_COLOR_SPACE,
  TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
  TerraEnvironmentGenerationError,
  estimateTerraEnvironmentGeneration,
  inspectTerraEnvironmentRgbeDimensions,
  normalizeTerraEnvironmentGenerationProfile,
  normalizeTerraEnvironmentYawRadians,
} from './environment-generation-contract.ts';
export type {
  TerraEnvironmentGenerationEstimate,
  TerraEnvironmentGenerationOptions,
  TerraEnvironmentGenerationProfile,
} from './environment-generation-contract.ts';
export type {
  TerraEnvironmentGenerationFailure,
  TerraEnvironmentGenerationRequest,
  TerraEnvironmentGenerationResult,
} from './environment-generation-core.ts';

export class TerraEnvironmentGenerationCancelledError extends Error {
  constructor(message = 'Environment generation was cancelled.') {
    super(message);
    this.name = 'AbortError';
  }
}
export class TerraEnvironmentGenerationDisposedError extends Error {
  constructor() {
    super('Environment-generation worker client is disposed.');
    this.name = 'TerraEnvironmentGenerationDisposedError';
  }
}

export interface TerraEnvironmentGenerationWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  onerror: ((event: { readonly message?: string }) => void) | null;
  onmessageerror: (() => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}
export type TerraEnvironmentGenerationWorkerFactory = () => TerraEnvironmentGenerationWorkerLike;

export interface TerraEnvironmentGenerationWorkerClient {
  prepare(
    request: {
      readonly hdr: ArrayBuffer | Uint8Array;
      readonly yawRadians: number;
      readonly prefilter?: TerraEnvironmentGenerationOptions['prefilter'];
      readonly lut?: TerraEnvironmentGenerationOptions['lut'];
      readonly signal?: AbortSignal;
    },
  ): Promise<TerraEnvironmentGenerationResult>;
  isCurrent(generation: number): boolean;
  /**
   * Commit only while this generation remains current. The callback must roll
   * back any visible changes before throwing, so old state remains active.
   * A thrown callback causes discard(candidate) before the error is rethrown.
   */
  commitIfCurrent<T>(
    generation: number,
    candidate: T,
    commit: (candidate: T) => void,
    discard: (candidate: T) => void,
  ): boolean;
  cancel(): void;
  dispose(): void;
}

interface ActiveJob {
  readonly generation: number;
  readonly worker: TerraEnvironmentGenerationWorkerLike;
  readonly resolve: (result: TerraEnvironmentGenerationResult) => void;
  readonly reject: (error: Error) => void;
  readonly signal?: AbortSignal;
  abortListener?: () => void;
  settled: boolean;
}

function workerFactoryDefault(): TerraEnvironmentGenerationWorkerLike {
  if (typeof Worker === 'undefined') {
    throw new TerraEnvironmentGenerationError('Web Worker is unavailable; synchronous fallback is disabled.');
  }
  return new Worker(new URL('./environment-generation-worker-entry.ts', import.meta.url), {
    type: 'module',
  }) as unknown as TerraEnvironmentGenerationWorkerLike;
}

function abortError(): TerraEnvironmentGenerationCancelledError {
  return new TerraEnvironmentGenerationCancelledError();
}
function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
function isExactFloat32(value: unknown, length: number): value is Float32Array {
  return value instanceof Float32Array && value.length === length &&
    value.byteOffset === 0 && value.buffer.byteLength === value.byteLength;
}

function validateResult(
  value: unknown,
  request: TerraEnvironmentGenerationRequest,
  estimate: TerraEnvironmentGenerationEstimate,
): TerraEnvironmentGenerationResult {
  if (!isRecord(value) || value.type !== 'result' ||
      value.requestId !== request.requestId || value.generation !== request.generation ||
      value.width !== request.width || value.height !== request.height ||
      value.yawRadians !== request.yawRadians ||
      value.sourceColorSpace !== 'Radiance-standard-RGB' ||
      value.diffuseColorSpace !== 'linear-sRGB' ||
      value.specularColorSpace !== 'Radiance-standard-RGB' ||
      value.colorTransformId !== 'radiance-standard-rgb-to-linear-srgb-preserve-xyz-no-adaptation-v1' ||
      !isExactFloat32(value.diffuseCoefficients, 27) ||
      value.operationWorkUnits !== estimate.operationWorkUnits ||
      value.peakTypedArrayBytes !== estimate.peakTypedArrayBytes ||
      !isRecord(value.specular)) {
    throw new TerraEnvironmentGenerationError('Worker result metadata is malformed or does not match the active generation.');
  }
  const diffuse = value.diffuseCoefficients;
  for (const coefficient of diffuse) {
    if (!Number.isFinite(coefficient)) {
      throw new TerraEnvironmentGenerationError('Diffuse SH coefficients must be finite f32; signed values are allowed.');
    }
  }
  const specular = value.specular;
  const prefilter = specular.prefilter;
  const lut = specular.lut;
  if (!Number.isSafeInteger(specular.sampleWorkUnits) ||
      specular.sampleWorkUnits !== estimate.specularSampleWorkUnits ||
      !Number.isSafeInteger(specular.cpuArrayBytes) ||
      specular.cpuArrayBytes !== estimate.specularCpuArrayBytes ||
      !isRecord(prefilter) || prefilter.faceSize !== estimate.profile.faceSize ||
      prefilter.sampleCount !== estimate.profile.prefilterSamples ||
      !Array.isArray(prefilter.levels) || prefilter.levels.length !== estimate.profile.mipCount ||
      !isRecord(lut) || lut.width !== estimate.profile.lutWidth ||
      lut.height !== estimate.profile.lutHeight || lut.sampleCount !== estimate.profile.lutSamples ||
      !isExactFloat32(lut.ab, estimate.profile.lutWidth * estimate.profile.lutHeight * 2)) {
    throw new TerraEnvironmentGenerationError('Worker specular result shape does not match its preflight profile.');
  }
  const levels = prefilter.levels as unknown[];
  let prefilterTexels = 0;
  for (let mip = 0; mip < levels.length; mip += 1) {
    const level = levels[mip];
    const size = Math.max(1, estimate.profile.faceSize >> mip);
    const roughness = levels.length === 1 ? 0 : mip / (levels.length - 1);
    if (!isRecord(level) || level.size !== size || level.roughness !== roughness ||
        !Array.isArray(level.faces) || level.faces.length !== 6) {
      throw new TerraEnvironmentGenerationError('Worker returned invalid cubemap mip metadata.');
    }
    prefilterTexels += 6 * size * size;
    for (const face of level.faces) {
      if (!isExactFloat32(face, size * size * 3)) {
        throw new TerraEnvironmentGenerationError('Worker cube face must be an exact owned Float32 buffer.');
      }
      for (const radiance of face) {
        if (!Number.isFinite(radiance) || radiance < 0 || radiance > 65504) {
          throw new TerraEnvironmentGenerationError('Worker cube must contain bounded nonnegative Radiance RGB.');
        }
      }
    }
  }
  if (prefilter.texelCount !== prefilterTexels || prefilter.byteLength !== prefilterTexels * 12 ||
      lut.byteLength !== lut.ab.byteLength) {
    throw new TerraEnvironmentGenerationError('Worker cube/LUT byte metadata is inconsistent.');
  }
  for (const sample of lut.ab) {
    if (!Number.isFinite(sample) || sample < 0 || sample > 1.001) {
      throw new TerraEnvironmentGenerationError('Worker DFG samples must be finite and in [0, 1.001].');
    }
  }
  if (!Number.isSafeInteger(value.operationWorkUnits) ||
      value.operationWorkUnits > MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS ||
      value.peakTypedArrayBytes > MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES) {
    throw new TerraEnvironmentGenerationError('Worker result exceeded the generation work or array cap.');
  }
  return value as unknown as TerraEnvironmentGenerationResult;
}

/**
 * One-inflight RGBE-to-SH+specular worker client. Each request preflights header,
 * source limits, work and peak typed-array budget before copying the encoded span.
 * The caller's original HDR ArrayBuffer/Uint8Array is never transferred/detached.
 */
export function createTerraEnvironmentGenerationWorker(
  options: { readonly workerFactory?: TerraEnvironmentGenerationWorkerFactory } = {},
): TerraEnvironmentGenerationWorkerClient {
  const makeWorker = options.workerFactory ?? workerFactoryDefault;
  let generation = 0;
  let active: ActiveJob | undefined;
  let disposed = false;

  const detach = (job: ActiveJob): void => {
    if (job.signal && job.abortListener) job.signal.removeEventListener('abort', job.abortListener);
    job.worker.onmessage = null;
    job.worker.onerror = null;
    job.worker.onmessageerror = null;
    try { job.worker.terminate(); } catch { /* best-effort worker teardown */ }
    if (active === job) active = undefined;
  };
  const settleFailure = (job: ActiveJob, error: Error): void => {
    if (job.settled) return;
    job.settled = true;
    if (generation === job.generation && generation < Number.MAX_SAFE_INTEGER) generation += 1;
    detach(job);
    job.reject(error);
  };
  const cancelActive = (error: Error): void => {
    const job = active;
    if (job) settleFailure(job, error);
  };

  return {
    prepare(request): Promise<TerraEnvironmentGenerationResult> {
      if (disposed) return Promise.reject(new TerraEnvironmentGenerationDisposedError());
      if (request?.signal?.aborted) return Promise.reject(abortError());
      if (generation >= Number.MAX_SAFE_INTEGER) {
        return Promise.reject(new TerraEnvironmentGenerationError('Environment generation id exhausted.'));
      }
      // Supersede older CPU work before assigning and preparing a new candidate.
      cancelActive(abortError());
      generation += 1;
      const ownGeneration = generation;

      let estimate: TerraEnvironmentGenerationEstimate;
      let profile: TerraEnvironmentGenerationProfile;
      let bytes: Uint8Array;
      try {
        if (!request || !(request.hdr instanceof ArrayBuffer || request.hdr instanceof Uint8Array)) {
          throw new TerraEnvironmentGenerationError('An encoded Radiance HDR ArrayBuffer or Uint8Array is required.');
        }
        bytes = request.hdr instanceof Uint8Array ? request.hdr : new Uint8Array(request.hdr);
        const dimensions = inspectTerraEnvironmentRgbeDimensions(bytes);
        const yawRadians = normalizeTerraEnvironmentYawRadians(request.yawRadians);
        const generationOptions: TerraEnvironmentGenerationOptions = {
          yawRadians,
          prefilter: request.prefilter,
          lut: request.lut,
        };
        profile = normalizeTerraEnvironmentGenerationProfile(generationOptions);
        estimate = estimateTerraEnvironmentGeneration(
          bytes.byteLength, dimensions.width, dimensions.height, generationOptions,
        );
      } catch (error) {
        return Promise.reject(error instanceof Error ? error : new TerraEnvironmentGenerationError(String(error)));
      }

      // This exact-span copy is the only input transfer allocation; source views are never detached.
      const ownedHdr = new Uint8Array(bytes.byteLength);
      ownedHdr.set(bytes);
      let worker: TerraEnvironmentGenerationWorkerLike;
      try {
        worker = makeWorker();
      } catch (error) {
        return Promise.reject(new TerraEnvironmentGenerationError(
          'Could not create environment-generation worker; no synchronous fallback is used.',
          { cause: error },
        ));
      }
      const workerRequest: TerraEnvironmentGenerationRequest = {
        type: 'generate',
        requestId: ownGeneration,
        generation: ownGeneration,
        width: estimate.width,
        height: estimate.height,
        yawRadians: normalizeTerraEnvironmentYawRadians(request.yawRadians),
        encodedHdr: ownedHdr.buffer,
        profile,
      };

      return new Promise<TerraEnvironmentGenerationResult>((resolve, reject) => {
        const job: ActiveJob = {
          generation: ownGeneration,
          worker,
          resolve,
          reject,
          signal: request.signal,
          settled: false,
        };
        active = job;
        const isJobCurrent = () => active === job && !disposed && generation === job.generation;
        const fail = (error: Error) => settleFailure(job, error);
        job.abortListener = () => fail(abortError());
        worker.onmessage = (event) => {
          if (!isJobCurrent()) return;
          const message = event.data;
          if (isRecord(message) && message.type === 'error' &&
              message.requestId === ownGeneration && message.generation === ownGeneration) {
            fail(new TerraEnvironmentGenerationError(
              typeof message.message === 'string' ? message.message : 'Environment worker failed.',
            ));
            return;
          }
          try {
            const result = validateResult(message, workerRequest, estimate);
            if (!isJobCurrent()) return;
            job.settled = true;
            detach(job);
            resolve(result);
          } catch (error) {
            fail(error instanceof Error ? error : new TerraEnvironmentGenerationError(String(error)));
          }
        };
        worker.onerror = (event) => fail(new TerraEnvironmentGenerationError(
          event.message || 'Environment-generation worker failed.',
        ));
        worker.onmessageerror = () => fail(new TerraEnvironmentGenerationError(
          'Environment-generation worker response could not be deserialized.',
        ));
        if (request.signal) {
          request.signal.addEventListener('abort', job.abortListener, { once: true });
          if (request.signal.aborted) {
            job.abortListener();
            return;
          }
        }
        try {
          worker.postMessage(workerRequest, [ownedHdr.buffer]);
        } catch (error) {
          fail(new TerraEnvironmentGenerationError('Could not dispatch environment-generation job.', { cause: error }));
        }
      });
    },
    isCurrent(candidateGeneration: number): boolean {
      return !disposed && Number.isSafeInteger(candidateGeneration) && candidateGeneration === generation;
    },
    commitIfCurrent<T>(
      candidateGeneration: number,
      candidate: T,
      commit: (candidate: T) => void,
      discard: (candidate: T) => void,
    ): boolean {
      if (disposed || !Number.isSafeInteger(candidateGeneration) || candidateGeneration !== generation) {
        discard(candidate);
        return false;
      }
      try {
        commit(candidate);
        return true;
      } catch (error) {
        discard(candidate);
        throw error;
      }
    },
    cancel(): void {
      if (generation < Number.MAX_SAFE_INTEGER) generation += 1;
      cancelActive(abortError());
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (generation < Number.MAX_SAFE_INTEGER) generation += 1;
      cancelActive(abortError());
    },
  };
}
