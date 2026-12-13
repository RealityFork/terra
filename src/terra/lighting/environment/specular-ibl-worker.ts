/**
 * Bounded, opt-in CPU worker precompute for the experimental specular IBL path.
 * This moves existing CPU GGX/DFG calculations off the caller thread; it does
 * not perform GPU prefiltering. Inputs are already-linear RGB and are not
 * decoded or color-converted here.
 */
import {
  MAX_SPECULAR_ENVIRONMENT_PIXELS,
  MAX_SPECULAR_FACE_SIZE,
  HALF_FLOAT_MAX,
  assertHalfFloatRadianceRange,
  MAX_SPECULAR_SAMPLES,
  integrateSpecularBrdfLut,
  prefilterSpecularEnvironment,
  type BrdfLut,
  type LinearEnvironment,
  type SpecularPrefilter,
} from "./specular-ibl.ts";
import {
  MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK,
  estimateTerraSpecularIblSampleWork,
} from "./specular-ibl-shader.ts";

export const MAX_SPECULAR_IBL_WORK_UNITS = MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK;
export const MAX_SPECULAR_IBL_JOB_BYTES = 16 * 1024 * 1024;

export interface SpecularPrefilterOptions {
  readonly faceSize?: number;
  readonly sampleCount?: number;
  readonly mipCount?: number;
}
export interface SpecularLutOptions {
  readonly width?: number;
  readonly height?: number;
  readonly sampleCount?: number;
}
export interface SpecularIblWorkEstimate {
  /** Shared conservative aggregate: direct base lookups + filtered GGX + DFG LUT iterations. */
  readonly sampleWorkUnits: number;
  /** Input copy plus Float32 output arrays, excluding JS/worker/driver overhead. */
  readonly cpuArrayBytes: number;
  readonly prefilterTexelCount: number;
  readonly mipCount: number;
}
export interface SpecularIblPrecomputeOptions {
  readonly environment: LinearEnvironment;
  readonly prefilter?: SpecularPrefilterOptions;
  readonly lut?: SpecularLutOptions;
  readonly signal?: AbortSignal;
}
export interface SpecularIblPrecomputeResult {
  readonly prefilter: SpecularPrefilter;
  readonly lut: BrdfLut;
  readonly sampleWorkUnits: number;
  readonly cpuArrayBytes: number;
}
export interface TerraSpecularIblWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  onerror: ((event: { readonly message?: string }) => void) | null;
  onmessageerror: (() => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}
export type TerraSpecularIblWorkerFactory = () => TerraSpecularIblWorkerLike;

interface NormalizedOptions {
  readonly faceSize: number;
  readonly prefilterSamples: number;
  readonly mipCount: number;
  readonly lutWidth: number;
  readonly lutHeight: number;
  readonly lutSamples: number;
}
export interface SpecularIblWorkerRequest {
  readonly type: "precompute";
  readonly id: number;
  readonly environmentWidth: number;
  readonly environmentHeight: number;
  readonly environmentRgb: ArrayBuffer;
  readonly options: NormalizedOptions;
}
export interface SpecularIblWorkerSuccess {
  readonly type: "result";
  readonly id: number;
  readonly prefilter: SpecularPrefilter;
  readonly lut: BrdfLut;
}
export interface SpecularIblWorkerFailure {
  readonly type: "error";
  readonly id: number;
  readonly message: string;
}

export class SpecularIblWorkerError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "SpecularIblWorkerError";
  }
}
export class SpecularIblWorkerCancelledError extends Error {
  constructor(message = "specular IBL worker precompute was cancelled") {
    super(message);
    this.name = "AbortError";
  }
}
export class SpecularIblWorkerDisposedError extends Error {
  constructor() {
    super("specular IBL worker precomputer is disposed");
    this.name = "SpecularIblWorkerDisposedError";
  }
}
export class SpecularIblWorkerBusyError extends Error {
  constructor() {
    super("specular IBL worker precomputer already has an active job");
    this.name = "SpecularIblWorkerBusyError";
  }
}
export class SpecularIblWorkerBudgetError extends RangeError {
  constructor(work: number, bytes: number) {
    super("specular IBL precompute exceeds fixed budget: work=" + work +
      "/" + MAX_SPECULAR_IBL_WORK_UNITS + ", CPU arrays=" + bytes +
      "/" + MAX_SPECULAR_IBL_JOB_BYTES + " bytes");
    this.name = "SpecularIblWorkerBudgetError";
  }
}

function integerInRange(value: number, label: string, min: number, max: number): void {
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new RangeError(label + " must be a safe integer in [" + min + ", " + max + "].");
  }
}
function normalizeOptions(
  prefilter: SpecularPrefilterOptions = {},
  lut: SpecularLutOptions = {},
): NormalizedOptions {
  const faceSize = prefilter.faceSize ?? 32;
  const prefilterSamples = prefilter.sampleCount ?? 64;
  integerInRange(faceSize, "Cube face size", 1, MAX_SPECULAR_FACE_SIZE);
  integerInRange(prefilterSamples, "GGX sample count", 1, MAX_SPECULAR_SAMPLES);
  const maximumMips = Math.floor(Math.log2(faceSize)) + 1;
  const mipCount = prefilter.mipCount ?? maximumMips;
  integerInRange(mipCount, "Mip count", 1, maximumMips);
  const lutWidth = lut.width ?? 64;
  const lutHeight = lut.height ?? 64;
  const lutSamples = lut.sampleCount ?? 128;
  integerInRange(lutWidth, "BRDF LUT width", 2, 512);
  integerInRange(lutHeight, "BRDF LUT height", 2, 512);
  integerInRange(lutSamples, "BRDF integration sample count", 1, MAX_SPECULAR_SAMPLES);
  return { faceSize, prefilterSamples, mipCount, lutWidth, lutHeight, lutSamples };
}

/** Computes the conservative combined job cost before any input copy is made. */
export function estimateSpecularIblWorkerJob(
  environmentWidth: number,
  environmentHeight: number,
  prefilter: SpecularPrefilterOptions = {},
  lut: SpecularLutOptions = {},
): SpecularIblWorkEstimate {
  integerInRange(environmentWidth, "Environment width", 1, MAX_SPECULAR_ENVIRONMENT_PIXELS);
  integerInRange(environmentHeight, "Environment height", 1, MAX_SPECULAR_ENVIRONMENT_PIXELS);
  const environmentPixels = environmentWidth * environmentHeight;
  if (!Number.isSafeInteger(environmentPixels) || environmentPixels > MAX_SPECULAR_ENVIRONMENT_PIXELS) {
    throw new RangeError("Environment exceeds the pixel safety limit.");
  }
  const normalized = normalizeOptions(prefilter, lut);
  let prefilterTexelCount = 0;
  for (let mip = 0; mip < normalized.mipCount; mip += 1) {
    const size = Math.max(1, normalized.faceSize >> mip);
    prefilterTexelCount += 6 * size * size;
  }
  const inputBytes = environmentPixels * 3 * Float32Array.BYTES_PER_ELEMENT;
  const prefilterOutputBytes = prefilterTexelCount * 3 * Float32Array.BYTES_PER_ELEMENT;
  const lutOutputBytes = normalized.lutWidth * normalized.lutHeight * 2 * Float32Array.BYTES_PER_ELEMENT;
  const cpuArrayBytes = inputBytes + prefilterOutputBytes + lutOutputBytes;
  const sampleWorkUnits = estimateTerraSpecularIblSampleWork({
    faceSize: normalized.faceSize,
    mipCount: normalized.mipCount,
    prefilterSamples: normalized.prefilterSamples,
    brdfWidth: normalized.lutWidth,
    brdfHeight: normalized.lutHeight,
    brdfSamples: normalized.lutSamples,
  });
  if (!Number.isSafeInteger(cpuArrayBytes) || !Number.isSafeInteger(sampleWorkUnits)) {
    throw new RangeError("Specular IBL work estimate exceeds safe integer range.");
  }
  if (sampleWorkUnits > MAX_SPECULAR_IBL_WORK_UNITS || cpuArrayBytes > MAX_SPECULAR_IBL_JOB_BYTES) {
    throw new SpecularIblWorkerBudgetError(sampleWorkUnits, cpuArrayBytes);
  }
  return {
    sampleWorkUnits,
    cpuArrayBytes,
    prefilterTexelCount,
    mipCount: normalized.mipCount,
  };
}

function validateEnvironmentShape(environment: LinearEnvironment): void {
  if (!environment || !Number.isSafeInteger(environment.width) || environment.width < 1 ||
      !Number.isSafeInteger(environment.height) || environment.height < 1) {
    throw new RangeError("Environment dimensions must be positive safe integers.");
  }
  const pixels = environment.width * environment.height;
  if (!Number.isSafeInteger(pixels) || pixels > MAX_SPECULAR_ENVIRONMENT_PIXELS ||
      !(environment.rgb instanceof Float32Array) || environment.rgb.length !== pixels * 3) {
    throw new RangeError("Environment must contain bounded, exact-size Float32 RGB radiance.");
  }
}
function defaultWorkerFactory(): TerraSpecularIblWorkerLike {
  if (typeof Worker === "undefined") {
    throw new SpecularIblWorkerError("Web Worker is unavailable; no synchronous fallback is used.");
  }
  return new Worker(new URL("./specular-ibl-worker-entry.ts", import.meta.url), {
    type: "module",
  }) as unknown as TerraSpecularIblWorkerLike;
}
function abortError(): SpecularIblWorkerCancelledError {
  return new SpecularIblWorkerCancelledError();
}
function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

interface ActiveJob {
  readonly id: number;
  readonly worker: TerraSpecularIblWorkerLike;
  readonly resolve: (result: SpecularIblPrecomputeResult) => void;
  readonly reject: (error: Error) => void;
  readonly signal?: AbortSignal;
  abortListener?: () => void;
  settled: boolean;
}

function validateSuccess(
  value: unknown,
  id: number,
  options: NormalizedOptions,
): SpecularIblWorkerSuccess {
  if (!isRecord(value) || value.type !== "result" || value.id !== id ||
      !isRecord(value.prefilter) || !isRecord(value.lut)) {
    throw new SpecularIblWorkerError("Worker returned a malformed or stale result.");
  }
  const prefilter = value.prefilter as unknown as SpecularPrefilter;
  const lut = value.lut as unknown as BrdfLut;
  if (prefilter.faceSize !== options.faceSize || prefilter.sampleCount !== options.prefilterSamples ||
      !Array.isArray(prefilter.levels) || prefilter.levels.length !== options.mipCount) {
    throw new SpecularIblWorkerError("Worker prefilter metadata does not match the request.");
  }
  let texelCount = 0;
  for (let mip = 0; mip < options.mipCount; mip += 1) {
    const size = Math.max(1, options.faceSize >> mip);
    const level = prefilter.levels[mip];
    const expectedRoughness = options.mipCount === 1 ? 0 : mip / (options.mipCount - 1);
    if (!level || level.size !== size || level.roughness !== expectedRoughness ||
        !Array.isArray(level.faces) || level.faces.length !== 6) {
      throw new SpecularIblWorkerError("Worker returned an invalid cubemap mip.");
    }
    texelCount += size * size * 6;
    for (const face of level.faces) {
      if (!(face instanceof Float32Array) || face.length !== size * size * 3 ||
          face.byteOffset !== 0 || face.buffer.byteLength !== face.byteLength) {
        throw new SpecularIblWorkerError("Worker returned a malformed or oversized face buffer.");
      }
      for (const sample of face) {
        if (!Number.isFinite(sample) || sample < 0 || sample > HALF_FLOAT_MAX) {
          throw new SpecularIblWorkerError("Worker prefilter radiance is non-finite, negative, or outside rgba16float range.");
        }
      }
    }
  }
  if (prefilter.texelCount !== texelCount || prefilter.byteLength !== texelCount * 12 ||
      lut.width !== options.lutWidth || lut.height !== options.lutHeight ||
      lut.sampleCount !== options.lutSamples || !(lut.ab instanceof Float32Array) ||
      lut.ab.length !== options.lutWidth * options.lutHeight * 2 ||
      lut.ab.byteOffset !== 0 || lut.ab.buffer.byteLength !== lut.ab.byteLength ||
      lut.byteLength !== lut.ab.byteLength) {
    throw new SpecularIblWorkerError("Worker output sizes do not match the bounded request.");
  }
  for (const value of lut.ab) {
    if (!Number.isFinite(value) || value < 0 || value > 1.001) {
      throw new SpecularIblWorkerError("Worker DFG LUT contains an invalid coefficient.");
    }
  }
  return value as unknown as SpecularIblWorkerSuccess;
}

/**
 * Single-inflight worker facade. Abort/dispose terminate synchronous CPU work;
 * stale callbacks are ignored. The caller retains its input; a bounded copy is
 * transferred to the worker. Results are owned by the caller.
 */
export function createTerraSpecularIblPrecomputer(
  options: {
    readonly workerFactory?: TerraSpecularIblWorkerFactory;
  } = {},
): {
  precompute(request: SpecularIblPrecomputeOptions): Promise<SpecularIblPrecomputeResult>;
  dispose(): void;
} {
  const workerFactory = options.workerFactory ?? defaultWorkerFactory;
  let disposed = false;
  let nextId = 1;
  let generation = 0;
  let active: ActiveJob | undefined;

  const detach = (job: ActiveJob): void => {
    if (job.signal && job.abortListener) job.signal.removeEventListener("abort", job.abortListener);
    job.worker.onmessage = null;
    job.worker.onerror = null;
    job.worker.onmessageerror = null;
    try { job.worker.terminate(); } catch { /* best-effort worker teardown */ }
    if (active === job) active = undefined;
  };
  const rejectJob = (job: ActiveJob, error: Error): void => {
    if (job.settled) return;
    job.settled = true;
    generation += 1;
    detach(job);
    job.reject(error);
  };

  return {
    precompute(request): Promise<SpecularIblPrecomputeResult> {
      if (disposed) return Promise.reject(new SpecularIblWorkerDisposedError());
      if (request?.signal?.aborted) return Promise.reject(abortError());
      if (active) return Promise.reject(new SpecularIblWorkerBusyError());

      let normalized: NormalizedOptions;
      let estimate: SpecularIblWorkEstimate;
      try {
        if (!request?.environment) throw new TypeError("A linear RGB environment is required.");
        normalized = normalizeOptions(request.prefilter, request.lut);
        estimate = estimateSpecularIblWorkerJob(
          request.environment.width, request.environment.height, request.prefilter, request.lut,
        );
        // Budget dimensions/work before allocating and copying the potentially large RGB array.
        validateEnvironmentShape(request.environment);
      } catch (error) {
        return Promise.reject(error instanceof Error ? error : new SpecularIblWorkerError(String(error)));
      }

      // The fixed budget is reserved by the single-inflight rule before copying.
      const ownedRgb = new Float32Array(request.environment.rgb.length);
      Float32Array.prototype.set.call(ownedRgb, request.environment.rgb);
      let worker: TerraSpecularIblWorkerLike;
      try {
        worker = workerFactory();
      } catch (error) {
        return Promise.reject(new SpecularIblWorkerError(
          "Could not create specular IBL worker; no synchronous fallback is used.",
          { cause: error },
        ));
      }
      const id = nextId++;
      if (!Number.isSafeInteger(id) || !Number.isSafeInteger(nextId)) {
        worker.terminate();
        return Promise.reject(new SpecularIblWorkerError("Worker request id exhausted safe integer range."));
      }

      return new Promise<SpecularIblPrecomputeResult>((resolve, reject) => {
        const job: ActiveJob = { id, worker, resolve, reject, signal: request.signal, settled: false };
        active = job;
        const jobGeneration = ++generation;
        const isCurrent = () => active === job && !disposed && generation === jobGeneration;
        const fail = (error: Error) => rejectJob(job, error);
        job.abortListener = () => fail(abortError());
        worker.onmessage = (event) => {
          if (!isCurrent()) return;
          const message = event.data;
          if (isRecord(message) && message.type === "error" && message.id === id) {
            fail(new SpecularIblWorkerError(typeof message.message === "string" ? message.message : "Worker failed."));
            return;
          }
          try {
            const success = validateSuccess(message, id, normalized);
            if (!isCurrent()) return;
            job.settled = true;
            detach(job);
            resolve({
              prefilter: success.prefilter,
              lut: success.lut,
              sampleWorkUnits: estimate.sampleWorkUnits,
              cpuArrayBytes: estimate.cpuArrayBytes,
            });
          } catch (error) {
            fail(error instanceof Error ? error : new SpecularIblWorkerError(String(error)));
          }
        };
        worker.onerror = (event) => {
          fail(new SpecularIblWorkerError(event.message || "Specular IBL worker failed."));
        };
        worker.onmessageerror = () => fail(new SpecularIblWorkerError("Could not deserialize worker response."));
        if (request.signal) {
          request.signal.addEventListener("abort", job.abortListener, { once: true });
          if (request.signal.aborted) {
            job.abortListener();
            return;
          }
        }
        const workerOptions = normalized;
        const message: SpecularIblWorkerRequest = {
          type: "precompute",
          id,
          environmentWidth: request.environment.width,
          environmentHeight: request.environment.height,
          environmentRgb: ownedRgb.buffer as ArrayBuffer,
          options: workerOptions,
        };
        try {
          worker.postMessage(message, [ownedRgb.buffer as ArrayBuffer]);
        } catch (error) {
          fail(new SpecularIblWorkerError("Could not dispatch specular IBL worker job.", { cause: error }));
        }
      });
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      const job = active;
      if (job) rejectJob(job, abortError());
    },
  };
}

/** Worker implementation shared for direct protocol tests, not a GPU routine. */
export function runSpecularIblWorkerRequest(
  request: SpecularIblWorkerRequest,
): SpecularIblWorkerSuccess {
  if (!request || request.type !== "precompute" || !Number.isSafeInteger(request.id) ||
      !Number.isSafeInteger(request.environmentWidth) || !Number.isSafeInteger(request.environmentHeight) ||
      !(request.environmentRgb instanceof ArrayBuffer)) {
    throw new TypeError("Malformed specular IBL worker request.");
  }
  const { faceSize, prefilterSamples, mipCount, lutWidth, lutHeight, lutSamples } = request.options;
  const estimate = estimateSpecularIblWorkerJob(
    request.environmentWidth,
    request.environmentHeight,
    { faceSize, sampleCount: prefilterSamples, mipCount },
    { width: lutWidth, height: lutHeight, sampleCount: lutSamples },
  );
  if (request.environmentRgb.byteLength !== request.environmentWidth * request.environmentHeight * 12) {
    throw new TypeError("Worker environment buffer size does not match dimensions.");
  }
  // Keep the same fixed memory/work contract inside the worker boundary.
  if (estimate.cpuArrayBytes > MAX_SPECULAR_IBL_JOB_BYTES ||
      estimate.sampleWorkUnits > MAX_SPECULAR_IBL_WORK_UNITS) {
    throw new SpecularIblWorkerBudgetError(estimate.sampleWorkUnits, estimate.cpuArrayBytes);
  }
  const environment: LinearEnvironment = {
    width: request.environmentWidth,
    height: request.environmentHeight,
    rgb: new Float32Array(request.environmentRgb),
  };
  assertHalfFloatRadianceRange(environment);
  const prefilter = prefilterSpecularEnvironment(environment, {
    faceSize, sampleCount: prefilterSamples, mipCount,
  });
  const lut = integrateSpecularBrdfLut({
    width: lutWidth, height: lutHeight, sampleCount: lutSamples,
  });
  return { type: "result", id: request.id, prefilter, lut };
}
