/**
 * Bounded lifecycle owner combining an animated multi-emitter GLB runtime with
 * the reusable billboard renderer. Simulation submits before the renderer draw
 * on the same GPUDevice queue. No frame readback is used.
 *
 * This owner caps a scene at two independent emitters and 4096 particle slots.
 * It disables alpha depth sorting: source-over alpha order is approximate within
 * and across emitters. Additive blending avoids source-over ordering concerns,
 * but still uses depth testing. This is not a viewer integration.
 */
import {
  createTerraGltfParticleEmitterRuntime,
  TERRA_PARTICLE_RUNTIME_MAX_RESIDENT_GPU_BYTES,
  type TerraGltfParticleEmitterRuntime,
  type TerraGltfParticleEmitterRuntimeFrame,
  type TerraGltfParticleEmitterRuntimeOptions,
  type TerraGltfParticleEmitterRuntimeFrameOptions,
} from './gltf-particle-emitter-runtime.ts';
import {
  createTerraParticleBillboardRenderer,
  TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS,
  TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES,
  type TerraParticleBillboardAppearance,
  type TerraParticleBillboardCamera,
  type TerraParticleBillboardRenderResult,
  type TerraParticleBillboardRenderer,
  type TerraParticleBillboardRendererOptions,
} from '../particles/particle-billboard-renderer.ts';

export const TERRA_PARTICLE_BILLBOARD_OWNER_MAX_EMITTERS = 2;
export const TERRA_PARTICLE_BILLBOARD_OWNER_MAX_PARTICLES = TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES;
export const TERRA_PARTICLE_BILLBOARD_OWNER_MAX_ACTIVE_AND_CANDIDATE_GPU_BYTES =
  TERRA_PARTICLE_RUNTIME_MAX_RESIDENT_GPU_BYTES;

export class TerraParticleBillboardOwnerError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraParticleBillboardOwnerError';
  }
}

export interface TerraParticleBillboardOwnerOptions {
  readonly runtime?: TerraGltfParticleEmitterRuntimeOptions;
  /** colorFormat is required. depthSortAlpha: true is rejected; this owner promises no alpha sort. */
  readonly renderer: TerraParticleBillboardRendererOptions;
  /** May lower but cannot exceed the owner cap of two. */
  readonly maxEmitters?: number;
  /** Aggregate active slots across the selected scene. */
  readonly maxTotalParticles?: number;
}

export interface TerraParticleBillboardOwnerFrameOptions {
  readonly timeSeconds: number;
  readonly dt: number;
  readonly spawnCounts?: ReadonlyMap<number, number>;
  readonly camera: TerraParticleBillboardCamera;
  readonly colorView: GPUTextureView;
  readonly depthView: GPUTextureView;
  readonly appearances?: ReadonlyMap<number, TerraParticleBillboardAppearance>;
  readonly runtimeFrame?: TerraGltfParticleEmitterRuntimeFrameOptions;
}

export interface TerraParticleBillboardOwnerFrame {
  readonly mode: 'rendered' | 'fallback';
  readonly reason?: string;
  /** True once the runtime's batched compute submission was accepted. Render submission follows it on the same queue. */
  readonly simulationSubmitted: boolean;
  readonly runtimeFrame?: TerraGltfParticleEmitterRuntimeFrame;
  readonly billboard?: TerraParticleBillboardRenderResult;
}

export interface TerraParticleBillboardOwner {
  readonly status: 'ready' | 'fallback' | 'device-lost' | 'disposed';
  readonly reason?: string;
  readonly emitterCount: number;
  readonly particleCapacity: number;
  /** Replaces runtime and renderer bindings transactionally; calls are serialized and no frames are accepted while pending. */
  replaceScene(bytes: ArrayBuffer | Uint8Array, runtimeOptions?: TerraGltfParticleEmitterRuntimeOptions): Promise<boolean>;
  /** Bind the sampleable forward-Z depth view when renderer soft-depth fade is enabled. */
  bindSoftDepthView(view: GPUTextureView): Promise<boolean>;
  /** Clear borrowed soft-depth view after queued draws complete. */
  clearSoftDepthView(): Promise<void>;
  /** Batched multi-emitter compute step, then a billboard render submission, both on this owner's device queue. */
  submitFrame(options: TerraParticleBillboardOwnerFrameOptions): TerraParticleBillboardOwnerFrame;
  /** Waits for an in-flight replacement; disposes renderer consumers before simulation-owned state buffers. */
  dispose(): Promise<void>;
}

export interface TerraParticleBillboardOwnerFactories {
  readonly createRuntime: typeof createTerraGltfParticleEmitterRuntime;
  readonly createRenderer: typeof createTerraParticleBillboardRenderer;
}

const DEFAULT_FACTORIES: TerraParticleBillboardOwnerFactories = Object.freeze({
  createRuntime: createTerraGltfParticleEmitterRuntime,
  createRenderer: createTerraParticleBillboardRenderer,
});

interface OwnerLimits {
  readonly maxEmitters: number;
  readonly maxTotalParticles: number;
  readonly runtime: TerraGltfParticleEmitterRuntimeOptions;
  readonly renderer: TerraParticleBillboardRendererOptions;
}

function lowerLimit(value: number | undefined, hard: number, label: string, minimum = 1): number {
  const selected = value ?? hard;
  if (!Number.isSafeInteger(selected) || selected < minimum || selected > hard) {
    throw new TerraParticleBillboardOwnerError(label + ' must be in [' + minimum + ', ' + hard + ']');
  }
  return selected;
}

function makeLimits(options: TerraParticleBillboardOwnerOptions): OwnerLimits {
  if (!options || typeof options !== 'object' || !options.renderer || typeof options.renderer !== 'object') {
    throw new TerraParticleBillboardOwnerError('owner options and billboard renderer options are required');
  }
  if (options.renderer.depthSortAlpha === true) {
    throw new TerraParticleBillboardOwnerError('this owner does not enable alpha depth sorting; source-over order remains approximate');
  }
  const maxEmitters = lowerLimit(options.maxEmitters, TERRA_PARTICLE_BILLBOARD_OWNER_MAX_EMITTERS, 'maxEmitters');
  const rendererEmitterLimit = lowerLimit(
    options.renderer.maxEmitters,
    TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS,
    'renderer.maxEmitters',
  );
  const runtimeEmitterLimit = options.runtime?.maxEmitters;
  if (runtimeEmitterLimit !== undefined && (!Number.isSafeInteger(runtimeEmitterLimit) || runtimeEmitterLimit < 1)) {
    throw new TerraParticleBillboardOwnerError('runtime.maxEmitters must be a positive integer');
  }
  const totalEmitters = Math.min(maxEmitters, rendererEmitterLimit, runtimeEmitterLimit ?? maxEmitters);
  const requestedParticles = lowerLimit(
    options.maxTotalParticles,
    TERRA_PARTICLE_BILLBOARD_OWNER_MAX_PARTICLES,
    'maxTotalParticles',
  );
  const runtimeParticles = options.runtime?.maxTotalParticles;
  if (runtimeParticles !== undefined && (!Number.isSafeInteger(runtimeParticles) || runtimeParticles < 1)) {
    throw new TerraParticleBillboardOwnerError('runtime.maxTotalParticles must be a positive integer');
  }
  const rendererParticles = lowerLimit(
    options.renderer.maxParticles,
    TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES,
    'renderer.maxParticles',
  );
  const maxTotalParticles = Math.min(requestedParticles, rendererParticles, runtimeParticles ?? requestedParticles);
  const requestedRuntimeBytes = options.runtime?.maxTotalBufferBytes;
  if (requestedRuntimeBytes !== undefined && (!Number.isSafeInteger(requestedRuntimeBytes) || requestedRuntimeBytes < 1 ||
      requestedRuntimeBytes > 4 * 1024 * 1024)) {
    throw new TerraParticleBillboardOwnerError('runtime.maxTotalBufferBytes must be in [1, 4194304]');
  }
  const runtime: TerraGltfParticleEmitterRuntimeOptions = Object.freeze({
    ...options.runtime,
    maxEmitters: totalEmitters,
    maxTotalParticles,
    maxTotalBufferBytes: requestedRuntimeBytes ?? 4 * 1024 * 1024,
  });
  const renderer: TerraParticleBillboardRendererOptions = Object.freeze({
    ...options.renderer,
    maxEmitters: totalEmitters,
    maxParticles: maxTotalParticles,
    depthSortAlpha: false,
  });
  return Object.freeze({ maxEmitters: totalEmitters, maxTotalParticles, runtime, renderer });
}

function validateRuntime(runtime: TerraGltfParticleEmitterRuntime, limits: OwnerLimits): void {
  if (runtime.status !== 'ready') {
    throw new TerraParticleBillboardOwnerError(runtime.reason ?? 'particle runtime did not become ready');
  }
  const bindings = runtime.bindings;
  if (!Array.isArray(bindings) || bindings.length < 1 || bindings.length > limits.maxEmitters) {
    throw new TerraParticleBillboardOwnerError(
      'selected scene must contain 1..' + limits.maxEmitters + ' emitter bindings; refusing partial rendering',
    );
  }
  const nodes = new Set<number>();
  let particles = 0;
  for (const binding of bindings) {
    if (!binding || !Number.isSafeInteger(binding.nodeIndex) || binding.nodeIndex < 0 ||
        nodes.has(binding.nodeIndex) || !Number.isSafeInteger(binding.capacity) || binding.capacity < 1) {
      throw new TerraParticleBillboardOwnerError('runtime returned malformed or duplicate emitter bindings');
    }
    nodes.add(binding.nodeIndex);
    particles += binding.capacity;
    if (!Number.isSafeInteger(particles) || particles > limits.maxTotalParticles) {
      throw new TerraParticleBillboardOwnerError('runtime scene exceeds the owner aggregate particle capacity');
    }
  }
}

function fallback(reason: string, runtimeFrame?: TerraGltfParticleEmitterRuntimeFrame): TerraParticleBillboardOwnerFrame {
  return Object.freeze({
    mode: 'fallback',
    reason,
    simulationSubmitted: false,
    ...(runtimeFrame === undefined ? {} : { runtimeFrame }),
  });
}

function observeLoss(lost: Promise<GPUDeviceLostInfo>): () => boolean {
  const state = { lost: false };
  const mark = (): void => { state.lost = true; };
  void lost.then(mark, mark);
  return () => state.lost;
}

/**
 * Creates an owner around a selected GLB runtime and production billboard renderer.
 * Replacement keeps the old runtime alive until the renderer has rebound to the
 * candidate buffers. Only one candidate scene is constructed at a time.
 */
export async function createTerraParticleBillboardOwner(
  device: GPUDevice,
  bytes: ArrayBuffer | Uint8Array,
  options: TerraParticleBillboardOwnerOptions,
  factories: TerraParticleBillboardOwnerFactories = DEFAULT_FACTORIES,
): Promise<TerraParticleBillboardOwner> {
  const limits = makeLimits(options);
  if (!device || !device.limits || !device.queue || !device.lost) {
    throw new TerraParticleBillboardOwnerError('a live GPUDevice is required');
  }
  const isLost = observeLoss(device.lost);
  let renderer: TerraParticleBillboardRenderer | undefined;
  let runtime: TerraGltfParticleEmitterRuntime | undefined;
  try {
    renderer = await factories.createRenderer(device, limits.renderer);
    if (isLost()) throw new TerraParticleBillboardOwnerError('GPU device was lost during billboard renderer setup');
    runtime = await factories.createRuntime(device, bytes, limits.runtime);
    if (isLost()) throw new TerraParticleBillboardOwnerError('GPU device was lost during particle runtime setup');
    validateRuntime(runtime, limits);
    if (!await renderer.bindScene(runtime.bindings)) {
      throw new TerraParticleBillboardOwnerError(renderer.reason ?? 'billboard renderer refused the initial scene bindings');
    }
    if (isLost()) throw new TerraParticleBillboardOwnerError('GPU device was lost during initial scene binding');
  } catch (error) {
    try { await renderer?.dispose(); } catch {}
    try { await runtime?.dispose(); } catch {}
    if (error instanceof TerraParticleBillboardOwnerError) throw error;
    throw new TerraParticleBillboardOwnerError(error instanceof Error ? error.message : String(error));
  }
  if (!renderer || !runtime) throw new TerraParticleBillboardOwnerError('owner resources were not initialized');

  let state: 'ready' | 'device-lost' | 'disposed' = 'ready';
  let reason: string | undefined;
  let replacing = false;
  let replacement: Promise<boolean> | undefined;
  let disposal: Promise<void> | undefined;

  const ensureReady = (): boolean => {
    if (state === 'disposed') { reason = 'particle billboard owner is disposed'; return false; }
    if (isLost() || renderer!.status === 'device-lost' || runtime!.status === 'device-lost') {
      state = 'device-lost';
      reason = 'GPU device was lost';
      return false;
    }
    if (state !== 'ready') return false;
    return true;
  };
  const ownerIsDisposed = (): boolean => state === 'disposed';
  const destroyRuntimeQuietly = async (target: TerraGltfParticleEmitterRuntime | undefined): Promise<void> => {
    try { await target?.dispose(); } catch {}
  };

  const owner: TerraParticleBillboardOwner = {
    get status() {
      if (state === 'disposed') return 'disposed';
      if (isLost() || renderer!.status === 'device-lost' || runtime!.status === 'device-lost') return 'device-lost';
      return state;
    },
    get reason() { return reason ?? runtime!.reason ?? renderer!.reason; },
    get emitterCount() { return state === 'ready' ? runtime!.bindings.length : 0; },
    get particleCapacity() { return state === 'ready' ? runtime!.bindings.reduce((sum, binding) => sum + binding.capacity, 0) : 0; },
    replaceScene(newBytes, runtimeOptions): Promise<boolean> {
      if (state === 'disposed') return Promise.reject(new TerraParticleBillboardOwnerError('particle billboard owner is disposed'));
      if (!ensureReady()) return Promise.resolve(false);
      if (replacing) return Promise.resolve(false);
      replacing = true;
      const selectedRuntime = Object.freeze({ ...limits.runtime, ...(runtimeOptions ?? {}),
        maxEmitters: limits.maxEmitters, maxTotalParticles: limits.maxTotalParticles,
        maxTotalBufferBytes: limits.runtime.maxTotalBufferBytes,
      });
      const operation = (async(): Promise<boolean> => {
        let candidate: TerraGltfParticleEmitterRuntime | undefined;
        try {
          candidate = await factories.createRuntime(device, newBytes, selectedRuntime);
          if (ownerIsDisposed() || isLost()) {
            await destroyRuntimeQuietly(candidate);
            return false;
          }
          validateRuntime(candidate, limits);
          const candidateBindings = candidate.bindings;
          if (!await renderer!.bindScene(candidateBindings)) {
            await destroyRuntimeQuietly(candidate);
            reason = renderer!.reason ?? 'billboard renderer refused replacement bindings';
            return false;
          }
          if (ownerIsDisposed() || isLost()) {
            // bindScene(true) transferred renderer bindings to the candidate. Retire
            // those consumers before destroying the candidate's borrowed state buffers.
            try { await renderer!.bindScene([]); } catch {}
            await destroyRuntimeQuietly(candidate);
            return false;
          }
          const previous = runtime;
          runtime = candidate;
          candidate = undefined;
          reason = undefined;
          await destroyRuntimeQuietly(previous);
          return true;
        } catch (error) {
          await destroyRuntimeQuietly(candidate);
          reason = error instanceof Error ? error.message : String(error);
          return false;
        }
      })();
      replacement = operation;
      void operation.finally(() => {
        if (replacement === operation) replacement = undefined;
        replacing = false;
      });
      return operation;
    },
    bindSoftDepthView(view): Promise<boolean> {
      if (replacing || !ensureReady()) return Promise.resolve(false);
      return renderer!.bindSoftDepthView(view);
    },
    clearSoftDepthView(): Promise<void> {
      if (state === 'disposed') return Promise.resolve();
      if (replacing && replacement) {
        return replacement.then(() => state === 'disposed' ? undefined : renderer!.clearSoftDepthView());
      }
      return renderer!.clearSoftDepthView();
    },
    submitFrame(frameOptions): TerraParticleBillboardOwnerFrame {
      if (replacing) return fallback('particle scene replacement is pending');
      if (!ensureReady()) return fallback(reason ?? 'particle owner is unavailable');
      let runtimeFrame: TerraGltfParticleEmitterRuntimeFrame;
      try {
        runtimeFrame = runtime!.stepAt(
          frameOptions.timeSeconds,
          frameOptions.dt,
          frameOptions.spawnCounts,
          frameOptions.runtimeFrame,
        );
      } catch (error) {
        reason = error instanceof Error ? error.message : String(error);
        return fallback(reason);
      }
      if (runtimeFrame.mode !== 'particle-emitters' || runtimeFrame.status !== 'ready') {
        reason = runtimeFrame.reason ?? 'particle runtime frame is unavailable';
        return fallback(reason, runtimeFrame);
      }
      let billboard: TerraParticleBillboardRenderResult;
      try {
        billboard = renderer!.render(
          runtimeFrame,
          frameOptions.colorView,
          frameOptions.depthView,
          frameOptions.camera,
          frameOptions.appearances,
        );
      } catch (error) {
        // The compute submission already succeeded; it cannot be rolled back. The next frame can recover.
        reason = error instanceof Error ? error.message : String(error);
        return Object.freeze({ mode: 'fallback', reason, simulationSubmitted: true, runtimeFrame });
      }
      if (billboard.mode !== 'rendered') {
        reason = billboard.reason ?? 'billboard renderer returned fallback';
        return Object.freeze({ mode: 'fallback', reason, simulationSubmitted: true, runtimeFrame, billboard });
      }
      reason = undefined;
      return Object.freeze({ mode: 'rendered', simulationSubmitted: true, runtimeFrame, billboard });
    },
    dispose(): Promise<void> {
      if (disposal) return disposal;
      if (state === 'disposed') return Promise.resolve();
      state = 'disposed';
      reason = 'particle billboard owner is disposed';
      disposal = (async() => {
        const pending = replacement;
        if (pending) { try { await pending; } catch {} }
        // Renderer owns bind groups and private buffers that consume runtime state buffers.
        try { await renderer!.bindScene([]); } catch {}
        try { await renderer!.dispose(); } finally { await runtime!.dispose(); }
      })();
      return disposal;
    },
  };
  return owner;
}
