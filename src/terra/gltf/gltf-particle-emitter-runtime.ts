/**
 * Experimental animated scene owner for bounded node-local particle emitters.
 *
 * This wraps the particle GLB adapter and the existing core glTF TRS animation
 * player. It does not render particles or read them back. A scene replacement
 * temporarily retains at most the active and one candidate scene (at most 8 MiB
 * of adapter-owned GPU buffers under the adapter's 4 MiB per-scene hard cap).
 */
import { parseGLB } from './glb.ts';
import { readAccessor } from './gltf-accessor.ts';
import {
  prepareGltfAnimation,
  type GltfAnimationClip,
} from './animation/gltf-animation.ts';
import {
  createTerraGltfParticleEmitterScene,
  TERRA_PARTICLE_EMITTER_GLTF_EXTENSION,
  type TerraGltfParticleEmitterScene,
  type TerraGltfParticleEmitterSceneFrame,
  type TerraGltfParticleEmitterSceneOptions,
  type TerraGltfParticleEmitterSceneFrameOptions,
  type TerraParticleWorldMatrices,
  type TerraGltfParticleEmitterBinding,
} from './gltf-particle-emitter-scene.ts';

export const TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES = 16 * 1024 * 1024;
export const TERRA_PARTICLE_RUNTIME_MAX_PENDING_GLB_BYTES = 16 * 1024 * 1024;
export const TERRA_PARTICLE_RUNTIME_MAX_PENDING_REPLACEMENTS = 2;
export const TERRA_PARTICLE_RUNTIME_MAX_RESIDENT_GPU_BYTES = 8 * 1024 * 1024;

export class TerraGltfParticleEmitterRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraGltfParticleEmitterRuntimeError';
  }
}

export interface TerraGltfParticleEmitterRuntimeOptions extends TerraGltfParticleEmitterSceneOptions {
  /** Optional core glTF animation index. Defaults to animation 0 when clips exist. */
  readonly animationIndex?: number;
  /** Loop playback when omitted from per-frame options. Defaults to false. */
  readonly loop?: boolean;
  /** Caller may lower, but cannot raise, the 16 MiB GLB snapshot cap. */
  readonly maxGlbBytes?: number;
}

export interface TerraGltfParticleEmitterRuntimeFrameOptions extends TerraGltfParticleEmitterSceneFrameOptions {
  readonly loop?: boolean;
}

export interface TerraGltfParticleEmitterRuntimeFrame extends TerraGltfParticleEmitterSceneFrame {
  readonly timeSeconds: number;
  readonly animationDuration: number;
}

export type TerraGltfParticleEmitterRuntimeStatus = 'ready' | 'fallback' | 'device-lost' | 'disposed';

export interface TerraGltfParticleEmitterRuntime {
  readonly status: TerraGltfParticleEmitterRuntimeStatus;
  readonly reason?: string;
  readonly sceneIndex?: number | null;
  readonly animationDuration: number;
  /** Borrowed state bindings for the active scene; never destroy their buffers. */
  readonly bindings: readonly TerraGltfParticleEmitterBinding[];
  /** Apply the selected TRS clip at elapsed seconds from its first key and snapshot render bindings. */
  updateAt(timeSeconds: number, options?: TerraGltfParticleEmitterRuntimeFrameOptions): TerraGltfParticleEmitterRuntimeFrame;
  /** Apply the clip, submit the active scene's single batched compute step, then return render bindings. */
  stepAt(
    timeSeconds: number,
    dt: number,
    spawnCounts?: ReadonlyMap<number, number>,
    options?: TerraGltfParticleEmitterRuntimeFrameOptions,
  ): TerraGltfParticleEmitterRuntimeFrame;
  /**
   * Build a candidate without disturbing the active scene. On success, publish it
   * atomically, wait for prior queue work, then retire the previous scene. Replacement
   * calls serialize so only one active+candidate pair can be resident.
   * The caller must stop enqueueing old frame bindings before calling this method.
   */
  replaceGLB(bytes: ArrayBuffer | Uint8Array, options?: TerraGltfParticleEmitterRuntimeOptions): Promise<boolean>;
  /** Waits for any replacement to settle, then fences and retires the active scene. */
  dispose(): Promise<void>;
}

interface CandidateScene {
  readonly scene: TerraGltfParticleEmitterScene;
  readonly clip?: GltfAnimationClip;
  readonly clipStartTime: number;
  readonly clipEndTime: number;
  readonly sceneIndex: number | null;
}

const typedArrayPrototype = Object.getPrototypeOf(Uint8Array.prototype) as object;
const typedArrayTag = Object.getOwnPropertyDescriptor(typedArrayPrototype, Symbol.toStringTag)?.get;
const typedArrayBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;
const typedArrayByteOffset = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'byteOffset')?.get;
const typedArrayByteLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'byteLength')?.get;
const arrayBufferByteLength = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength')?.get;

function inputSpan(input: ArrayBuffer | Uint8Array): { readonly buffer: ArrayBuffer; readonly offset: number; readonly byteLength: number } {
  try {
    if (input instanceof ArrayBuffer) {
      const byteLength = arrayBufferByteLength!.call(input) as number;
      return { buffer: input, offset: 0, byteLength };
    }
    if (!ArrayBuffer.isView(input) || typedArrayTag!.call(input) !== 'Uint8Array') {
      throw new Error('expected a Uint8Array or ArrayBuffer');
    }
    const buffer = typedArrayBuffer!.call(input) as ArrayBuffer;
    // SharedArrayBuffer inputs are rejected so the synchronous snapshot cannot race external writes.
    arrayBufferByteLength!.call(buffer);
    return {
      buffer,
      offset: typedArrayByteOffset!.call(input) as number,
      byteLength: typedArrayByteLength!.call(input) as number,
    };
  } catch (error) {
    throw new TerraGltfParticleEmitterRuntimeError(
      error instanceof Error ? `invalid GLB byte source: ${error.message}` : 'invalid GLB byte source',
    );
  }
}

function ownBytes(input: ArrayBuffer | Uint8Array, maxBytes: number): Uint8Array {
  const span = inputSpan(input);
  if (span.byteLength < 1 || span.byteLength > maxBytes) {
    throw new TerraGltfParticleEmitterRuntimeError(
      `GLB byte size must be in [1, ${maxBytes}]`,
    );
  }
  const source = new Uint8Array(span.buffer, span.offset, span.byteLength);
  const owned = new Uint8Array(span.byteLength);
  owned.set(source);
  return owned;
}

function animationTimeRange(document: unknown, bin: Uint8Array, animationIndex: number): { start: number; end: number } {
  const root = document as { animations?: unknown[] };
  const animation = root.animations?.[animationIndex] as {
    channels?: Array<{ sampler?: number; target?: { node?: number } }>;
    samplers?: Array<{ input?: number }>;
  } | undefined;
  let start = Number.POSITIVE_INFINITY;
  let end = Number.NEGATIVE_INFINITY;
  for (const channel of animation?.channels ?? []) {
    if (channel.target?.node === undefined) continue;
    const sampler = animation?.samplers?.[channel.sampler ?? -1];
    if (sampler?.input === undefined) continue;
    const input = readAccessor(document, [bin], sampler.input);
    if (input.count === 0) continue;
    start = Math.min(start, input.values[0]!);
    end = Math.max(end, input.values[input.count - 1]!);
  }
  if (!Number.isFinite(start) || !Number.isFinite(end)) return { start: 0, end: 0 };
  return { start, end };
}

async function prepareCandidate(
  device: GPUDevice,
  bytes: Uint8Array,
  options: TerraGltfParticleEmitterRuntimeOptions,
): Promise<CandidateScene> {
  const parsed = parseGLB(bytes);
  const scene = await createTerraGltfParticleEmitterScene(device, bytes, options);
  if (scene.status !== 'ready' || !scene.importedScene) {
    scene.dispose();
    throw new TerraGltfParticleEmitterRuntimeError(scene.reason ?? 'particle emitter scene is unavailable');
  }

  try {
    const document = parsed.json;
    const animationDefs = document.animations;
    let animationIndex = options.animationIndex;
    if (animationIndex === undefined && Array.isArray(animationDefs) && animationDefs.length > 0) {
      animationIndex = 0;
    }
    let clip: GltfAnimationClip | undefined;
    let clipStartTime = 0;
    let clipEndTime = 0;
    if (animationIndex !== undefined) {
      if (!parsed.bin) throw new TerraGltfParticleEmitterRuntimeError('animated GLB must contain a BIN chunk');
      const nodeDefs = document.nodes;
      if (!Array.isArray(nodeDefs)) throw new TerraGltfParticleEmitterRuntimeError('animated GLB nodes must be an array');
      const nodeMap = new Map<number, import('../scene/scene-graph.ts').Node>();
      for (let nodeIndex = 0; nodeIndex < nodeDefs.length; nodeIndex += 1) {
        const node = scene.importedScene.getNode(nodeIndex);
        if (node) nodeMap.set(nodeIndex, node);
      }
      clip = prepareGltfAnimation(
        document,
        [parsed.bin],
        nodeMap,
        animationIndex,
        { externalExtensions: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION] },
      );
      const range = animationTimeRange(document, parsed.bin, animationIndex);
      clipStartTime = range.start;
      clipEndTime = range.end;
    }
    return {
      scene,
      ...(clip === undefined ? {} : { clip }),
      clipStartTime,
      clipEndTime,
      sceneIndex: scene.importedScene.sceneIndex,
    };
  } catch (error) {
    scene.dispose();
    throw error instanceof TerraGltfParticleEmitterRuntimeError
      ? error
      : new TerraGltfParticleEmitterRuntimeError(
        error instanceof Error ? error.message : String(error),
      );
  }
}

function applyClipAtElapsedTime(candidate: CandidateScene, elapsedSeconds: number, loop: boolean): void {
  if (!candidate.clip) return;
  // GltfAnimationClip owns the source-key interval and maps elapsed playback time
  // into its absolute sampler times. Adding clipStartTime here would offset twice.
  candidate.clip.update(elapsedSeconds, { loop });
}

function fallbackFrame(
  status: TerraGltfParticleEmitterRuntimeStatus,
  reason: string,
  timeSeconds: number,
): TerraGltfParticleEmitterRuntimeFrame {
  return Object.freeze({
    mode: 'fallback',
    status,
    reason,
    timeSeconds,
    animationDuration: 0,
    emitters: Object.freeze([]),
  });
}

class TerraGltfParticleEmitterRuntimeImpl implements TerraGltfParticleEmitterRuntime {
  private active: CandidateScene | undefined;
  private lastError: string | undefined;
  private disposed = false;
  private replacementTail: Promise<void> = Promise.resolve();
  private pendingSnapshotBytes = 0;
  private pendingReplacementCount = 0;
  private disposal: Promise<void> | undefined;

  private readonly defaults: TerraGltfParticleEmitterRuntimeOptions;

  constructor(private readonly device: GPUDevice, defaults: TerraGltfParticleEmitterRuntimeOptions) {
    this.defaults = Object.freeze({ ...defaults });
  }

  get status(): TerraGltfParticleEmitterRuntimeStatus {
    if (this.disposed) return 'disposed';
    if (this.active?.scene.status === 'device-lost') return 'device-lost';
    return this.active?.scene.status === 'ready' ? 'ready' : 'fallback';
  }
  get reason(): string | undefined {
    return this.active?.scene.reason ?? this.lastError;
  }
  get sceneIndex(): number | null | undefined { return this.active?.sceneIndex; }
  get animationDuration(): number {
    return this.active ? Math.max(0, this.active.clipEndTime - this.active.clipStartTime) : 0;
  }
  get bindings(): readonly TerraGltfParticleEmitterBinding[] {
    return this.active?.scene.bindings ?? Object.freeze([]);
  }

  updateAt(timeSeconds: number, options: TerraGltfParticleEmitterRuntimeFrameOptions = {}): TerraGltfParticleEmitterRuntimeFrame {
    if (!Number.isFinite(timeSeconds) || timeSeconds < 0) {
      throw new TerraGltfParticleEmitterRuntimeError('timeSeconds must be finite and non-negative');
    }
    if (this.disposed) return fallbackFrame('disposed', 'particle runtime is disposed', timeSeconds);
    const active = this.active;
    if (!active) return fallbackFrame('fallback', this.lastError ?? 'no active particle scene', timeSeconds);
    applyClipAtElapsedTime(active, timeSeconds, options.loop ?? this.defaults.loop ?? false);
    const frame = active.scene.updateFrame(options);
    return Object.freeze({
      ...frame,
      timeSeconds,
      animationDuration: Math.max(0, active.clipEndTime - active.clipStartTime),
    });
  }

  stepAt(
    timeSeconds: number,
    dt: number,
    spawnCounts: ReadonlyMap<number, number> = new Map(),
    options: TerraGltfParticleEmitterRuntimeFrameOptions = {},
  ): TerraGltfParticleEmitterRuntimeFrame {
    if (!Number.isFinite(timeSeconds) || timeSeconds < 0) {
      throw new TerraGltfParticleEmitterRuntimeError('timeSeconds must be finite and non-negative');
    }
    if (this.disposed) return fallbackFrame('disposed', 'particle runtime is disposed', timeSeconds);
    const active = this.active;
    if (!active) return fallbackFrame('fallback', this.lastError ?? 'no active particle scene', timeSeconds);
    applyClipAtElapsedTime(active, timeSeconds, options.loop ?? this.defaults.loop ?? false);
    active.scene.step(dt, spawnCounts);
    const frame = active.scene.updateFrame(options);
    return Object.freeze({
      ...frame,
      timeSeconds,
      animationDuration: Math.max(0, active.clipEndTime - active.clipStartTime),
    });
  }

  replaceGLB(bytes: ArrayBuffer | Uint8Array, options: TerraGltfParticleEmitterRuntimeOptions = {}): Promise<boolean> {
    if (this.disposed) return Promise.reject(new TerraGltfParticleEmitterRuntimeError('particle runtime is disposed'));
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
      return Promise.reject(new TerraGltfParticleEmitterRuntimeError('replacement options must be an object'));
    }
    const maxBytes = options.maxGlbBytes ?? this.defaults.maxGlbBytes ?? TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES;
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || maxBytes > TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES) {
      return Promise.reject(new TerraGltfParticleEmitterRuntimeError(
        `maxGlbBytes must be in [1, ${TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES}]`,
      ));
    }
    let span: ReturnType<typeof inputSpan>;
    let snapshot: Uint8Array;
    try {
      span = inputSpan(bytes);
      if (span.byteLength < 1 || span.byteLength > maxBytes) {
        throw new TerraGltfParticleEmitterRuntimeError(`GLB byte size must be in [1, ${maxBytes}]`);
      }
      if (this.pendingReplacementCount >= TERRA_PARTICLE_RUNTIME_MAX_PENDING_REPLACEMENTS ||
          this.pendingSnapshotBytes + span.byteLength > TERRA_PARTICLE_RUNTIME_MAX_PENDING_GLB_BYTES) {
        this.lastError = 'particle scene replacement queue is at its bounded pending limit';
        return Promise.resolve(false);
      }
      snapshot = ownBytes(bytes, maxBytes);
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : String(error);
      return Promise.resolve(false);
    }
    const selectedOptions = { ...this.defaults, ...options };
    this.pendingReplacementCount += 1;
    this.pendingSnapshotBytes += snapshot.byteLength;
    const operation = this.replacementTail
      .then(() => this.replaceOwned(snapshot, selectedOptions))
      .finally(() => {
        this.pendingReplacementCount -= 1;
        this.pendingSnapshotBytes -= snapshot.byteLength;
      });
    this.replacementTail = operation.then(() => undefined, () => undefined);
    return operation;
  }

  private async replaceOwned(bytes: Uint8Array, options: TerraGltfParticleEmitterRuntimeOptions): Promise<boolean> {
    if (this.disposed) return false;
    let candidate: CandidateScene;
    try {
      candidate = await prepareCandidate(this.device, bytes, options);
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : String(error);
      return false;
    }
    if (this.disposed) {
      candidate.scene.dispose();
      return false;
    }

    const previous = this.active;
    this.active = candidate;
    this.lastError = undefined;
    if (previous) {
      try {
        await this.device.queue.onSubmittedWorkDone();
      } catch {
        // Queue completion may reject during device loss. The old device resources
        // are still retired because no further commands can safely use them.
      }
      previous.scene.dispose();
    }
    return true;
  }

  dispose(): Promise<void> {
    if (this.disposal) return this.disposal;
    this.disposed = true;
    this.disposal = (async() => {
      await this.replacementTail;
      const previous = this.active;
      this.active = undefined;
      if (previous) {
        try { await this.device.queue.onSubmittedWorkDone(); } catch { /* cleanup after device loss */ }
        previous.scene.dispose();
      }
    })();
    return this.disposal;
  }
}

/** Create an animated, replaceable, bounded multi-emitter scene owner. */
export async function createTerraGltfParticleEmitterRuntime(
  device: GPUDevice,
  bytes: ArrayBuffer | Uint8Array,
  options: TerraGltfParticleEmitterRuntimeOptions = {},
): Promise<TerraGltfParticleEmitterRuntime> {
  const runtime = new TerraGltfParticleEmitterRuntimeImpl(device, options);
  await runtime.replaceGLB(bytes, options);
  return runtime;
}
