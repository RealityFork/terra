import type { GltfTextureTransformDocument } from '../../gltf/materials/gltf-texture-transform.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import {
  prepareViewerCsmMaskCasters,
  type ViewerCsmPreparedMaskCasters,
} from './viewer-csm-mask-casters.ts';
import {
  createViewerCsmMaskDepthEncoder,
  type ViewerCsmMaskDepthEncoder,
  type ViewerCsmMaskDepthOptions,
  type ViewerCsmMaskTextureBinding,
  type ViewerCsmMaskTextureResolver,
} from './viewer-csm-mask-depth.ts';
import type { CascadedShadowExtraCasterEncoder } from '../../lighting/shadows/cascaded-shadow-gpu.ts';

export type ViewerCsmMaskSceneState =
  | 'empty'
  | 'loading'
  | 'ready'
  | 'failed'
  | 'device-lost'
  | 'disposed';

/**
 * Scene data and GPU texture resources borrowed by the MASK depth encoder.
 * The resolver must return the same baseColor view/sampler used by the selected
 * scene's normal material path. It must reject missing/unsupported textures;
 * only textureIndex=null may resolve to the caller's explicit white fallback.
 */
export interface ViewerCsmMaskSceneSource {
  readonly scene: StaticSceneGLB;
  readonly document: GltfTextureTransformDocument;
  readonly resolveTexture: ViewerCsmMaskTextureResolver;
  /** Releases the selected scene's texture cache and decoded image ownership. */
  dispose(): void;
}

export type ViewerCsmMaskSceneLoader =
  (signal: AbortSignal) => Promise<ViewerCsmMaskSceneSource>;

export interface ViewerCsmMaskSceneLifecycleOptions {
  readonly device: GPUDevice;
  readonly lightMatrixBindGroupLayout: GPUBindGroupLayout;
  /** Must match the constant and slope depth bias used by the active CSM maps. */
  readonly depthOptions?: ViewerCsmMaskDepthOptions;
  /** Test seam; production uses prepareViewerCsmMaskCasters. */
  readonly prepare?: (
    scene: StaticSceneGLB,
    document: GltfTextureTransformDocument,
  ) => ViewerCsmPreparedMaskCasters;
  /** Test seam; production creates the WebGPU MASK depth encoder. */
  readonly createEncoder?: (
    device: GPUDevice,
    layout: GPUBindGroupLayout,
    prepared: ViewerCsmPreparedMaskCasters,
    resolveTexture: ViewerCsmMaskTextureResolver,
    depthOptions: ViewerCsmMaskDepthOptions,
  ) => Promise<ViewerCsmMaskDepthEncoder>;
}

interface ActiveMaskScene {
  readonly generation: number;
  readonly source: ViewerCsmMaskSceneSource;
  readonly encoder: ViewerCsmMaskDepthEncoder | undefined;
  readonly hasMaskDraws: boolean;
}

function memoizeTextureResolver(resolve: ViewerCsmMaskTextureResolver): ViewerCsmMaskTextureResolver {
  const cache = new Map<number | null, ViewerCsmMaskTextureBinding>();
  return (index) => {
    if (cache.has(index)) return cache.get(index)!;
    const binding = resolve(index);
    if (!binding || binding.view === null || binding.view === undefined ||
        binding.sampler === null || binding.sampler === undefined) {
      throw new Error(index === null
        ? 'MASK white fallback must provide a texture view and sampler'
        : 'MASK texture ' + index + ' did not resolve to a texture view and sampler');
    }
    cache.set(index, binding);
    return binding;
  };
}

/**
 * Owns the asynchronous selected-scene → MASK preparation → encoder setup
 * transaction. It does not own CSM maps or the source scene's texture cache.
 * During loading/failure/device loss it exposes no MASK callback, so a MASK
 * primitive cannot silently fall through to the baseline OPAQUE caster path.
 *
 * Replacement/disposal waits for prior queue submissions before disposing an
 * active encoder and its borrowed scene textures. A stale loader or encoder
 * result is discarded without becoming visible.
 */
export class ViewerCsmMaskSceneLifecycle {
  private readonly device: GPUDevice;
  private readonly matrixLayout: GPUBindGroupLayout;
  private readonly prepare: NonNullable<ViewerCsmMaskSceneLifecycleOptions['prepare']>;
  private readonly createEncoder: NonNullable<ViewerCsmMaskSceneLifecycleOptions['createEncoder']>;
  private readonly depthOptions: ViewerCsmMaskDepthOptions;
  private stateValue: ViewerCsmMaskSceneState = 'empty';
  private errorValue: unknown;
  private generation = 0;
  private lost = false;
  private disposed = false;
  private active: ActiveMaskScene | undefined;
  private pendingAbort: AbortController | undefined;
  private disposePromise: Promise<void> | undefined;
  private readonly cleanupTasks = new Set<Promise<void>>();

  constructor(options: ViewerCsmMaskSceneLifecycleOptions) {
    this.device = options.device;
    this.matrixLayout = options.lightMatrixBindGroupLayout;
    this.prepare = options.prepare ?? prepareViewerCsmMaskCasters;
    const depthOptions = Object.freeze({
      depthBias: options.depthOptions?.depthBias ?? 0,
      depthBiasSlopeScale: options.depthOptions?.depthBiasSlopeScale ?? 0,
    });
    this.createEncoder = options.createEncoder ?? ((device, layout, prepared, resolveTexture, encoderDepthOptions) =>
      createViewerCsmMaskDepthEncoder(device, layout, prepared, resolveTexture, encoderDepthOptions));
    this.depthOptions = depthOptions;
    void this.device.lost.then(() => this.handleDeviceLoss(), () => this.handleDeviceLoss());
  }

  get state(): ViewerCsmMaskSceneState { return this.stateValue; }
  get error(): unknown { return this.errorValue; }
  get generationId(): number { return this.generation; }
  get hasMaskDraws(): boolean { return this.active?.hasMaskDraws ?? false; }
  /** Submit CSM only when scene MASK coverage is known complete; false means disable CSM or report missing shadows. */
  get canSubmitCsmFrame(): boolean { return this.stateValue === 'ready' && !this.lost && !this.disposed; }

  /**
   * A callback for ViewerCsmController.submitFrame. It is absent until a
   * selected scene with MASK draws has completed setup. Captured callbacks
   * become invalid immediately when selection changes.
   */
  get encodeAdditionalCasters(): CascadedShadowExtraCasterEncoder | undefined {
    const current = this.active;
    if (!current?.hasMaskDraws || !current.encoder) return undefined;
    const encoder = current.encoder;
    return (pass, matrixGroup, cascadeIndex) => {
      if (this.active !== current || this.generation !== current.generation || this.lost || this.disposed) {
        throw new Error('MASK scene callback was invalidated before depth encoding');
      }
      encoder.encode(pass, matrixGroup);
    };
  }

  async selectScene(loader: ViewerCsmMaskSceneLoader): Promise<boolean> {
    this.assertUsable();
    if (typeof loader !== 'function') throw new TypeError('MASK scene loader must be a function');

    const token = ++this.generation;
    const previousAbort = this.pendingAbort;
    this.pendingAbort = undefined;
    const previous = this.active;
    this.active = undefined;
    this.errorValue = undefined;
    this.stateValue = 'loading';

    const abort = new AbortController();
    this.pendingAbort = abort;
    this.retire(previous);
    // Abort listeners run synchronously and may start a newer selection. The
    // current refs/generation are already published before that reentrant call.
    previousAbort?.abort();
    if (!this.isCurrent(token, abort.signal)) return false;

    let source: ViewerCsmMaskSceneSource | undefined;
    let sourceDisposed = false;
    let encoder: ViewerCsmMaskDepthEncoder | undefined;
    const disposeSource = () => {
      if (sourceDisposed || !source) return;
      sourceDisposed = true;
      try { source.dispose(); } catch { /* Keep failed/stale scene cleanup best-effort. */ }
    };

    try {
      source = await loader(abort.signal);
      if (!this.isCurrent(token, abort.signal)) {
        disposeSource();
        return false;
      }
      if (!source || typeof source !== 'object' || typeof source.dispose !== 'function' ||
          typeof source.resolveTexture !== 'function') {
        throw new TypeError('MASK loader must return scene data, a texture resolver, and dispose()');
      }
      const prepared = this.prepare(source.scene, source.document);
      if (!prepared || !Array.isArray(prepared.draws)) {
        throw new TypeError('MASK preparation returned an invalid caster set');
      }
      const hasMaskDraws = prepared.draws.length > 0;
      if (hasMaskDraws) {
        const cachedResolver = memoizeTextureResolver(source.resolveTexture);
        encoder = await this.createEncoder(this.device, this.matrixLayout, prepared, cachedResolver, this.depthOptions);
      }

      if (!this.isCurrent(token, abort.signal)) {
        try { encoder?.dispose(); } catch { /* stale setup cannot be committed */ }
        disposeSource();
        return false;
      }
      if (hasMaskDraws && !encoder) {
        throw new Error('MASK encoder setup returned no encoder for prepared MASK draws');
      }

      this.active = Object.freeze({ generation: token, source, encoder, hasMaskDraws });
      source = undefined;
      encoder = undefined;
      this.stateValue = 'ready';
      return true;
    } catch (error) {
      try { encoder?.dispose(); } catch { /* preserve setup failure */ }
      disposeSource();
      if (this.isCurrent(token, abort.signal)) {
        this.errorValue = error;
        this.stateValue = this.lost ? 'device-lost' : 'failed';
      }
      return false;
    } finally {
      if (this.pendingAbort === abort) this.pendingAbort = undefined;
    }
  }

  /** Invalidate the selected scene immediately and release it after prior GPU work. */
  clear(): Promise<void> {
    if (this.disposed) return Promise.resolve();
    ++this.generation;
    const previousAbort = this.pendingAbort;
    this.pendingAbort = undefined;
    const previous = this.active;
    this.active = undefined;
    this.errorValue = undefined;
    if (!this.lost) this.stateValue = 'empty';
    const task = this.retire(previous);
    // Abort only after refs and state no longer point at this request.
    previousAbort?.abort();
    return task ?? Promise.resolve();
  }

  /** Dispose is idempotent; late async results self-dispose when they resolve. */
  dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    if (this.disposed) return Promise.resolve();
    this.disposed = true;
    ++this.generation;
    const previousAbort = this.pendingAbort;
    this.pendingAbort = undefined;
    const previous = this.active;
    this.active = undefined;
    this.stateValue = 'disposed';
    this.errorValue = undefined;
    this.retire(previous);
    const disposal = Promise.all([...this.cleanupTasks]).then(() => undefined);
    this.disposePromise = disposal;
    // Set the shared promise and invalidated state before sync abort listeners run.
    previousAbort?.abort();
    return disposal;
  }

  private isCurrent(token: number, signal: AbortSignal): boolean {
    return !this.disposed && !this.lost && !signal.aborted && token === this.generation;
  }

  private assertUsable(): void {
    if (this.disposed) throw new Error('MASK scene lifecycle is disposed');
    if (this.lost) throw new Error('MASK scene lifecycle device is lost');
  }

  private handleDeviceLoss(): void {
    if (this.lost || this.disposed) return;
    this.lost = true;
    ++this.generation;
    const previousAbort = this.pendingAbort;
    this.pendingAbort = undefined;
    const previous = this.active;
    this.active = undefined;
    this.stateValue = 'device-lost';
    this.errorValue = new Error('GPU device was lost while MASK scene resources were active');
    this.retire(previous);
    previousAbort?.abort();
  }

  private retire(scene: ActiveMaskScene | undefined): Promise<void> | undefined {
    if (!scene) return undefined;
    let task: Promise<void>;
    task = (async () => {
      if (!this.lost) {
        try { await this.device.queue.onSubmittedWorkDone(); } catch { /* disposal must proceed after device loss */ }
      }
      try { scene.encoder?.dispose(); } catch { /* cleanup remaining source ownership */ }
      try { scene.source.dispose(); } catch { /* source disposal is best-effort */ }
    })().finally(() => this.cleanupTasks.delete(task));
    this.cleanupTasks.add(task);
    return task;
  }
}
