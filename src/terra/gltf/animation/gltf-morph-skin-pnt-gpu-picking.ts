import type {
  GltfGpuMorphSkinPntDrawBuffers,
  GltfGpuMorphSkinPntFrame,
  GltfGpuMorphSkinPntInstance,
} from './gltf-morph-skin-pnt.ts';
import type { GltfMorphSkinPntScenePose } from './gltf-morph-skin-pnt-animation.ts';
import type { GltfGpuMorphPntPassSetup } from './gltf-morph-pnt-fail-closed.ts';

const READBACK_BYTES_PER_ROW = 256;
const READBACK_BYTES = READBACK_BYTES_PER_ROW;

export interface GltfMorphSkinPntGpuPickStamp {
  readonly sceneGeneration: number;
  readonly frameId: number;
}

export interface GltfMorphSkinPntGpuPickItem {
  readonly key: string;
  /** ID zero is reserved for a miss/cleared pixel. */
  readonly objectId: number;
  /** This pass matches the current narrow OPAQUE PNT viewer subset. */
  readonly alphaMode: 'OPAQUE';
  readonly instance: GltfGpuMorphSkinPntInstance;
  /** Immutable pose captured for the visible frame. */
  readonly pose: GltfMorphSkinPntScenePose;
  readonly modelMatrix: ArrayLike<number>;
  readonly setupPickDrawState: (
    pass: GltfGpuMorphPntPassSetup,
    buffers: GltfGpuMorphSkinPntDrawBuffers,
    context: GltfMorphSkinPntGpuPickDrawContext,
  ) => void;
}

export interface GltfMorphSkinPntGpuPickDrawContext {
  readonly key: string;
  readonly objectId: number;
  /** Crop*viewProjection so the requested source pixel is the 1×1 target center. */
  readonly viewProjection: Float32Array;
  readonly modelMatrix: Float32Array;
}

export interface GltfMorphSkinPntGpuPickerOptions {
  readonly device: GPUDevice;
  /** Current viewer stamp; completions from any earlier scene/frame are stale. */
  readonly getCurrentStamp: () => GltfMorphSkinPntGpuPickStamp;
}

export type GltfMorphSkinPntGpuPickResult =
  | { readonly status: 'hit'; readonly objectId: number; readonly sceneGeneration: number; readonly frameId: number }
  | { readonly status: 'miss'; readonly sceneGeneration: number; readonly frameId: number }
  | { readonly status: 'stale'; readonly sceneGeneration: number; readonly frameId: number }
  | { readonly status: 'device-lost'; readonly sceneGeneration: number; readonly frameId: number }
  | { readonly status: 'disposed'; readonly sceneGeneration: number; readonly frameId: number }
  | { readonly status: 'busy'; readonly sceneGeneration: number; readonly frameId: number };

interface LossCell {
  lost: boolean;
  disposed: boolean;
  wake: ((status: 'device-lost' | 'disposed') => void) | undefined;
}

function safeStamp(value: GltfMorphSkinPntGpuPickStamp, label: string): GltfMorphSkinPntGpuPickStamp {
  if (!value || !Number.isSafeInteger(value.sceneGeneration) || value.sceneGeneration < 0 ||
      !Number.isSafeInteger(value.frameId) || value.frameId < 0) {
    throw new TypeError(label + ' must contain non-negative safe sceneGeneration and frameId');
  }
  return Object.freeze({ sceneGeneration: value.sceneGeneration, frameId: value.frameId });
}

function sameStamp(a: GltfMorphSkinPntGpuPickStamp, b: GltfMorphSkinPntGpuPickStamp): boolean {
  return a.sceneGeneration === b.sceneGeneration && a.frameId === b.frameId;
}

function f32Matrix(values: ArrayLike<number>, label: string): Float32Array {
  if (values === null || values === undefined || values.length !== 16) {
    throw new TypeError(label + ' must contain 16 values');
  }
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = Number(values[index]);
    const packed = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(packed)) {
      throw new RangeError(label + ' must contain finite Float32 values');
    }
    result[index] = packed;
  }
  return result;
}

function multiplyColumnMajor(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;
      for (let index = 0; index < 4; index += 1) {
        sum += a[index * 4 + row]! * b[column * 4 + index]!;
      }
      const packed = Math.fround(sum);
      if (!Number.isFinite(packed)) throw new RangeError('cropped pick viewProjection exceeds finite Float32 range');
      result[column * 4 + row] = packed;
    }
  }
  return result;
}

/**
 * Crop a camera clip-space projection to one source viewport pixel. WebGPU's
 * top-left viewport origin and [0,1] depth range are preserved. A 1×1 ID/depth
 * pass can then test exactly that pixel without rendering a full-size pick map.
 */
export function cropGltfMorphSkinPntPickViewProjection(
  viewProjection: ArrayLike<number>,
  pixelX: number,
  pixelY: number,
  viewportWidth: number,
  viewportHeight: number,
): Float32Array {
  const vp = f32Matrix(viewProjection, 'viewProjection');
  if (!Number.isSafeInteger(viewportWidth) || viewportWidth < 1 ||
      !Number.isSafeInteger(viewportHeight) || viewportHeight < 1 ||
      !Number.isSafeInteger(pixelX) || !Number.isSafeInteger(pixelY) ||
      pixelX < 0 || pixelX >= viewportWidth || pixelY < 0 || pixelY >= viewportHeight) {
    throw new RangeError('pick pixel must be an integer inside a positive viewport');
  }
  // One source pixel spans 2 / viewportSize in NDC; expand it to [-1, 1].
  const scaleX = Math.fround(viewportWidth);
  const scaleY = Math.fround(viewportHeight);
  const centerX = Math.fround(((pixelX + 0.5) * 2) / viewportWidth - 1);
  const centerY = Math.fround(1 - ((pixelY + 0.5) * 2) / viewportHeight);
  const crop = new Float32Array([
    scaleX, 0, 0, 0,
    0, scaleY, 0, 0,
    0, 0, 1, 0,
    Math.fround(-centerX * scaleX), Math.fround(-centerY * scaleY), 0, 1,
  ]);
  return multiplyColumnMajor(crop, vp);
}

async function createOwnedResources(device: GPUDevice): Promise<{
  idTexture: GPUTexture;
  depthTexture: GPUTexture;
  readback: GPUBuffer;
}> {
  const made: Array<{ destroy(): void }> = [];
  let validationOpen = false;
  let oomOpen = false;
  const popOwned = async (): Promise<unknown[]> => {
    const pending: Promise<GPUError | null>[] = [];
    const pop = (): void => {
      try {
        pending.push(device.popErrorScope());
      } catch (error) {
        pending.push(Promise.reject(error));
      }
    };
    if (validationOpen) { validationOpen = false; pop(); }
    if (oomOpen) { oomOpen = false; pop(); }
    return Promise.all(pending);
  };
  try {
    device.pushErrorScope('out-of-memory');
    oomOpen = true;
    try {
      device.pushErrorScope('validation');
      validationOpen = true;
    } catch (error) {
      await popOwned().catch(() => []);
      throw error;
    }
    const idTexture = device.createTexture({
      label: 'morph-skin one-pixel pick ID',
      size: [1, 1, 1],
      format: 'r32uint',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    made.push(idTexture);
    const depthTexture = device.createTexture({
      label: 'morph-skin one-pixel pick depth',
      size: [1, 1, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    made.push(depthTexture);
    const readback = device.createBuffer({
      label: 'morph-skin one-pixel pick readback',
      size: READBACK_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    made.push(readback);
    const errors = await popOwned();
    if (errors.some(error => error !== null)) {
      const error = errors.find(value => value !== null);
      throw new Error('GPU pick target allocation failed: ' + (error instanceof Error ? error.message : String(error)));
    }
    return { idTexture, depthTexture, readback };
  } catch (error) {
    await popOwned().catch(() => []);
    for (const resource of [...made].reverse()) {
      try { resource.destroy(); } catch { /* rollback remaining allocations */ }
    }
    throw new Error(error instanceof Error ? error.message : String(error));
  }
}

/**
 * On-demand one-pixel GPU picker for caller-planned OPAQUE morph→skin P/N/T
 * items. It owns exactly two 1×1 textures and one 256-byte MAP_READ staging
 * buffer. It never reads back during a frame unless pick() is explicitly called.
 *
 * Caller provides the exact already-visible pose/frame stamp, object ID,
 * per-item pipeline/uniform setup, source viewport dimensions and cursor pixel.
 * Each pick computes/encodes PNT once per item, draws through that same
 * instance's current fail-closed indirect args into R32Uint+depth32float, copies
 * one integer texel and submits once. Pipeline setup must output context.objectId
 * as a u32 fragment color and use the cropped viewProjection plus modelMatrix.
 *
 * This is a standalone OPAQUE ID/depth pass. It does not perform alpha-tested
 * or transparent picking, own material/index buffers, or draw the viewer color
 * pass. Each item callback must bind per-item uniform storage or a unique dynamic
 * offset; rewriting one shared uniform buffer for several items before submission
 * would make them all use the last ID/transform. Only one request/map can be in
 * flight; a newer scene/frame invalidates the returned result, and device
 * loss/dispose blocks future draws.
 */
export class GltfMorphSkinPntGpuPicker {
  private readonly device: GPUDevice;
  private readonly getCurrentStamp: () => GltfMorphSkinPntGpuPickStamp;
  private readonly idTexture: GPUTexture;
  private readonly depthTexture: GPUTexture;
  private readonly readback: GPUBuffer;
  private readonly lossCell: LossCell;
  private busy = false;
  private resolveWake: ((status: 'stale' | 'device-lost' | 'disposed') => void) | undefined;
  private mapPromise: Promise<number> | undefined;

  private constructor(
    options: GltfMorphSkinPntGpuPickerOptions,
    resources: { idTexture: GPUTexture; depthTexture: GPUTexture; readback: GPUBuffer },
  ) {
    this.device = options.device;
    this.getCurrentStamp = options.getCurrentStamp;
    this.idTexture = resources.idTexture;
    this.depthTexture = resources.depthTexture;
    this.readback = resources.readback;
    this.lossCell = { lost: false, disposed: false, wake: undefined };
    const weak = new WeakRef(this.lossCell);
    void this.device.lost.then(() => {
      const state = weak.deref();
      if (!state || state.lost || state.disposed) return;
      state.lost = true;
      state.wake?.('device-lost');
    }, () => {
      const state = weak.deref();
      if (!state || state.lost || state.disposed) return;
      state.lost = true;
      state.wake?.('device-lost');
    });
  }

  static async create(options: GltfMorphSkinPntGpuPickerOptions): Promise<GltfMorphSkinPntGpuPicker> {
    if (!options?.device || typeof options.getCurrentStamp !== 'function') {
      throw new TypeError('pick device and current-stamp provider are required');
    }
    const resources = await createOwnedResources(options.device);
    return new GltfMorphSkinPntGpuPicker(options, resources);
  }

  /**
   * Render one 1×1 ID/depth pass and asynchronously read the ID only on demand.
   * viewportWidth/Height describe the source screen pixel grid; x/y use a
   * top-left origin.
   */
  async pick(request: {
    readonly stamp: GltfMorphSkinPntGpuPickStamp;
    readonly viewProjection: ArrayLike<number>;
    readonly pixelX: number;
    readonly pixelY: number;
    readonly viewportWidth: number;
    readonly viewportHeight: number;
    readonly items: readonly GltfMorphSkinPntGpuPickItem[];
  }): Promise<GltfMorphSkinPntGpuPickResult> {
    const stamp = safeStamp(request?.stamp, 'pick stamp');
    if (this.lossCell.disposed) return { status: 'disposed', ...stamp };
    if (this.lossCell.lost) return { status: 'device-lost', ...stamp };
    if (this.busy) return { status: 'busy', ...stamp };
    const current = safeStamp(this.getCurrentStamp(), 'current viewer stamp');
    if (!sameStamp(stamp, current)) return { status: 'stale', ...stamp };
    if (!Array.isArray(request.items) || request.items.length < 1 || request.items.length > 4096) {
      throw new RangeError('pick items must contain between 1 and 4096 instances');
    }
    const crop = cropGltfMorphSkinPntPickViewProjection(
      request.viewProjection,
      request.pixelX,
      request.pixelY,
      request.viewportWidth,
      request.viewportHeight,
    );
    const keys = new Set<string>();
    const ids = new Set<number>();
    let expectedPose: GltfMorphSkinPntScenePose | undefined;
    const records: Array<{
      item: GltfMorphSkinPntGpuPickItem;
      model: Float32Array;
      frame: GltfGpuMorphSkinPntFrame;
    }> = [];
    this.busy = true;
    let renderPass: GPURenderPassEncoder | undefined;
    let submitted = false;
    let mapResult: Promise<number> | undefined;
    try {
      for (const item of request.items) {
        if (!item || typeof item.key !== 'string' || item.key.length === 0 ||
            !Number.isSafeInteger(item.objectId) || item.objectId < 1 || item.objectId > 0xffffffff ||
            item.alphaMode !== 'OPAQUE' || typeof item.setupPickDrawState !== 'function') {
          throw new TypeError('pick item must be a unique OPAQUE morph-skin instance with a u32 object ID and setup callback');
        }
        if (keys.has(item.key) || ids.has(item.objectId)) throw new RangeError('pick keys and object IDs must be unique');
        keys.add(item.key);
        ids.add(item.objectId);
        const pose = item.pose;
        if (!pose || !Number.isFinite(pose.timeSeconds) || !Number.isSafeInteger(pose.animationIndex) ||
            !Number.isSafeInteger(pose.targetCount) || pose.weights.length !== item.instance.targetCount ||
            pose.targetCount !== item.instance.targetCount) {
          throw new TypeError('pick items must carry a valid current morph-skin pose');
        }
        if (expectedPose && (pose.animationIndex !== expectedPose.animationIndex ||
            pose.timeSeconds !== expectedPose.timeSeconds)) {
          throw new RangeError('all pick items must use the same animation clip and frame time');
        }
        expectedPose ??= pose;
        const model = f32Matrix(item.modelMatrix, 'modelMatrix for ' + item.key);
        const frame = item.instance.beginFrame(pose.weights, pose.jointMatrices);
        records.push({ item, model, frame });
      }

      const encoder = this.device.createCommandEncoder({ label: 'morph-skin on-demand one-pixel GPU pick' });
      for (const record of records) record.frame.encode(encoder);
      renderPass = encoder.beginRenderPass({
        label: 'morph-skin one-pixel integer ID/depth pass',
        colorAttachments: [{
          view: this.idTexture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
        depthStencilAttachment: {
          view: this.depthTexture.createView(),
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          depthClearValue: 1,
        },
      });
      for (const record of records) {
        const context = Object.freeze({
          key: record.item.key,
          objectId: record.item.objectId,
          viewProjection: crop,
          modelMatrix: record.model,
        });
        record.frame.draw(renderPass, (pass, buffers) =>
          record.item.setupPickDrawState(pass, buffers, context));
      }
      renderPass.end();
      renderPass = undefined;
      encoder.copyTextureToBuffer(
        { texture: this.idTexture },
        { buffer: this.readback, bytesPerRow: READBACK_BYTES_PER_ROW, rowsPerImage: 1 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      this.device.queue.submit([encoder.finish()]);
      submitted = true;
      for (const record of records) record.frame.commit();

      const wake = new Promise<'stale' | 'device-lost' | 'disposed'>(resolve => {
        this.resolveWake = resolve;
        this.lossCell.wake = resolve;
      });
      mapResult = this.readback.mapAsync(GPUMapMode.READ).then(() => {
        if (this.readback.mapState !== 'mapped') throw new Error('pick staging buffer did not map');
        try {
          const view = new DataView(this.readback.getMappedRange());
          return view.getUint32(0, true);
        } finally {
          if (this.readback.mapState === 'mapped') this.readback.unmap();
        }
      });
      this.mapPromise = mapResult;
      void mapResult.then(
        () => this.finishMapping(mapResult!),
        () => this.finishMapping(mapResult!),
      );
      const settled = mapResult.then(
        id => ({ kind: 'id' as const, id }),
        error => ({ kind: 'error' as const, error }),
      );
      const winner = await Promise.race([
        settled,
        wake.then(status => ({ kind: 'status' as const, status })),
      ]);
      if (winner.kind === 'status') return { status: winner.status, ...stamp };
      if (winner.kind === 'error') {
        if (this.lossCell.disposed) return { status: 'disposed', ...stamp };
        if (this.lossCell.lost) return { status: 'device-lost', ...stamp };
        throw winner.error;
      }
      const now = safeStamp(this.getCurrentStamp(), 'current viewer stamp');
      if (!sameStamp(stamp, now)) return { status: 'stale', ...stamp };
      return winner.id === 0
        ? { status: 'miss', ...stamp }
        : { status: 'hit', objectId: winner.id, ...stamp };
    } catch (error) {
      if (renderPass) {
        try { renderPass.end(); } catch { /* discard any partial frame below */ }
      }
      if (!submitted) {
        for (const record of [...records].reverse()) {
          try { record.frame.cancel(); } catch { /* cancel remaining instance tokens */ }
        }
      }
      this.busy = false;
      throw error;
    } finally {
      if (!mapResult) this.busy = false;
    }
  }

  /** Wake the current caller promptly after a scene/frame change; its GPU map still drains before reuse. */
  invalidatePending(): void {
    this.resolveWake?.('stale');
  }

  dispose(): void {
    if (this.lossCell.disposed) return;
    this.lossCell.disposed = true;
    this.resolveWake?.('disposed');
    this.lossCell.wake = undefined;
    try { this.idTexture.destroy(); } catch { /* continue releasing owned resources */ }
    try { this.depthTexture.destroy(); } catch { /* continue releasing owned resources */ }
    try { this.readback.destroy(); } catch { /* mapping is now cancelled or rejected */ }
    if (!this.mapPromise) this.busy = false;
  }

  private finishMapping(map: Promise<number>): void {
    if (this.mapPromise !== map) return;
    this.mapPromise = undefined;
    this.resolveWake = undefined;
    this.lossCell.wake = undefined;
    this.busy = false;
  }
}
