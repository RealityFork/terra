import { parseGLB } from '../glb.ts';
import { adaptGltfPunctualLights, type PreparedWorldMatrices } from './gltf-punctual-light-adapter.ts';
import {
  createGltfPunctualLightGpuBuffer,
  type TerraGltfPunctualLightGpuBuffer,
} from './gltf-punctual-light-gpu.ts';
import { KHR_LIGHTS_PUNCTUAL, parseGltfPunctualLights } from './gltf-punctual-lights.ts';
import { parseAnimatedSceneGLB, type AnimatedSceneGLB, type StaticSceneGLB } from '../gltf-static-scene.ts';

/**
 * Standalone integration seam for static mesh data and optional core TRS clips in
 * one selected GLB scene. Create once when the scene is loaded; the caller owns clip
 * playback and calls updateFrame after transforms each frame. When it returns
 * "punctual-direct", pass its lights buffer to the renderer-facing pipeline selector.
 * When it returns "fallback", draw through the caller's existing fallback pipeline.
 * Recreate this owner on scene replacement and dispose it on clear/unload/device swap.
 * It does not choose viewer modes, evaluate animation, upload geometry, or render.
 */

export type TerraPunctualLightSceneControllerStatus =
  | 'direct-ready'
  | 'fallback'
  | 'device-lost'
  | 'disposed';

export interface TerraPunctualLightSceneControllerOptions {
  /** Select the source glTF scene. Defaults to its declared/default scene. */
  readonly sceneIndex?: number;
  /** Hard fail-closed cap; excess bindings are never truncated. Defaults to 256. */
  readonly maxLights?: number;
}
export interface TerraPunctualLightSceneFrameOptions {
  /** False while the caller is in a mode that cannot use this direct-light pipeline. */
  readonly directLightingEligible?: boolean;
  /** Caller-provided explanation such as "shadow pipeline active". */
  readonly fallbackReason?: string;
  /**
   * Current world matrices in glTF node-index order from the caller's evaluated scene.
   * Pass these when the rendered scene has its own animation owner; this prevents a
   * separately parsed controller scene from silently retaining stale light transforms.
   */
  readonly worldMatrices?: PreparedWorldMatrices;
}
export interface TerraPunctualLightSceneFrame {
  readonly mode: 'punctual-direct' | 'fallback';
  readonly status: TerraPunctualLightSceneControllerStatus;
  readonly reason?: string;
  readonly lights?: TerraGltfPunctualLightGpuBuffer;
  /** True only when this frame uploaded changed node transforms to the light buffer. */
  readonly uploaded: boolean;
}
export interface TerraPunctualLightSceneController {
  /** Parsed mesh, materials, selected scene, and core TRS animation clips. */
  readonly importedScene?: AnimatedSceneGLB;
  readonly status: TerraPunctualLightSceneControllerStatus;
  readonly reason?: string;
  /** Includes the initial buffer upload and later transform-driven updates. */
  readonly uploadCount: number;
  /** Existing GPU buffer used by the renderer-facing pipeline, if available. */
  readonly lightBuffer?: TerraGltfPunctualLightGpuBuffer;
  /**
   * Re-read current node world matrices and update the GPU storage buffer only when a
   * selected light-node matrix changed. Caller updates transforms through the imported
   * Terra Nodes first (including its own animation/TRS evaluation). Do not update the
   * returned GPU buffer directly; this controller owns its contents. Device and queue
   * ownership must match the renderer that binds the returned lightBuffer.
   */
  updateFrame(options?: TerraPunctualLightSceneFrameOptions): TerraPunctualLightSceneFrame;
  /** Release the owned light buffer after queued work completes. Idempotent. */
  dispose(): Promise<void>;
}

interface ControllerState {
  importedScene?: AnimatedSceneGLB;
  lightBuffer?: TerraGltfPunctualLightGpuBuffer;
  lightNodeIndices: number[];
  lastMatrices: Map<number, Float32Array>;
  status: TerraPunctualLightSceneControllerStatus;
  reason?: string;
  uploadCount: number;
  disposePromise?: Promise<void>;
}

function asDocument(bytes: ArrayBuffer | Uint8Array): Record<string, unknown> {
  return structuredClone(parseGLB(bytes).json) as unknown as Record<string, unknown>;
}
function nodeRecords(document: Record<string, unknown>): Array<Record<string, unknown>> {
  if (!Array.isArray(document.nodes)) throw new Error('glTF document nodes must be an array');
  return document.nodes.map((node, index) => {
    if (node === null || typeof node !== 'object' || Array.isArray(node)) {
      throw new Error(`glTF node ${index} must be an object`);
    }
    return node as Record<string, unknown>;
  });
}

/** Keep only punctual node bindings in the selected scene; light indices stay unchanged. */
function documentForSelectedScene(
  document: Record<string, unknown>,
  importedScene: StaticSceneGLB,
): Record<string, unknown> {
  const selected = structuredClone(document) as Record<string, unknown>;
  const nodes = nodeRecords(selected);
  for (let index = 0; index < nodes.length; index += 1) {
    if (importedScene.scene.getNode(index) !== undefined) continue;
    const extensions = nodes[index]!.extensions;
    if (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions)) continue;
    const extensionObject = extensions as Record<string, unknown>;
    delete extensionObject[KHR_LIGHTS_PUNCTUAL];
    if (Object.keys(extensionObject).length === 0) delete nodes[index]!.extensions;
  }
  return selected;
}
function collectWorldMatrices(importedScene: StaticSceneGLB, nodes: readonly Record<string, unknown>[]): Array<Float32Array | undefined> {
  return Array.from({ length: nodes.length }, (_, index) => importedScene.scene.getNode(index)?.worldMatrix);
}
function matrixForNode(
  matrices: PreparedWorldMatrices,
  nodeIndex: number,
): ArrayLike<number> | undefined {
  return Array.isArray(matrices)
    ? matrices[nodeIndex]
    : (matrices as ReadonlyMap<number, ArrayLike<number>>).get(nodeIndex);
}
function snapshotMatrices(
  indices: readonly number[],
  matrices: PreparedWorldMatrices,
): Map<number, Float32Array> {
  const snapshot = new Map<number, Float32Array>();
  for (const index of indices) {
    const matrix = matrixForNode(matrices, index);
    if (matrix === undefined || matrix.length !== 16) {
      throw new Error(`missing world matrix for punctual-light node ${index}`);
    }
    const copy = new Float32Array(16);
    for (let component = 0; component < 16; component += 1) {
      const value = matrix[component];
      if (value === undefined || !Number.isFinite(value)) {
        throw new Error(`punctual-light node ${index} world matrix must be finite`);
      }
      copy[component] = value;
    }
    snapshot.set(index, copy);
  }
  return snapshot;
}
function matricesEqual(left: ReadonlyMap<number, Float32Array>, right: ReadonlyMap<number, Float32Array>): boolean {
  if (left.size !== right.size) return false;
  for (const [node, a] of left) {
    const b = right.get(node);
    if (b === undefined) return false;
    for (let component = 0; component < 16; component += 1) {
      if (a[component] !== b[component]) return false;
    }
  }
  return true;
}

class TerraPunctualLightSceneControllerImpl implements TerraPunctualLightSceneController {
  private document: Record<string, unknown>;

  constructor(private readonly state: ControllerState, document: Record<string, unknown> = {}) {
    this.document = document;
  }
  get importedScene(): AnimatedSceneGLB | undefined { return this.state.importedScene; }
  get status(): TerraPunctualLightSceneControllerStatus { return this.state.status; }
  get reason(): string | undefined { return this.state.reason; }
  get uploadCount(): number { return this.state.uploadCount; }
  get lightBuffer(): TerraGltfPunctualLightGpuBuffer | undefined {
    return this.state.status === 'direct-ready' ? this.state.lightBuffer : undefined;
  }

  updateFrame(options: TerraPunctualLightSceneFrameOptions = {}): TerraPunctualLightSceneFrame {
    const fallback = (reason: string, status: TerraPunctualLightSceneControllerStatus = 'fallback'): TerraPunctualLightSceneFrame => {
      this.state.status = status;
      this.state.reason = reason;
      // Do not expose an old GPU set on fallback frames: callers must bind their
      // established fallback pipeline/group rather than accidentally sample stale light data.
      return { mode: 'fallback', status, reason, uploaded: false };
    };
    if (this.state.status === 'disposed') return fallback('punctual-light scene controller is disposed', 'disposed');
    if (this.state.lightBuffer?.status === 'device-lost') return fallback('GPU device was lost', 'device-lost');
    if (this.state.lightBuffer?.status === 'disposed') return fallback('punctual-light GPU buffer is disposed');
    if (!this.state.importedScene || !this.state.lightBuffer) {
      return fallback(this.state.reason ?? 'punctual direct-light buffer is unavailable');
    }
    if (options.directLightingEligible === false) {
      return fallback(options.fallbackReason ?? 'current viewer mode does not support this direct-light pipeline');
    }

    try {
      const nodes = nodeRecords(this.document);
      const matrices = options.worldMatrices ?? collectWorldMatrices(this.state.importedScene, nodes);
      const next = snapshotMatrices(this.state.lightNodeIndices, matrices);
      const changed = !matricesEqual(this.state.lastMatrices, next);
      const bufferNeedsRecovery = this.state.lightBuffer.error !== undefined;
      const uploaded = changed || bufferNeedsRecovery;
      if (uploaded) {
        // The production adapter validates every transformed light before queue.writeBuffer.
        this.state.lightBuffer.update(this.document, matrices);
        this.state.lastMatrices = next;
        this.state.uploadCount += 1;
      }
      this.state.status = 'direct-ready';
      this.state.reason = undefined;
      return {
        mode: 'punctual-direct',
        status: 'direct-ready',
        uploaded,
        lights: this.state.lightBuffer,
      };
    } catch (error) {
      return fallback(error instanceof Error ? error.message : String(error));
    }
  }

  dispose(): Promise<void> {
    if (this.state.disposePromise) return this.state.disposePromise;
    this.state.status = 'disposed';
    this.state.reason = 'punctual-light scene controller is disposed';
    this.state.disposePromise = (async () => {
      await this.state.lightBuffer?.dispose();
      this.state.lightBuffer = undefined;
      this.state.lastMatrices.clear();
    })();
    return this.state.disposePromise;
  }

  static async create(
    device: GPUDevice,
    bytes: ArrayBuffer | Uint8Array,
    options: TerraPunctualLightSceneControllerOptions,
  ): Promise<TerraPunctualLightSceneControllerImpl> {
    const state: ControllerState = {
      lightNodeIndices: [],
      lastMatrices: new Map(),
      status: 'fallback',
      uploadCount: 0,
    };
    let document: Record<string, unknown> = {};
    const controller = new TerraPunctualLightSceneControllerImpl(state);
    try {
      document = asDocument(bytes);
      state.importedScene = parseAnimatedSceneGLB(bytes, options.sceneIndex, {
        textureHandling: 'external',
        textureTransformHandling: 'external',
        emissiveStrengthHandling: 'external',
      });
      const nodes = nodeRecords(document);
      const selectedDocument = documentForSelectedScene(document, state.importedScene);
      const matrices = collectWorldMatrices(state.importedScene, nodes);
      const parsed = parseGltfPunctualLights(selectedDocument);
      if (!parsed.extensionSupport.canLoad) {
        throw new Error('required light extensions unsupported: ' + parsed.extensionSupport.unsupportedRequired.join(', '));
      }
      const resolvedMatrices = matrices as PreparedWorldMatrices;
      const inputs = adaptGltfPunctualLights(selectedDocument, resolvedMatrices);
      if (inputs.length === 0) {
        state.reason = 'selected scene has no node-bound punctual lights';
        controller.document = selectedDocument;
        return controller;
      }

      const maxLights = options.maxLights ?? 256;
      if (!Number.isSafeInteger(maxLights) || maxLights < 1 || maxLights > 256) {
        throw new Error('maxLights must be an integer in [1, 256]');
      }
      if (inputs.length > maxLights) {
        throw new Error(`selected scene binds ${inputs.length} lights, over limit ${maxLights}; refusing to truncate`);
      }
      state.lightNodeIndices = parsed.nodeBindings.map((binding) => binding.nodeIndex);
      state.lightBuffer = await createGltfPunctualLightGpuBuffer(device, selectedDocument, resolvedMatrices, {
        capacity: inputs.length,
      });
      state.lastMatrices = snapshotMatrices(state.lightNodeIndices, matrices);
      state.uploadCount = 1;
      state.status = 'direct-ready';
      controller.document = selectedDocument;
      return controller;
    } catch (error) {
      await state.lightBuffer?.dispose();
      state.lightBuffer = undefined;
      state.status = 'fallback';
      state.reason = error instanceof Error ? error.message : String(error);
      controller.document = document;
      return controller;
    }
  }
}

export async function createTerraPunctualLightSceneController(
  device: GPUDevice,
  bytes: ArrayBuffer | Uint8Array,
  options: TerraPunctualLightSceneControllerOptions = {},
): Promise<TerraPunctualLightSceneController> {
  if (!device || !device.limits || !device.queue) {
    const state: ControllerState = {
      lightNodeIndices: [],
      lastMatrices: new Map(),
      status: 'fallback',
      reason: 'a live GPUDevice is required',
      uploadCount: 0,
    };
    return new TerraPunctualLightSceneControllerImpl(state);
  }
  return TerraPunctualLightSceneControllerImpl.create(device, bytes, options);
}
