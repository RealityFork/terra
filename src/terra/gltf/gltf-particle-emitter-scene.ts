/**
 * Experimental GLB-scene adapter for independent GPU particle emitters attached
 * to selected glTF nodes. EXT_terra_particle_emitter is a Terra prototype
 * extension, not a Khronos glTF extension.
 *
 * Particles simulate in emitter-local coordinates. Each frame returns a copied
 * node world matrix for the renderer to apply; moving/scaling the node therefore
 * moves/scales all live particles as a rigid local-space batch. This does not
 * implement world-space detachment, collision, rendering, or a viewer path.
 */
import { parseGLB } from './glb.ts';
import { importGltfScene, type ImportedGltfScene } from './gltf-scene.ts';
import {
  createTerraParticleEmitterSimulation,
  validateTerraParticleConfig,
  validateTerraParticleStep,
  type TerraParticleEmitterSimulation,
} from '../particles/particle-gpu.ts';
import {
  validateTerraParticleEmitterConfig,
  type TerraParticleEmitterConfig,
} from '../particles/particle-emitter-config.ts';

export const TERRA_PARTICLE_EMITTER_GLTF_EXTENSION = 'EXT_terra_particle_emitter';
export const TERRA_PARTICLE_SCENE_MAX_EMITTERS = 32;
export const TERRA_PARTICLE_SCENE_MAX_TOTAL_PARTICLES = 4096;
export const TERRA_PARTICLE_SCENE_MAX_TOTAL_BUFFER_BYTES = 4 * 1024 * 1024;
export const TERRA_PARTICLE_SCENE_MAX_EMITTER_CAPACITY = 4096;

export class TerraGltfParticleEmitterSceneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraGltfParticleEmitterSceneError';
  }
}

export type TerraGltfParticleEmitterSceneStatus =
  | 'ready'
  | 'empty'
  | 'fallback'
  | 'device-lost'
  | 'disposed';

export type TerraParticleWorldMatrices =
  | ReadonlyMap<number, ArrayLike<number>>
  | readonly (ArrayLike<number> | undefined)[];

export interface TerraGltfParticleEmitterSceneOptions {
  /** Selected glTF scene; defaults to the declared/default scene. */
  readonly sceneIndex?: number;
  /** Caller may lower, but cannot raise, the hard maximum of 32 emitters. */
  readonly maxEmitters?: number;
  /** Aggregate simulation slots across selected emitters; defaults to 4096. */
  readonly maxTotalParticles?: number;
  /** Aggregate state/sample/parameter GPU buffer bytes; defaults to 4 MiB. */
  readonly maxTotalBufferBytes?: number;
}

export interface TerraGltfParticleEmitterSceneFrameOptions {
  /** Current evaluated node matrices, indexed by glTF node index. */
  readonly worldMatrices?: TerraParticleWorldMatrices;
  /** False when caller cannot render this prototype; it returns fallback without stepping. */
  readonly enabled?: boolean;
  readonly fallbackReason?: string;
}

export interface TerraGltfParticleEmitterBinding {
  readonly nodeIndex: number;
  readonly capacity: number;
  readonly batchCapacity: number;
  readonly config: TerraParticleEmitterConfig;
  /** Borrowed, controller-owned state buffer. Do not destroy it; dispose consumers before controller. */
  readonly stateBuffer: GPUBuffer;
}

export interface TerraGltfParticleEmitterFrameBinding {
  readonly nodeIndex: number;
  /** Immutable Float32 world matrix copy, column-major. */
  readonly worldMatrix: readonly number[];
  readonly stateBuffer: GPUBuffer;
  readonly capacity: number;
}

export interface TerraGltfParticleEmitterSceneFrame {
  readonly mode: 'particle-emitters' | 'fallback';
  readonly status: TerraGltfParticleEmitterSceneStatus;
  readonly reason?: string;
  readonly emitters: readonly TerraGltfParticleEmitterFrameBinding[];
}

export interface TerraGltfParticleEmitterScene {
  readonly status: TerraGltfParticleEmitterSceneStatus;
  readonly reason?: string;
  readonly importedScene?: ImportedGltfScene;
  /** Bindings are exposed only while the scene controller is ready. */
  readonly bindings: readonly TerraGltfParticleEmitterBinding[];
  /** Current per-emitter transforms; returns fallback if any required matrix is absent or invalid. */
  updateFrame(options?: TerraGltfParticleEmitterSceneFrameOptions): TerraGltfParticleEmitterSceneFrame;
  /**
   * Prevalidates every emitter, encodes each simulation in deterministic node order
   * into one command encoder, submits once, then commits all local ring cursors.
   * Synchronous encoding/submit failures abandon the frame and cancel every token.
   * Accepted GPU work is not rollbackable after asynchronous validation/device loss.
   */
  step(dt: number, spawnCounts?: ReadonlyMap<number, number>): number;
  /** Disposes every simulation owned by the scene controller; idempotent. */
  dispose(): void;
}

interface EmitterDescriptor {
  readonly nodeIndex: number;
  readonly capacity: number;
  readonly batchCapacity: number;
  readonly config: TerraParticleEmitterConfig;
}

interface LiveEmitter extends EmitterDescriptor {
  readonly simulation: TerraParticleEmitterSimulation;
  readonly binding: TerraGltfParticleEmitterBinding;
}

interface MutableSceneState {
  status: TerraGltfParticleEmitterSceneStatus;
  reason?: string;
  importedScene?: ImportedGltfScene;
  emitters: LiveEmitter[];
  disposeStarted: boolean;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function matrixForNode(matrices: TerraParticleWorldMatrices, index: number): ArrayLike<number> | undefined {
  return Array.isArray(matrices)
    ? matrices[index]
    : (matrices as ReadonlyMap<number, ArrayLike<number>>).get(index);
}

function worldMatrixSnapshot(value: ArrayLike<number> | undefined, nodeIndex: number): readonly number[] {
  if (value === undefined || value === null || value.length !== 16) {
    throw new TerraGltfParticleEmitterSceneError(`missing 4x4 world matrix for emitter node ${nodeIndex}`);
  }
  const matrix: number[] = new Array(16);
  for (let index = 0; index < 16; index += 1) {
    const component = value[index];
    if (component === undefined || !Number.isFinite(component) || !Number.isFinite(Math.fround(component))) {
      throw new TerraGltfParticleEmitterSceneError(`emitter node ${nodeIndex} matrix must be finite Float32`);
    }
    matrix[index] = Math.fround(component);
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new TerraGltfParticleEmitterSceneError(`emitter node ${nodeIndex} matrix must be affine`);
  }
  return Object.freeze(matrix);
}

function parseNodeEmitter(value: unknown, nodeIndex: number): EmitterDescriptor {
  if (!isRecord(value)) {
    throw new TerraGltfParticleEmitterSceneError(`nodes[${nodeIndex}].extensions.${TERRA_PARTICLE_EMITTER_GLTF_EXTENSION} must be an object`);
  }
  const allowedKeys = new Set(['capacity', 'batchCapacity', 'config']);
  for (const key of Object.keys(value)) {
    if (!allowedKeys.has(key)) {
      throw new TerraGltfParticleEmitterSceneError(`unknown emitter descriptor field "${key}" on node ${nodeIndex}`);
    }
  }
  const capacity = value.capacity;
  if (!Number.isSafeInteger(capacity) || (capacity as number) < 1 ||
      (capacity as number) > TERRA_PARTICLE_SCENE_MAX_EMITTER_CAPACITY) {
    throw new TerraGltfParticleEmitterSceneError(
      `emitter node ${nodeIndex} capacity must be in [1, ${TERRA_PARTICLE_SCENE_MAX_EMITTER_CAPACITY}]`,
    );
  }
  const batchCapacity = value.batchCapacity === undefined ? capacity as number : value.batchCapacity;
  if (!Number.isSafeInteger(batchCapacity) || (batchCapacity as number) < 1 ||
      (batchCapacity as number) > (capacity as number)) {
    throw new TerraGltfParticleEmitterSceneError(`emitter node ${nodeIndex} batchCapacity must be in [1, capacity]`);
  }
  let config: TerraParticleEmitterConfig;
  try {
    config = validateTerraParticleEmitterConfig(value.config);
  } catch (error) {
    throw new TerraGltfParticleEmitterSceneError(
      `emitter node ${nodeIndex} config is invalid: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  return Object.freeze({
    nodeIndex,
    capacity: capacity as number,
    batchCapacity: batchCapacity as number,
    config,
  });
}

function collectDescriptors(document: Record<string, unknown>, scene: ImportedGltfScene): EmitterDescriptor[] {
  const nodes = document.nodes;
  if (nodes === undefined) return [];
  if (!Array.isArray(nodes)) throw new TerraGltfParticleEmitterSceneError('glTF nodes must be an array');
  const descriptors: EmitterDescriptor[] = [];
  for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex += 1) {
    if (scene.getNode(nodeIndex) === undefined) continue;
    const node = nodes[nodeIndex];
    if (!isRecord(node) || node.extensions === undefined) continue;
    if (!isRecord(node.extensions)) {
      throw new TerraGltfParticleEmitterSceneError(`nodes[${nodeIndex}].extensions must be an object`);
    }
    const extension = node.extensions[TERRA_PARTICLE_EMITTER_GLTF_EXTENSION];
    if (extension !== undefined) descriptors.push(parseNodeEmitter(extension, nodeIndex));
  }
  return descriptors;
}

function validateAggregate(
  descriptors: readonly EmitterDescriptor[],
  options: TerraGltfParticleEmitterSceneOptions,
  device: GPUDevice,
): void {
  const maxEmitters = options.maxEmitters ?? TERRA_PARTICLE_SCENE_MAX_EMITTERS;
  const maxTotalParticles = options.maxTotalParticles ?? TERRA_PARTICLE_SCENE_MAX_TOTAL_PARTICLES;
  const maxTotalBufferBytes = options.maxTotalBufferBytes ?? TERRA_PARTICLE_SCENE_MAX_TOTAL_BUFFER_BYTES;
  if (!Number.isSafeInteger(maxEmitters) || maxEmitters < 0 || maxEmitters > TERRA_PARTICLE_SCENE_MAX_EMITTERS) {
    throw new TerraGltfParticleEmitterSceneError(`maxEmitters must be in [0, ${TERRA_PARTICLE_SCENE_MAX_EMITTERS}]`);
  }
  if (!Number.isSafeInteger(maxTotalParticles) || maxTotalParticles < 0 ||
      maxTotalParticles > TERRA_PARTICLE_SCENE_MAX_TOTAL_PARTICLES) {
    throw new TerraGltfParticleEmitterSceneError(
      `maxTotalParticles must be in [0, ${TERRA_PARTICLE_SCENE_MAX_TOTAL_PARTICLES}]`,
    );
  }
  if (!Number.isSafeInteger(maxTotalBufferBytes) || maxTotalBufferBytes < 0 ||
      maxTotalBufferBytes > TERRA_PARTICLE_SCENE_MAX_TOTAL_BUFFER_BYTES) {
    throw new TerraGltfParticleEmitterSceneError(
      `maxTotalBufferBytes must be in [0, ${TERRA_PARTICLE_SCENE_MAX_TOTAL_BUFFER_BYTES}]`,
    );
  }
  if (descriptors.length > maxEmitters) {
    throw new TerraGltfParticleEmitterSceneError(
      `selected scene has ${descriptors.length} particle emitters, over limit ${maxEmitters}; refusing to truncate`,
    );
  }

  let totalParticles = 0;
  let totalBytes = 0;
  for (const descriptor of descriptors) {
    validateTerraParticleConfig(descriptor.capacity, descriptor.config.seed, {
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    });
    const emitterBytes = (descriptor.capacity + descriptor.batchCapacity) * 48 + 112;
    totalParticles += descriptor.capacity;
    totalBytes += emitterBytes;
    if (!Number.isSafeInteger(totalParticles) || totalParticles > maxTotalParticles) {
      throw new TerraGltfParticleEmitterSceneError(
        `selected scene requires ${totalParticles} particle slots, over limit ${maxTotalParticles}; refusing to truncate`,
      );
    }
    if (!Number.isSafeInteger(totalBytes) || totalBytes > maxTotalBufferBytes) {
      throw new TerraGltfParticleEmitterSceneError(
        `selected scene requires ${totalBytes} GPU buffer bytes, over limit ${maxTotalBufferBytes}; refusing to truncate`,
      );
    }
  }
}

function defaultMatrices(scene: ImportedGltfScene, descriptors: readonly EmitterDescriptor[]): TerraParticleWorldMatrices {
  const matrices = new Map<number, ArrayLike<number>>();
  for (const descriptor of descriptors) {
    const node = scene.getNode(descriptor.nodeIndex);
    if (!node) throw new TerraGltfParticleEmitterSceneError(`emitter node ${descriptor.nodeIndex} is outside the selected scene`);
    matrices.set(descriptor.nodeIndex, node.worldMatrix);
  }
  return matrices;
}

function createController(state: MutableSceneState, device: GPUDevice): TerraGltfParticleEmitterScene {
  const fallbackFrame = (reason: string, status = state.status): TerraGltfParticleEmitterSceneFrame => Object.freeze({
    mode: 'fallback',
    status,
    reason,
    emitters: Object.freeze([]),
  });

  return {
    get status() { return state.status; },
    get reason() { return state.reason; },
    get importedScene() { return state.importedScene; },
    get bindings(): readonly TerraGltfParticleEmitterBinding[] {
      return state.status === 'ready'
        ? Object.freeze(state.emitters.map(emitter => emitter.binding))
        : Object.freeze([]);
    },
    updateFrame(options = {}): TerraGltfParticleEmitterSceneFrame {
      if (state.status === 'disposed') return fallbackFrame('particle emitter scene is disposed', 'disposed');
      if (state.status === 'device-lost') return fallbackFrame('GPU device was lost', 'device-lost');
      if (state.status !== 'ready') return fallbackFrame(state.reason ?? 'particle emitters are unavailable');
      if (options.enabled === false) return fallbackFrame(options.fallbackReason ?? 'particle emitter rendering is disabled', 'ready');
      try {
        const matrices = options.worldMatrices ?? defaultMatrices(state.importedScene!, state.emitters);
        const frameEmitters = state.emitters.map(emitter => Object.freeze({
          nodeIndex: emitter.nodeIndex,
          worldMatrix: worldMatrixSnapshot(matrixForNode(matrices, emitter.nodeIndex), emitter.nodeIndex),
          stateBuffer: emitter.simulation.stateBuffer,
          capacity: emitter.capacity,
        }));
        return Object.freeze({
          mode: 'particle-emitters',
          status: 'ready',
          emitters: Object.freeze(frameEmitters),
        });
      } catch (error) {
        return fallbackFrame(error instanceof Error ? error.message : String(error));
      }
    },
    step(dt: number, spawnCounts: ReadonlyMap<number, number> = new Map()): number {
      if (state.status !== 'ready') {
        throw new TerraGltfParticleEmitterSceneError(
          state.reason ?? `particle emitter scene is ${state.status}`,
        );
      }
      if (spawnCounts === null || typeof spawnCounts !== 'object' ||
          typeof spawnCounts.keys !== 'function' || typeof spawnCounts.get !== 'function') {
        throw new TerraGltfParticleEmitterSceneError('spawnCounts must be a ReadonlyMap keyed by glTF node index');
      }
      for (const nodeIndex of spawnCounts.keys()) {
        if (!state.emitters.some(emitter => emitter.nodeIndex === nodeIndex)) {
          throw new TerraGltfParticleEmitterSceneError(`no particle emitter is attached to node ${nodeIndex}`);
        }
      }
      const plan = state.emitters.map(emitter => {
        const spawnCount = spawnCounts.get(emitter.nodeIndex) ?? 0;
        if (!Number.isSafeInteger(spawnCount) || spawnCount < 0 || spawnCount > emitter.batchCapacity) {
          throw new TerraGltfParticleEmitterSceneError(
            `spawn count for node ${emitter.nodeIndex} must be in [0, batchCapacity]`,
          );
        }
        validateTerraParticleStep(dt, spawnCount, emitter.capacity);
        return { emitter, spawnCount };
      });
      const encoder = device.createCommandEncoder({ label: 'terra multi-emitter frame step' });
      const tokens: Array<{ commit(): void; cancel(): void }> = [];
      try {
        for (const item of plan) {
          tokens.push(item.emitter.simulation.encodeStepWithEmitter(encoder, dt, item.spawnCount));
        }
        if (tokens.length === 0) return 0;
        device.queue.submit([encoder.finish()]);
        for (const token of tokens) token.commit();
        return tokens.length;
      } catch (error) {
        for (let index = tokens.length - 1; index >= 0; index -= 1) tokens[index]!.cancel();
        throw error;
      }
    },
    dispose(): void {
      if (state.disposeStarted) return;
      state.disposeStarted = true;
      state.status = 'disposed';
      state.reason = 'particle emitter scene is disposed';
      const failures: unknown[] = [];
      for (const emitter of state.emitters) {
        try { emitter.simulation.dispose(); } catch (error) { failures.push(error); }
      }
      state.emitters = [];
      if (failures.length) {
        throw new AggregateError(failures, 'failed to dispose every particle emitter simulation');
      }
      void device;
    },
  };
}

/** Create a bounded scene owner for the experimental EXT_terra_particle_emitter node payloads. */
export async function createTerraGltfParticleEmitterScene(
  device: GPUDevice,
  bytes: ArrayBuffer | Uint8Array,
  options: TerraGltfParticleEmitterSceneOptions = {},
): Promise<TerraGltfParticleEmitterScene> {
  const state: MutableSceneState = { status: 'fallback', emitters: [], disposeStarted: false };
  if (!device || !device.limits || !device.queue) {
    state.reason = 'a live GPUDevice is required';
    return createController(state, device);
  }

  const isLost = observeLoss(device.lost, state);
  try {
    const document = parseGLB(bytes).json as unknown as Record<string, unknown>;
    const importedScene = importGltfScene(document, options.sceneIndex, {
      externalExtensions: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    });
    state.importedScene = importedScene;
    const descriptors = collectDescriptors(document, importedScene);
    const maxEmitters = options.maxEmitters ?? TERRA_PARTICLE_SCENE_MAX_EMITTERS;
    if (descriptors.length === 0) {
      state.status = 'empty';
      state.reason = 'selected GLB scene has no Terra particle emitter node payloads';
      return createController(state, device);
    }
    validateAggregate(descriptors, options, device);

    // Validate initial node transforms before creating any GPU resources.
    const matrices = defaultMatrices(importedScene, descriptors);
    for (const descriptor of descriptors) worldMatrixSnapshot(matrixForNode(matrices, descriptor.nodeIndex), descriptor.nodeIndex);

    state.emitters = [];
    for (const descriptor of descriptors) {
      if (isLost()) throw new TerraGltfParticleEmitterSceneError('GPU device was lost during emitter scene setup');
      const simulation = await createTerraParticleEmitterSimulation(
        device,
        descriptor.capacity,
        descriptor.config.seed,
        descriptor.config,
        descriptor.batchCapacity,
      );
      if (isLost()) {
        simulation.dispose();
        throw new TerraGltfParticleEmitterSceneError('GPU device was lost during emitter scene setup');
      }
      const binding: TerraGltfParticleEmitterBinding = Object.freeze({
        nodeIndex: descriptor.nodeIndex,
        capacity: descriptor.capacity,
        batchCapacity: descriptor.batchCapacity,
        config: descriptor.config,
        stateBuffer: simulation.stateBuffer,
      });
      state.emitters.push({ ...descriptor, simulation, binding });
    }
    state.status = 'ready';
    state.reason = undefined;
    return createController(state, device);
  } catch (error) {
    for (const emitter of state.emitters) {
      try { emitter.simulation.dispose(); } catch { /* complete best-effort rollback */ }
    }
    state.emitters = [];
    state.status = isLost() ? 'device-lost' : 'fallback';
    state.reason = error instanceof Error ? error.message : String(error);
    return createController(state, device);
  }
}

function observeLoss(lost: Promise<GPUDeviceLostInfo>, state: MutableSceneState): () => boolean {
  let deviceLost = false;
  const markLost = (): void => {
    deviceLost = true;
    if (!state.disposeStarted) {
      state.status = 'device-lost';
      state.reason = 'GPU device was lost';
    }
  };
  void lost.then(markLost, markLost);
  return () => deviceLost;
}
