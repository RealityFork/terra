import { createTerraParticleCompactor, type TerraParticleCompactor } from '../src/terra/particles/particle-compaction.ts';
import {
  createTerraParticleEmitterSimulation,
  type TerraParticleEmitterSimulation,
} from '../src/terra/particles/particle-gpu.ts';
import type { TerraParticleEmitterConfig } from '../src/terra/particles/particle-emitter-config.ts';

const CAPACITY = 768;
const SEED = 0x713acafe;
const FIXED_DT = 1 / 60;
const SPAWN_RATE = 120;

export type TerraParticleEmitterShape = 'point' | 'sphere' | 'cone';

interface GpuScene {
  readonly shape: TerraParticleEmitterShape;
  readonly simulation: TerraParticleEmitterSimulation;
  readonly compactor: TerraParticleCompactor;
  readonly renderBindGroup: GPUBindGroup;
}

function ensure(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function assertNotAborted(signal?: AbortSignal): void {
  if (!signal?.aborted) return;
  const error = new Error('particle emitter demo initialization was aborted');
  error.name = 'AbortError';
  throw error;
}

function emitterConfig(shape: TerraParticleEmitterShape): TerraParticleEmitterConfig {
  const origin = [0, -0.18, 0] as const;
  const lifetime = { min: 2.5, max: 4.5 } as const;
  if (shape === 'point') {
    return {
      seed: 0x74a31c29,
      shape,
      origin,
      radius: 0,
      direction: [0.28, 0.96, 0],
      speed: { min: 0.08, max: 0.22 },
      lifetime,
    };
  }
  if (shape === 'sphere') {
    return {
      seed: 0x529a9b31,
      shape,
      origin,
      radius: 0.2,
      speed: { min: 0.08, max: 0.22 },
      lifetime,
    };
  }
  return {
    seed: 0xd26f3b91,
    shape,
    origin,
    radius: 0.16,
    direction: [0, 1, 0],
    coneAngleRadians: 0.48,
    speed: { min: 0.08, max: 0.24 },
    lifetime,
  };
}

const RENDER_WGSL = `
struct Particle { position: vec4<f32>, velocity: vec4<f32>, age: f32, lifetime: f32, isActive: u32, emissionId: u32 };
struct ParticleArray { values: array<Particle> };
struct SlotArray { values: array<u32> };
@group(0) @binding(0) var<storage, read> particles: ParticleArray;
@group(0) @binding(1) var<storage, read> activeSlots: SlotArray;

struct VertexOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) fade: f32,
  @location(1) @interpolate(flat) emission: u32,
};

@vertex fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VertexOut {
  let slot = activeSlots.values[instanceIndex];
  let p = particles.values[slot];
  var corner = vec2<f32>(0.0, 0.0);
  switch vertexIndex {
    case 0u: { corner = vec2<f32>(-1.0, -1.0); }
    case 1u: { corner = vec2<f32>( 1.0, -1.0); }
    case 2u: { corner = vec2<f32>(-1.0,  1.0); }
    case 3u: { corner = vec2<f32>(-1.0,  1.0); }
    case 4u: { corner = vec2<f32>( 1.0, -1.0); }
    default: { corner = vec2<f32>( 1.0,  1.0); }
  }
  let fade = clamp(1.0 - p.age / max(p.lifetime, 0.0001), 0.0, 1.0);
  let size = 0.004 + fade * 0.010;
  var output: VertexOut;
  output.clip = vec4<f32>(p.position.xy + corner * size, 0.0, 1.0);
  output.fade = fade;
  output.emission = p.emissionId;
  return output;
}

@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let hue = f32(input.emission % 11u) / 11.0;
  let color = vec3<f32>(0.9 + 0.1 * hue, 0.25 + 0.55 * hue, 0.12 + 0.15 * (1.0 - hue));
  return vec4<f32>(color * (0.45 + input.fade * 0.55), 1.0);
}
`;

const claimedCanvases = new WeakSet<object>();

function claimCanvas(canvas: object): () => void {
  if (claimedCanvases.has(canvas)) throw new Error('An emitter particle demo already owns this canvas');
  claimedCanvases.add(canvas);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    claimedCanvases.delete(canvas);
  };
}

export interface TerraParticleSceneHandoff<T> {
  readonly current: T | undefined;
  replace(create: () => Promise<T>): Promise<boolean>;
  dispose(): Promise<void>;
}

/** Latest request wins; obsolete async scenes are drained and disposed without being published. */
export function createTerraParticleSceneHandoff<T>(
  initial: T,
  waitForQueue: () => Promise<void>,
  disposeResource: (resource: T) => void,
  onReplace: (resource: T) => void,
): TerraParticleSceneHandoff<T> {
  let current: T | undefined = initial;
  let revision = 0;
  let disposed = false;
  const pending = new Set<Promise<boolean>>();

  const disposeAfterQueue = async (resource: T): Promise<void> => {
    try {
      await waitForQueue();
    } finally {
      disposeResource(resource);
    }
  };

  const replace = (create: () => Promise<T>): Promise<boolean> => {
    if (disposed) return Promise.resolve(false);
    const task = (async (): Promise<boolean> => {
      const request = ++revision;
      let candidate: T | undefined;
      try {
        candidate = await create();
        if (disposed || request !== revision) {
          const obsolete = candidate;
          candidate = undefined;
          await disposeAfterQueue(obsolete);
          return false;
        }
        await waitForQueue();
        if (disposed || request !== revision) {
          const obsolete = candidate;
          candidate = undefined;
          disposeResource(obsolete);
          return false;
        }
        const previous = current;
        current = candidate;
        candidate = undefined;
        onReplace(current);
        if (previous !== undefined) disposeResource(previous);
        return true;
      } catch (error) {
        if (candidate !== undefined) {
          const obsolete = candidate;
          candidate = undefined;
          try { await disposeAfterQueue(obsolete); } catch { /* Always release the obsolete candidate. */ }
        }
        if (disposed || request !== revision) return false;
        throw error;
      }
    })();
    pending.add(task);
    void task.then(
      () => { pending.delete(task); },
      () => { pending.delete(task); },
    );
    return task;
  };

  return {
    get current() { return current; },
    replace,
    async dispose(): Promise<void> {
      if (disposed) return;
      disposed = true;
      revision += 1;
      await Promise.all([...pending].map((task) => task.then(() => undefined, () => undefined)));
      const previous = current;
      current = undefined;
      if (previous !== undefined) await disposeAfterQueue(previous);
    },
  };
}

async function createRenderBindGroup(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  simulation: TerraParticleEmitterSimulation,
  compactor: TerraParticleCompactor,
): Promise<GPUBindGroup> {
  device.pushErrorScope('validation');
  let group: GPUBindGroup | undefined;
  let thrown: unknown;
  let didThrow = false;
  try {
    group = device.createBindGroup({
      label: 'emitter particle state plus compacted active slots',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: simulation.stateBuffer } },
        { binding: 1, resource: { buffer: compactor.compactedSlots } },
      ],
    });
  } catch (error) {
    didThrow = true;
    thrown = error;
  }
  const validation = await device.popErrorScope();
  if (didThrow) throw thrown;
  if (validation) throw new Error('emitter particle render bind group validation failed: ' + validation.message);
  ensure(group, 'emitter particle render bind group was not created');
  return group;
}

function disposeScene(scene: GpuScene): void {
  scene.compactor.dispose();
  scene.simulation.dispose();
}

async function createScene(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  shape: TerraParticleEmitterShape,
): Promise<GpuScene> {
  const simulation = await createTerraParticleEmitterSimulation(
    device,
    CAPACITY,
    SEED,
    emitterConfig(shape),
    CAPACITY,
  );
  let compactor: TerraParticleCompactor | undefined;
  try {
    // Seed a visible pool; later fixed steps update and replace bounded ring batches.
    simulation.stepWithEmitter(0, CAPACITY);
    for (let step = 0; step < 8; step += 1) simulation.stepWithEmitter(FIXED_DT, 16);
    compactor = await createTerraParticleCompactor(device, simulation.stateBuffer, CAPACITY);
    compactor.compact();
    const renderBindGroup = await createRenderBindGroup(device, pipeline, simulation, compactor);
    return { shape, simulation, compactor, renderBindGroup };
  } catch (error) {
    compactor?.dispose();
    simulation.dispose();
    throw error;
  }
}

export interface TerraParticleEmitterVisualDemo {
  readonly capacity: number;
  readonly runtimeReadbacks: 0;
  readonly emitterShape: TerraParticleEmitterShape;
  play(): void;
  pause(): void;
  reset(): Promise<boolean>;
  setEmitter(shape: TerraParticleEmitterShape): Promise<boolean>;
  dispose(): Promise<void>;
}

export async function createTerraParticleEmitterVisualDemo(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  format: GPUTextureFormat,
  onStatus: (message: string) => void,
  signal?: AbortSignal,
): Promise<TerraParticleEmitterVisualDemo> {
  const releaseCanvas = claimCanvas(canvas);
  let context: GPUCanvasContext | null = null;
  let scene: GpuScene | undefined;
  let resizeObserver: ResizeObserver | undefined;
  let raf = 0;
  let disposed = false;
  let playing = false;
  let switching = false;
  let failed = false;
  let lastTimestamp = 0;
  let accumulator = 0;
  let spawnFraction = 0;
  let shape: TerraParticleEmitterShape = 'point';

  const cleanInitialResources = (): void => {
    resizeObserver?.disconnect();
    if (context) {
      try { context.unconfigure(); } catch { /* Context may not have been configured. */ }
    }
    if (scene) disposeScene(scene);
    scene = undefined;
    releaseCanvas();
  };

  try {
    assertNotAborted(signal);
    const module = device.createShaderModule({ label: 'emitter particle compaction render shader', code: RENDER_WGSL });
    const info = await module.getCompilationInfo();
    assertNotAborted(signal);
    const errors = info.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new Error('emitter particle render WGSL failed: ' + errors.map((entry) => entry.message).join('; '));

    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    let thrown: unknown;
    let didThrow = false;
    try {
      pipeline = device.createRenderPipeline({
        label: 'emitter GPU compaction indirect particle draw',
        layout: 'auto',
        vertex: { module, entryPoint: 'vertexMain' },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    } catch (error) {
      didThrow = true;
      thrown = error;
    }
    const validation = await device.popErrorScope();
    if (didThrow) throw thrown;
    if (validation) throw new Error('emitter particle render pipeline validation failed: ' + validation.message);
    ensure(pipeline, 'emitter particle render pipeline was not created');
    assertNotAborted(signal);

    context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas context unavailable');
    scene = await createScene(device, pipeline, shape);
    assertNotAborted(signal);

    const resize = (): void => {
      const bounds = canvas.getBoundingClientRect();
      const scale = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.max(1, Math.floor(bounds.width * scale));
      canvas.height = Math.max(1, Math.floor(bounds.height * scale));
    };
    resize();
    context.configure({ device, format, alphaMode: 'opaque' });
    resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);

    let sceneVersion = 0;
    const handoff = createTerraParticleSceneHandoff(
      scene,
      () => device.queue.onSubmittedWorkDone(),
      disposeScene,
      (replacement) => {
        scene = replacement;
        shape = replacement.shape;
        accumulator = 0;
        spawnFraction = 0;
        lastTimestamp = 0;
        failed = false;
        onStatus('emitter: ' + shape + ' · GPU simulation → compaction → drawIndirect');
      },
    );

    const changeEmitter = async (nextShape: TerraParticleEmitterShape): Promise<boolean> => {
      if (disposed) return false;
      const version = ++sceneVersion;
      switching = true;
      lastTimestamp = 0;
      onStatus('switching emitter to ' + nextShape + '…');
      try {
        const changed = await handoff.replace(() => createScene(device, pipeline!, nextShape));
        if (disposed || version !== sceneVersion) return false;
        if (!changed) return false;
        return true;
      } catch (error) {
        if (!disposed && version === sceneVersion) {
          failed = false;
          onStatus('emitter switch failed; keeping ' + shape + ': ' + (error instanceof Error ? error.message : String(error)));
        }
        return false;
      } finally {
        if (!disposed && version === sceneVersion) switching = false;
      }
    };

    const frame = (timestamp: number): void => {
      if (disposed) return;
      if (!switching && !failed && scene) {
        try {
          const elapsed = lastTimestamp === 0 ? 0 : Math.min(0.1, Math.max(0, (timestamp - lastTimestamp) / 1000));
          lastTimestamp = timestamp;
          if (playing) {
            accumulator += elapsed;
            while (accumulator >= FIXED_DT) {
              spawnFraction += SPAWN_RATE * FIXED_DT;
              const spawnCount = Math.min(CAPACITY, Math.floor(spawnFraction));
              spawnFraction -= spawnCount;
              scene.simulation.stepWithEmitter(FIXED_DT, spawnCount);
              accumulator -= FIXED_DT;
            }
          }

          scene.compactor.compact();
          const encoder = device.createCommandEncoder({ label: 'emitter simulation compact and indirect draw frame' });
          const pass = encoder.beginRenderPass({
            colorAttachments: [{
              view: context!.getCurrentTexture().createView(),
              clearValue: { r: 0.012, g: 0.018, b: 0.045, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            }],
          });
          pass.setPipeline(pipeline!);
          pass.setBindGroup(0, scene.renderBindGroup);
          pass.drawIndirect(scene.compactor.indirectArgsBuffer, 0);
          pass.end();
          device.queue.submit([encoder.finish()]);
          onStatus((playing ? 'playing' : 'paused') + ' · ' + shape + ' emitter · capacity ' + CAPACITY + ' · GPU compaction/indirect draw · frame readbacks 0');
        } catch (error) {
          playing = false;
          failed = true;
          onStatus('emitter particle frame failed: ' + (error instanceof Error ? error.message : String(error)));
        }
      }
      raf = requestAnimationFrame(frame);
    };

    raf = requestAnimationFrame(frame);
    let api: TerraParticleEmitterVisualDemo;
    const onAbort = (): void => { void api?.dispose().catch(() => {}); };
    api = {
      capacity: CAPACITY,
      runtimeReadbacks: 0,
      get emitterShape() { return shape; },
      play(): void {
        if (disposed || switching || failed) return;
        playing = true;
        lastTimestamp = 0;
        onStatus('playing · ' + shape + ' emitter · GPU compaction/indirect draw');
      },
      pause(): void {
        if (disposed || switching) return;
        playing = false;
        lastTimestamp = 0;
        onStatus('paused · ' + shape + ' emitter · GPU compaction/indirect draw');
      },
      reset(): Promise<boolean> { return changeEmitter(shape); },
      setEmitter(nextShape): Promise<boolean> {
        if (nextShape !== 'point' && nextShape !== 'sphere' && nextShape !== 'cone') {
          return Promise.reject(new Error('unsupported emitter shape'));
        }
        return changeEmitter(nextShape);
      },
      async dispose(): Promise<void> {
        if (disposed) return;
        disposed = true;
        sceneVersion += 1;
        if (raf !== 0) cancelAnimationFrame(raf);
        resizeObserver?.disconnect();
        context?.unconfigure();
        try {
          await handoff.dispose();
        } finally {
          scene = undefined;
          releaseCanvas();
          signal?.removeEventListener('abort', onAbort);
        }
      },
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    if (signal?.aborted) onAbort();
    return api;
  } catch (error) {
    disposed = true;
    if (raf !== 0) cancelAnimationFrame(raf);
    try {
      if (scene) await device.queue.onSubmittedWorkDone();
    } catch { /* Device loss still proceeds to resource cleanup. */ }
    cleanInitialResources();
    throw error;
  }
}
