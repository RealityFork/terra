import { createTerraParticleCompactor, type TerraParticleCompactor } from '../src/terra/particles/particle-compaction.ts';
import { createTerraParticleSimulation, type TerraParticleSimulation } from '../src/terra/particles/particle-gpu.ts';

const CAPACITY = 768;
const SEED = 0x51a7c0de;
const WORKGROUP_FIXED_DT = 1 / 60;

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
  let size = 0.004 + fade * 0.012;
  var output: VertexOut;
  output.clip = vec4<f32>(p.position.xy + corner * size, 0.0, 1.0);
  output.fade = fade;
  output.emission = p.emissionId;
  return output;
}

@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let hue = f32(input.emission % 7u) / 7.0;
  let hot = vec3<f32>(1.0, 0.30 + hue * 0.42, 0.055);
  let ember = vec3<f32>(0.95, 0.045, 0.018);
  return vec4<f32>(mix(ember, hot, input.fade), 1.0);
}
`;

interface GpuScene {
  readonly simulation: TerraParticleSimulation;
  readonly compactor: TerraParticleCompactor;
  readonly bindGroup: GPUBindGroup;
}

export interface TerraParticleCompactionDemo {
  readonly capacity: number;
  readonly runtimeReadbacks: 0;
  play(): void;
  pause(): void;
  reset(): Promise<void>;
  dispose(): void;
}

const claimedParticleDemoCanvases = new WeakSet<object>();

/** Prevent independent demo instances from reconfiguring/unconfiguring the same canvas context. */
export function claimTerraParticleDemoCanvas(canvas: object): () => void {
  if (claimedParticleDemoCanvases.has(canvas)) {
    throw new Error('A particle GPU demo is already initializing or running on this canvas');
  }
  claimedParticleDemoCanvases.add(canvas);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    claimedParticleDemoCanvases.delete(canvas);
  };
}

/** Coalesce rapid reset requests into one initialization and one shared completion promise. */
export function coalesceTerraParticleDemoReset(operation: () => Promise<void>): () => Promise<void> {
  let inFlight: Promise<void> | undefined;
  return () => {
    if (inFlight) return inFlight;
    const task = Promise.resolve().then(operation);
    inFlight = task;
    void task.then(
      () => { if (inFlight === task) inFlight = undefined; },
      () => { if (inFlight === task) inFlight = undefined; },
    );
    return task;
  };
}

export function assertTerraParticleDemoNotAborted(signal?: AbortSignal): void {
  if (!signal?.aborted) return;
  const error = new Error('particle GPU demo initialization was aborted');
  error.name = 'AbortError';
  throw error;
}

export async function createTerraParticleResourceAbortably<T>(
  signal: AbortSignal | undefined,
  create: () => Promise<T>,
  dispose: (resource: T) => void,
): Promise<T> {
  assertTerraParticleDemoNotAborted(signal);
  const resource = await create();
  if (signal?.aborted) {
    dispose(resource);
    assertTerraParticleDemoNotAborted(signal);
  }
  return resource;
}

function ensure(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function createBindGroup(
  device: GPUDevice,
  renderPipeline: GPURenderPipeline,
  simulation: TerraParticleSimulation,
  compactor: TerraParticleCompactor,
): Promise<GPUBindGroup> {
  device.pushErrorScope('validation');
  let bindGroup: GPUBindGroup | undefined;
  let thrown: unknown;
  let didThrow = false;
  try {
    bindGroup = device.createBindGroup({
      label: 'particle scene state and compacted-slot list',
      layout: renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: simulation.stateBuffer } },
        { binding: 1, resource: { buffer: compactor.compactedSlots } },
      ],
    });
  } catch (error) {
    didThrow = true;
    thrown = error;
  }
  const validationPromise = device.popErrorScope();
  const validation = await validationPromise;
  if (didThrow) throw thrown;
  if (validation) throw new Error(`particle scene bind group validation failed: ${validation.message}`);
  ensure(bindGroup, 'particle scene bind group was not created');
  return bindGroup;
}

async function createScene(
  device: GPUDevice,
  renderPipeline: GPURenderPipeline,
): Promise<GpuScene> {
  const simulation = await createTerraParticleSimulation(device, CAPACITY, SEED);
  let compactor: TerraParticleCompactor | undefined;
  try {
    // Fill a deterministic initial pool; later simulation steps age, move and respawn slots.
    simulation.step(0, CAPACITY);
    compactor = await createTerraParticleCompactor(device, simulation.stateBuffer, CAPACITY);
    compactor.compact();
    const bindGroup = await createBindGroup(device, renderPipeline, simulation, compactor);
    return { simulation, compactor, bindGroup };
  } catch (error) {
    compactor?.dispose();
    simulation.dispose();
    throw error;
  }
}

export async function createTerraParticleCompactionDemo(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  format: GPUTextureFormat,
  onStatus: (message: string) => void,
  signal?: AbortSignal,
): Promise<TerraParticleCompactionDemo> {
  assertTerraParticleDemoNotAborted(signal);
  let module: GPUShaderModule;
  try {
    module = device.createShaderModule({ label: 'compacted particle slot draw shader', code: RENDER_WGSL });
    const info = await module.getCompilationInfo();
    assertTerraParticleDemoNotAborted(signal);
    const errors = info.messages.filter((entry) => entry.type === 'error');
    if (errors.length) throw new Error(`particle compaction render WGSL failed: ${errors.map((entry) => entry.message).join('; ')}`);
  } catch (error) {
    throw new Error(`particle render shader setup failed: ${error instanceof Error ? error.message : String(error)}`);
  }

  let renderPipeline: GPURenderPipeline | undefined;
  device.pushErrorScope('validation');
  let pipelineThrown: unknown;
  let pipelineDidThrow = false;
  try {
    renderPipeline = device.createRenderPipeline({
      label: 'GPU-compacted active particles to indirect quads',
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
  } catch (error) {
    pipelineDidThrow = true;
    pipelineThrown = error;
  }
  const pipelineValidationPromise = device.popErrorScope();
  const pipelineValidation = await pipelineValidationPromise;
  if (pipelineDidThrow) throw pipelineThrown;
  if (pipelineValidation) throw new Error(`particle indirect render pipeline validation failed: ${pipelineValidation.message}`);
  ensure(renderPipeline, 'particle indirect render pipeline was not created');
  assertTerraParticleDemoNotAborted(signal);

  const releaseCanvas = claimTerraParticleDemoCanvas(canvas);
  let context: GPUCanvasContext | null;
  try {
    context = canvas.getContext('webgpu');
  } catch (error) {
    releaseCanvas();
    throw error;
  }
  if (!context) {
    releaseCanvas();
    throw new Error('WebGPU canvas context unavailable');
  }
  let scene: GpuScene | undefined;
  let resizeObserver: ResizeObserver | undefined;
  try {
    scene = await createTerraParticleResourceAbortably(
      signal,
      () => createScene(device, renderPipeline!),
      (created) => {
        created.compactor.dispose();
        created.simulation.dispose();
      },
    );
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.floor(rect.width * ratio));
    canvas.height = Math.max(1, Math.floor(rect.height * ratio));
    context.configure({ device, format, alphaMode: 'opaque' });
    resizeObserver = new ResizeObserver(() => {
      const bounds = canvas.getBoundingClientRect();
      const scale = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.max(1, Math.floor(bounds.width * scale));
      canvas.height = Math.max(1, Math.floor(bounds.height * scale));
    });
    resizeObserver.observe(canvas);
  } catch (error) {
    resizeObserver?.disconnect();
    try { context.unconfigure(); } catch { /* Ignore incomplete context setup. */ }
    scene?.compactor.dispose();
    scene?.simulation.dispose();
    releaseCanvas();
    throw error;
  }
  ensure(scene, 'particle GPU scene was not initialized');
  ensure(resizeObserver, 'particle demo resize observer was not initialized');

  let disposed = false;
  let playing = false;
  let resetting = false;
  let failed = false;
  let lastTimestamp = 0;
  let accumulator = 0;
  let spawnFraction = 0;
  let raf = 0;
  const frameReadbacks = 0;

  const frame = (timestamp: number): void => {
    if (disposed) return;
    if (!failed && !resetting) {
      try {
        const elapsed = lastTimestamp === 0 ? 0 : Math.min(0.1, Math.max(0, (timestamp - lastTimestamp) / 1000));
        lastTimestamp = timestamp;
        if (playing) {
          accumulator += elapsed;
          while (accumulator >= WORKGROUP_FIXED_DT) {
            const dt = WORKGROUP_FIXED_DT;
            spawnFraction += dt * 96;
            const spawnCount = Math.min(CAPACITY, Math.floor(spawnFraction));
            spawnFraction -= spawnCount;
            scene!.simulation.step(dt, spawnCount);
            accumulator -= dt;
          }
        }

        // Each call resets the atomic counter and args, then compacts and finalizes
        // on the same device queue. The following render submission sees that result.
        scene!.compactor.compact();
        const encoder = device.createCommandEncoder({ label: 'particle compact-to-indirect-draw frame' });
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            clearValue: { r: 0.015, g: 0.025, b: 0.055, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          }],
        });
        pass.setPipeline(renderPipeline!);
        pass.setBindGroup(0, scene!.bindGroup);
        pass.drawIndirect(scene!.compactor.indirectArgsBuffer, 0);
        pass.end();
        device.queue.submit([encoder.finish()]);
        onStatus(`${playing ? 'playing' : 'paused'} · capacity ${CAPACITY} · GPU compacted slots → drawIndirect · frame readbacks ${frameReadbacks}`);
      } catch (error) {
        playing = false;
        failed = true;
        onStatus(`particle GPU frame failed: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
    raf = requestAnimationFrame(frame);
  };
  const reset = coalesceTerraParticleDemoReset(async (): Promise<void> => {
    if (disposed) return;
    resetting = true;
    playing = false;
    lastTimestamp = 0;
    onStatus('resetting GPU particle state…');
    let replacement: GpuScene | undefined;
    try {
      replacement = await createScene(device, renderPipeline!);
      if (disposed) return;
      await device.queue.onSubmittedWorkDone();
      if (disposed) return;

      const previous = scene!;
      scene = replacement;
      replacement = undefined;
      previous.compactor.dispose();
      previous.simulation.dispose();
      accumulator = 0;
      spawnFraction = 0;
      failed = false;
      onStatus('reset · seeded GPU particle pool restored');
    } catch (error) {
      if (!disposed) {
        failed = true;
        onStatus(`particle reset failed: ${error instanceof Error ? error.message : String(error)}`);
      }
      throw error;
    } finally {
      replacement?.compactor.dispose();
      replacement?.simulation.dispose();
      resetting = false;
    }
  });
  raf = requestAnimationFrame(frame);

  let api: TerraParticleCompactionDemo | undefined;
  const onAbort = (): void => { api?.dispose(); };
  api = {
    capacity: CAPACITY,
    runtimeReadbacks: 0,
    play(): void {
      if (disposed || resetting || failed) return;
      playing = true;
      lastTimestamp = 0;
      onStatus('playing · compacting active slots on GPU');
    },
    pause(): void {
      if (disposed || resetting) return;
      playing = false;
      lastTimestamp = 0;
      onStatus('paused · compacting active slots on GPU');
    },
    reset,
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (raf !== 0) cancelAnimationFrame(raf);
      resizeObserver!.disconnect();
      context.unconfigure();
      scene!.compactor.dispose();
      scene!.simulation.dispose();
      releaseCanvas();
      signal?.removeEventListener('abort', onAbort);
    },
  };
  signal?.addEventListener('abort', onAbort, { once: true });
  if (signal?.aborted) onAbort();
  return api;
}
