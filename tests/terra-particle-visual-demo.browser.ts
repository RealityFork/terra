import { createTerraParticleSimulation, type TerraParticleSimulation } from '../src/terra/particles/particle-gpu.ts';

const CAPACITY = 768;
const SEED = 0x51a7c0de;
const PARTICLE_BYTES = 48;
const READ = 0x01;
const COPY_DST = 0x08;
const MAP_READ = 0x01;

const PARTICLE_RENDER_WGSL = `
struct Particle { position: vec4<f32>, velocity: vec4<f32>, age: f32, lifetime: f32, isActive: u32, emissionId: u32 };
struct ParticleArray { values: array<Particle> };
@group(0) @binding(0) var<storage, read> particles: ParticleArray;

struct VertexOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) fade: f32,
  @location(1) @interpolate(flat) emission: u32,
};

@vertex fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VertexOut {
  let p = particles.values[instanceIndex];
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
  if (p.isActive == 0u) {
    output.clip = vec4<f32>(3.0, 3.0, 0.0, 1.0);
    output.fade = 0.0;
    output.emission = 0u;
  } else {
    output.clip = vec4<f32>(p.position.xy + corner * size, 0.0, 1.0);
    output.fade = fade;
    output.emission = p.emissionId;
  }
  return output;
}

@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let hue = f32(input.emission % 7u) / 7.0;
  let hot = vec3<f32>(1.0, 0.30 + hue * 0.42, 0.055);
  let ember = vec3<f32>(0.95, 0.045, 0.018);
  let color = mix(ember, hot, input.fade);
  return vec4<f32>(color, 1.0);
}
`;

export interface TerraParticleVisualReport {
  readonly status: 'passed';
  readonly activeParticles: number;
  readonly capacity: number;
  readonly setupReadbacks: number;
  readonly playbackReadbacks: 0;
}

function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function validateInitialGpuParticles(device: GPUDevice, simulation: TerraParticleSimulation): Promise<number> {
  const stage = device.createBuffer({
    label: 'particle demo setup-only state readback',
    size: CAPACITY * PARTICLE_BYTES,
    usage: COPY_DST | MAP_READ,
  });
  try {
    simulation.step(0.01, CAPACITY);
    const encoder = device.createCommandEncoder({ label: 'particle demo startup validation readback' });
    simulation.copyState(encoder, stage);
    device.queue.submit([encoder.finish()]);
    await stage.mapAsync(READ);
    const bytes = new DataView(stage.getMappedRange());
    let active = 0;
    for (let i = 0; i < CAPACITY; i += 1) {
      const offset = i * PARTICLE_BYTES;
      const x = bytes.getFloat32(offset, true);
      const y = bytes.getFloat32(offset + 4, true);
      const z = bytes.getFloat32(offset + 8, true);
      const age = bytes.getFloat32(offset + 32, true);
      const lifetime = bytes.getFloat32(offset + 36, true);
      const isActive = bytes.getUint32(offset + 40, true);
      const emissionId = bytes.getUint32(offset + 44, true);
      check([x, y, z, age, lifetime].every(Number.isFinite), `particle ${i} contains non-finite setup data`);
      check(isActive === 1, `particle ${i} was not emitted during setup validation`);
      check(emissionId === i, `particle ${i} received unexpected deterministic emission id ${emissionId}`);
      active += 1;
    }
    stage.unmap();
    return active;
  } finally {
    if (stage.mapState === 'mapped') stage.unmap();
    stage.destroy();
  }
}

export async function createTerraParticleVisualDemo(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  format: GPUTextureFormat,
  onStatus: (message: string) => void,
): Promise<{ readonly report: TerraParticleVisualReport; play(): void; pause(): void; reset(): Promise<void>; dispose(): void }> {
  let simulation = await createTerraParticleSimulation(device, CAPACITY, SEED);
  let setupReadbacks = 0;
  let activeParticles: number;
  try {
    activeParticles = await validateInitialGpuParticles(device, simulation);
    setupReadbacks = 1;
  } catch (error) {
    simulation.dispose();
    throw error;
  }

  let module: GPUShaderModule;
  try {
    module = device.createShaderModule({ label: 'particle state to instanced quad render shader', code: PARTICLE_RENDER_WGSL });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((entry) => entry.type === 'error');
    if (errors.length > 0) {
      throw new Error(`particle render WGSL failed: ${errors.map((entry) => entry.message).join('; ')}`);
    }
  } catch (error) {
    simulation.dispose();
    throw error;
  }

  let renderPipeline: GPURenderPipeline | undefined;
  let bindGroup: GPUBindGroup | undefined;
  let errorScopeOpen = false;
  try {
    device.pushErrorScope('validation');
    errorScopeOpen = true;
    renderPipeline = device.createRenderPipeline({
      label: 'particle state storage to instanced quads',
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    bindGroup = device.createBindGroup({
      layout: renderPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: simulation.stateBuffer } }],
    });
    const validationPromise = device.popErrorScope();
    errorScopeOpen = false;
    const pipelineError = await validationPromise;
    if (pipelineError) throw new Error(`particle render pipeline validation failed: ${pipelineError.message}`);
  } catch (error) {
    if (errorScopeOpen) {
      errorScopeOpen = false;
      try { await device.popErrorScope(); } catch { /* Keep the original setup error. */ }
    }
    simulation.dispose();
    throw error;
  }
  if (!renderPipeline || !bindGroup) {
    simulation.dispose();
    throw new Error('particle render pipeline or bind group creation failed');
  }

  const context = canvas.getContext('webgpu');
  if (!context) {
    simulation.dispose();
    throw new Error('WebGPU canvas context unavailable');
  }
  const resize = (): void => {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.floor(rect.width * ratio));
    canvas.height = Math.max(1, Math.floor(rect.height * ratio));
  };
  let resizeObserver: ResizeObserver | undefined;
  try {
    resize();
    context.configure({ device, format, alphaMode: 'opaque' });
    resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);
  } catch (error) {
    resizeObserver?.disconnect();
    try { context.unconfigure(); } catch { /* Ignore incomplete context setup. */ }
    simulation.dispose();
    throw error;
  }
  if (!resizeObserver) {
    simulation.dispose();
    throw new Error('particle demo resize observer was not initialized');
  }

  let disposed = false;
  let playing = false;
  let spawnFraction = 0;
  let lastTime = 0;
  let raf = 0;
  const frameReadbacks = 0;
  let accumulator = 0;
  let frameFailure: string | undefined;
  const frameStep = (timestamp: number): void => {
    if (disposed) return;
    if (frameFailure) {
      raf = requestAnimationFrame(frameStep);
      return;
    }
    try {
      const delta = lastTime === 0 ? 0 : Math.min(0.1, Math.max(0, (timestamp - lastTime) / 1000));
      lastTime = timestamp;
      if (playing) {
        accumulator += delta;
        while (accumulator >= 1 / 60) {
          const dt = 1 / 60;
          spawnFraction += dt * 96;
          const spawnCount = Math.min(CAPACITY, Math.floor(spawnFraction));
          spawnFraction -= spawnCount;
          simulation.step(dt, spawnCount);
          accumulator -= dt;
        }
      }

      const encoder = device.createCommandEncoder({ label: 'particle compute-to-render frame' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.015, g: 0.025, b: 0.055, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(renderPipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(6, CAPACITY);
      pass.end();
      device.queue.submit([encoder.finish()]);
      onStatus(`${playing ? 'playing' : 'paused'} · capacity ${CAPACITY} · GPU state rendered as instanced quads · frame readbacks ${frameReadbacks}`);
    } catch (error) {
      playing = false;
      frameFailure = error instanceof Error ? error.message : String(error);
      onStatus(`GPU particle frame failed: ${frameFailure}`);
    }
    raf = requestAnimationFrame(frameStep);
  };
  raf = requestAnimationFrame(frameStep);

  return {
    report: { status: 'passed', activeParticles, capacity: CAPACITY, setupReadbacks, playbackReadbacks: 0 },
    play(): void { if (!disposed) { playing = true; lastTime = 0; onStatus('playing'); } },
    pause(): void { if (!disposed) { playing = false; lastTime = 0; onStatus('paused'); } },
    async reset(): Promise<void> {
      if (disposed) return;
      playing = false;
      let replacement: TerraParticleSimulation;
      try {
        replacement = await createTerraParticleSimulation(device, CAPACITY, SEED);
      } catch (error) {
        frameFailure = error instanceof Error ? error.message : String(error);
        onStatus(`particle reset failed: ${frameFailure}`);
        throw error;
      }
      if (disposed) { replacement.dispose(); return; }
      let replacementBindGroup: GPUBindGroup | undefined;
      let errorScopeOpen = false;
      try {
        device.pushErrorScope('validation');
        errorScopeOpen = true;
        replacement.step(0.01, CAPACITY);
        replacementBindGroup = device.createBindGroup({
          layout: renderPipeline.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: replacement.stateBuffer } }],
        });
        const validationPromise = device.popErrorScope();
        errorScopeOpen = false;
        const validationError = await validationPromise;
        if (validationError) throw new Error(`particle reset validation failed: ${validationError.message}`);
      } catch (error) {
        if (errorScopeOpen) {
          errorScopeOpen = false;
          try { await device.popErrorScope(); } catch { /* Keep the original reset failure. */ }
        }
        replacement.dispose();
        frameFailure = error instanceof Error ? error.message : String(error);
        onStatus(`particle reset failed: ${frameFailure}`);
        throw error;
      }
      if (disposed) { replacement.dispose(); return; }
      if (!replacementBindGroup) {
        replacement.dispose();
        throw new Error('particle reset bind group was not created');
      }
      const previous = simulation;
      simulation = replacement;
      bindGroup = replacementBindGroup;
      previous.dispose();
      accumulator = 0;
      spawnFraction = 0;
      lastTime = 0;
      frameFailure = undefined;
      onStatus('reset · seeded GPU state restored');
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (raf !== 0) cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      context.unconfigure();
      simulation.dispose();
    },
  };
}

export async function runTerraParticleVisualSetup(device: GPUDevice): Promise<TerraParticleVisualReport> {
  const simulation = await createTerraParticleSimulation(device, CAPACITY, SEED);
  try {
    const activeParticles = await validateInitialGpuParticles(device, simulation);
    return { status: 'passed', activeParticles, capacity: CAPACITY, setupReadbacks: 1, playbackReadbacks: 0 };
  } finally {
    simulation.dispose();
  }
}
