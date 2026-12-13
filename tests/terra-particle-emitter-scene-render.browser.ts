import { prepareGltfAnimation } from '../src/terra/gltf/animation/gltf-animation.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  createTerraGltfParticleEmitterScene,
  TERRA_PARTICLE_EMITTER_GLTF_EXTENSION,
  type TerraGltfParticleEmitterScene,
  type TerraGltfParticleEmitterBinding,
  type TerraGltfParticleEmitterFrameBinding,
} from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const report = document.querySelector<HTMLPreElement>('#result')!;
const canvas = document.querySelector<HTMLCanvasElement>('#view')!;
const width = canvas.width;
const height = canvas.height;
const PARTICLE_BYTES = 48;
const UNIFORM_BYTES = 96;
const MAX_TEST_PARTICLES = 64;
const FALLBACK_CAPACITY = 10;
const COLORS: Readonly<Record<number, readonly [number, number, number, number]>> = {
  0: [1, 0.2, 0, 0.5],
  1: [0, 0.3, 1, 0.5],
  2: [0.1, 1, 0.15, 0.5],
  3: [1, 0, 0.8, 0.5],
};

const particleShader = `
struct Particle {
  position: vec4<f32>, velocity: vec4<f32>, age: f32, lifetime: f32,
  active: u32, emissionId: u32,
};
struct ParticleArray { values: array<Particle> };
struct EmitterUniforms {
  world: mat4x4<f32>,
  color: vec4<f32>,
  radius: f32,
  padding0: f32,
  padding1: f32,
  padding2: f32,
};
@group(0) @binding(0) var<storage, read> particles: ParticleArray;
@group(0) @binding(1) var<uniform> uniforms: EmitterUniforms;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) ageFraction: f32,
  @location(2) @interpolate(flat) active: u32,
};
@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VertexOutput {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)
  );
  let particle = particles.values[instanceIndex];
  var output: VertexOutput;
  output.active = particle.active;
  output.local = corners[vertexIndex];
  output.ageFraction = select(1.0, clamp(1.0 - particle.age / max(particle.lifetime, 1e-5), 0.0, 1.0), particle.active != 0u);
  if (particle.active == 0u) {
    output.position = vec4<f32>(3.0, 3.0, 2.0, 1.0);
    return output;
  }
  let world = uniforms.world * particle.position;
  let center = vec2<f32>(world.x * 1.6, world.y * 1.6);
  let depth = clamp(0.4 + world.z, 0.0, 1.0);
  output.position = vec4<f32>(center + corners[vertexIndex] * uniforms.radius, depth, 1.0);
  return output;
}
@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  if (input.active == 0u || dot(input.local, input.local) > 1.0) { discard; }
  let alpha = uniforms.color.a * input.ageFraction;
  return vec4<f32>(uniforms.color.rgb, alpha);
}
`;

const occluderShader = `
struct VertexOutput { @builtin(position) position: vec4<f32> };
@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-0.12, -0.85), vec2<f32>(0.12, -0.85), vec2<f32>(-0.12, 0.85),
    vec2<f32>(-0.12, 0.85), vec2<f32>(0.12, -0.85), vec2<f32>(0.12, 0.85)
  );
  var output: VertexOutput;
  output.position = vec4<f32>(corners[vertexIndex], 0.5, 1.0);
  return output;
}
@fragment
fn fragmentMain() -> @location(0) vec4<f32> { return vec4<f32>(0.1, 0.1, 0.1, 1.0); }
`;

interface GlbFixture {
  readonly bytes: Uint8Array;
  readonly json: Record<string, unknown>;
  readonly bin: Uint8Array;
}
interface EmitterRenderResource {
  readonly binding: TerraGltfParticleEmitterFrameBinding;
  readonly config: TerraGltfParticleEmitterBinding['config'];
  readonly uniform: GPUBuffer;
  readonly bindGroup: GPUBindGroup;
  readonly color: readonly [number, number, number, number];
}
interface ActiveScene {
  readonly sceneIndex: number;
  readonly controller: TerraGltfParticleEmitterScene;
  readonly clip: ReturnType<typeof prepareGltfAnimation>;
  readonly resources: EmitterRenderResource[];
}

function check(value: unknown, message: string): asserts value {
  if (!value) throw new Error(message);
}
function near(actual: number, expected: number, epsilon: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > epsilon) {
    throw new Error(label + ': expected ' + expected + ' ± ' + epsilon + ', got ' + actual);
  }
}
function align4(value: number): number { return (value + 3) & ~3; }

function makeGlb(): GlbFixture {
  const timeValues = [0, 0.5, 1];
  const tracks = [
    [[-0.3,0,0], [0.2,0,0], [0,0,0]],
    [[0.3,0,0.2], [0.2,0,0.2], [0,0,0.2]],
    [[-0.3,0,0], [0.2,0,0], [0,0,0]],
    [[0.3,0,0.2], [0.2,0,0.2], [0,0,0.2]],
  ] as const;
  const bin = new Uint8Array(12 + 4 * 36);
  const view = new DataView(bin.buffer);
  timeValues.forEach((value, index) => view.setFloat32(index * 4, value, true));
  tracks.forEach((track, trackIndex) => {
    track.forEach((vector, sampleIndex) => {
      vector.forEach((value, axis) => {
        view.setFloat32(12 + trackIndex * 36 + sampleIndex * 12 + axis * 4, value, true);
      });
    });
  });

  const node = (
    name: string,
    translation: readonly number[],
    capacity: number,
    batchCapacity: number,
    seed: number,
    lifetime: number,
  ) => ({
    name,
    translation,
    extensions: {
      [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: {
        capacity,
        batchCapacity,
        config: {
          seed, shape: 'point', origin: [0,0,0], radius: 0, direction: [0,1,0],
          speed: { min: 0, max: 0 }, lifetime: { min: lifetime, max: lifetime },
        },
      },
    },
  });
  const nodes = [
    node('scene A warm emitter', [-0.3,0,0], 16, 1, 101, 1.5),
    node('scene A cool emitter', [0.3,0,0.2], 24, 1, 202, 2.5),
    node('scene B green emitter', [-0.3,0,0], 8, 1, 303, 3),
    node('scene B magenta emitter', [0.3,0,0.2], 12, 1, 404, 4),
  ];
  const animationFor = (firstNode: number, firstAccessor: number) => ({
    samplers: [
      { input: 0, output: firstAccessor, interpolation: 'LINEAR' },
      { input: 0, output: firstAccessor + 1, interpolation: 'LINEAR' },
    ],
    channels: [
      { sampler: 0, target: { node: firstNode, path: 'translation' } },
      { sampler: 1, target: { node: firstNode + 1, path: 'translation' } },
    ],
  });
  const json = {
    asset: { version: '2.0' },
    extensionsUsed: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    extensionsRequired: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 12 },
      ...tracks.map((_, index) => ({ buffer: 0, byteOffset: 12 + index * 36, byteLength: 36 })),
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'SCALAR', min: [0], max: [1] },
      ...tracks.map((_, index) => ({
        bufferView: index + 1, componentType: 5126, count: 3, type: 'VEC3',
      })),
    ],
    nodes,
    scenes: [{ name: 'Warm and cool', nodes: [0,1] }, { name: 'Green and magenta', nodes: [2,3] }],
    scene: 0,
    animations: [animationFor(0,1), animationFor(2,3)],
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = align4(jsonBytes.byteLength);
  const binLength = align4(bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(totalLength);
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return { bytes, json, bin };
}

function makeBytes(byteLength: number): Uint8Array<ArrayBuffer> {
  return new Uint8Array(new ArrayBuffer(byteLength));
}
function writeUniform(
  queue: GPUQueue,
  buffer: GPUBuffer,
  matrix: readonly number[],
  color: readonly [number, number, number, number],
): void {
  const bytes = makeBytes(UNIFORM_BYTES);
  const view = new DataView(bytes.buffer);
  matrix.forEach((value, index) => view.setFloat32(index * 4, value, true));
  color.forEach((value, index) => view.setFloat32(64 + index * 4, value, true));
  view.setFloat32(80, 0.075, true);
  queue.writeBuffer(buffer, 0, bytes);
}
function pixelFromReadback(
  data: Uint8Array,
  pixelX: number,
  pixelY: number,
  bytesPerRow: number,
  format: GPUTextureFormat,
): [number, number, number, number] {
  const offset = pixelY * bytesPerRow + pixelX * 4;
  const bgra = format === 'bgra8unorm' || format === 'bgra8unorm-srgb';
  const r = data[offset + (bgra ? 2 : 0)]! / 255;
  const g = data[offset + 1]! / 255;
  const b = data[offset + (bgra ? 0 : 2)]! / 255;
  const a = data[offset + 3]! / 255;
  return [r,g,b,a];
}
function pixelForWorldX(worldX: number): number {
  return Math.floor((worldX * 1.6 * 0.5 + 0.5) * width);
}

async function createPipelines(device: GPUDevice, format: GPUTextureFormat) {
  const particleModule = device.createShaderModule({ label: 'multi emitter particle state raster fixture', code: particleShader });
  const occluderModule = device.createShaderModule({ label: 'depth test occluder fixture', code: occluderShader });
  const [particleInfo, wallInfo] = await Promise.all([
    particleModule.getCompilationInfo(), occluderModule.getCompilationInfo(),
  ]);
  const errors = [...particleInfo.messages, ...wallInfo.messages].filter(message => message.type === 'error');
  check(errors.length === 0, 'WGSL compilation failed: ' + errors.map(item => item.message).join('; '));

  device.pushErrorScope('validation');
  let particle: GPURenderPipeline;
  let wall: GPURenderPipeline;
  try {
    particle = await device.createRenderPipelineAsync({
      label: 'independent particle emitters alpha depth pipeline',
      layout: 'auto',
      vertex: { module: particleModule, entryPoint: 'vertexMain' },
      fragment: {
        module: particleModule,
        entryPoint: 'fragmentMain',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });
    wall = await device.createRenderPipelineAsync({
      label: 'opaque depth blocker pipeline',
      layout: 'auto',
      vertex: { module: occluderModule, entryPoint: 'vertexMain' },
      fragment: { module: occluderModule, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
  } catch (error) {
    const validation = await device.popErrorScope();
    throw new Error('particle scene pipeline setup failed: ' + (validation?.message ?? String(error)));
  }
  const validation = await device.popErrorScope();
  check(!validation, 'particle scene pipeline validation failed: ' + (validation?.message ?? 'unknown'));
  return { particle: particle!, wall: wall! };
}

async function readFrame(
  device: GPUDevice,
  texture: GPUTexture,
  format: GPUTextureFormat,
): Promise<{ readonly bytes: Uint8Array; readonly bytesPerRow: number }> {
  const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
  const staging = device.createBuffer({
    label: 'single fixture frame readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'copy rendered particles for fixture assertions' });
    encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow, rowsPerImage: height }, { width, height });
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    return { bytes, bytesPerRow };
  } finally {
    try { if (staging.mapState === 'mapped') staging.unmap(); } catch { /* cleanup proceeds */ }
    staging.destroy();
  }
}

function selectedNodes(sceneIndex: number): number[] {
  return sceneIndex === 0 ? [0,1] : [2,3];
}
function setupSceneGpuResources(
  device: GPUDevice,
  sceneIndex: number,
  controller: TerraGltfParticleEmitterScene,
  particlePipeline: GPURenderPipeline,
  fixture: GlbFixture,
): ActiveScene {
  check(controller.status === 'ready', 'scene ' + sceneIndex + ' failed: ' + controller.reason);
  const indexes = selectedNodes(sceneIndex);
  const nodeMap = new Map<number, import('../src/terra/scene/scene-graph.ts').Node>();
  for (const nodeIndex of indexes) {
    const node = controller.importedScene?.getNode(nodeIndex);
    check(node, 'selected scene did not import emitter node ' + nodeIndex);
    nodeMap.set(nodeIndex, node);
  }
  const parsed = parseGLB(fixture.bytes);
  check(parsed.bin, 'generated GLB animation BIN chunk is missing');
  const clip = prepareGltfAnimation(parsed.json, [parsed.bin], nodeMap, sceneIndex, {
    externalExtensions: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
  });
  const frame = controller.updateFrame();
  check(frame.mode === 'particle-emitters' && frame.emitters.length === 2, 'selected emitter frame unavailable');
  const colors = sceneIndex === 0 ? [COLORS[0]!, COLORS[1]!] : [COLORS[2]!, COLORS[3]!];
  const resources: EmitterRenderResource[] = [];
  const ownedUniforms: GPUBuffer[] = [];
  try {
    frame.emitters.forEach((binding, index) => {
      const uniform = device.createBuffer({
        label: 'per-emitter world transform and render parameters',
        size: UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      ownedUniforms.push(uniform);
      const bindGroup = device.createBindGroup({
        layout: particlePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: binding.stateBuffer, size: binding.capacity * PARTICLE_BYTES } },
          { binding: 1, resource: { buffer: uniform, size: UNIFORM_BYTES } },
        ],
      });
      resources.push({ binding, config: controller.bindings[index]!.config, uniform, bindGroup, color: colors[index]! });
    });
  } catch (error) {
    for (const uniform of ownedUniforms) {
      try { uniform.destroy(); } catch { /* rollback continues */ }
    }
    controller.dispose();
    throw error;
  }
  return { sceneIndex, controller, clip, resources };
}
function destroySceneResources(active: ActiveScene): void {
  for (const resource of active.resources) {
    try { resource.uniform.destroy(); } catch { /* dispose all scene-owned uniform buffers */ }
  }
  active.controller.dispose();
}

async function renderFrame(
  device: GPUDevice,
  context: GPUCanvasContext,
  format: GPUTextureFormat,
  wallPipeline: GPURenderPipeline,
  particlePipeline: GPURenderPipeline,
  active: ActiveScene,
  time: number,
  dt: number,
  spawn: boolean,
  captureReadback = true,
): Promise<{ readonly bytes: Uint8Array; readonly bytesPerRow: number } | undefined> {
  active.clip.update(time, { loop: false });
  const spawnCounts = new Map<number, number>();
  for (const resource of active.resources) spawnCounts.set(resource.binding.nodeIndex, spawn ? 1 : 0);
  active.controller.step(dt, spawnCounts);
  const frame = active.controller.updateFrame();
  check(frame.mode === 'particle-emitters', 'emitter frame entered fallback: ' + frame.reason);

  for (let index = 0; index < active.resources.length; index++) {
    const resource = active.resources[index]!;
    const matrix = frame.emitters[index]!.worldMatrix;
    writeUniform(device.queue, resource.uniform, matrix, resource.color);
  }

  const texture = context.getCurrentTexture();
  const depth = device.createTexture({
    label: 'per frame depth attachment',
    size: { width, height, depthOrArrayLayers: 1 },
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'particle compute submitted before raster frame' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: texture.createView(),
        clearValue: { r: 0.02, g: 0.02, b: 0.02, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(wallPipeline);
    pass.draw(6);
    pass.setPipeline(particlePipeline);
    for (const resource of active.resources) {
      pass.setBindGroup(0, resource.bindGroup);
      pass.draw(6, resource.binding.capacity);
    }
    pass.end();
    if (!captureReadback) {
      device.queue.submit([encoder.finish()]);
      return undefined;
    }

    const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
    const staging = device.createBuffer({
      label: 'single frame color readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      encoder.copyTextureToBuffer(
        { texture },
        { buffer: staging, bytesPerRow, rowsPerImage: height },
        { width, height },
      );
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(staging.getMappedRange().slice(0));
      staging.unmap();
      return { bytes, bytesPerRow };
    } finally {
      try { if (staging.mapState === 'mapped') staging.unmap(); } catch { /* cleanup proceeds */ }
      staging.destroy();
    }
  } finally {
    depth.destroy();
  }
}

function assertPixel(
  image: { readonly bytes: Uint8Array; readonly bytesPerRow: number },
  format: GPUTextureFormat,
  x: number,
  y: number,
  expected: readonly number[],
  tolerance: number,
  label: string,
): void {
  const actual = pixelFromReadback(image.bytes, x, y, image.bytesPerRow, format);
  expected.forEach((value, channel) => near(actual[channel]!, value, tolerance, label + ' channel ' + channel));
}

async function run(): Promise<void> {
  check(!!navigator.gpu, 'navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  check(adapter, 'WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  check(context, 'webgpu canvas context unavailable');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    alphaMode: 'opaque',
  });

  let uncaptured = '';
  const onError = (event: Event) => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onError);
  let active: ActiveScene | undefined;
  let particlePipeline: GPURenderPipeline | undefined;
  let wallPipeline: GPURenderPipeline | undefined;
  let previewStarted = false;
  let handledDeviceLoss = false;
  const fixture = makeGlb();
  void device.lost.then(info => {
    if (info.reason === 'destroyed' || handledDeviceLoss) return;
    handledDeviceLoss = true;
    report.textContent = 'GPU device lost · ' + info.message;
    report.style.color = '#ff9292';
    if (active) {
      try { destroySceneResources(active); } catch { /* loss cleanup continues */ }
      active = undefined;
    }
    device.removeEventListener('uncapturederror', onError);
  });
  try {
    const pipelines = await createPipelines(device, format);
    particlePipeline = pipelines.particle;
    wallPipeline = pipelines.wall;

    const capped = await createTerraGltfParticleEmitterScene(device, fixture.bytes, {
      sceneIndex: 0, maxTotalParticles: FALLBACK_CAPACITY,
    });
    check(capped.status === 'fallback' && capped.bindings.length === 0,
      'capacity guard must reject whole scene instead of truncating it');
    capped.dispose();

    const sceneA = await createTerraGltfParticleEmitterScene(device, fixture.bytes, { sceneIndex: 0 });
    active = setupSceneGpuResources(device, 0, sceneA, particlePipeline, fixture);
    check(Number(active.resources[0]!.binding.capacity) === 16 && Number(active.resources[1]!.binding.capacity) === 24,
      'scene A must keep independent 16/24 capacities');
    check(active.resources[0]!.config.seed === 101 && active.resources[1]!.config.seed === 202,
      'scene A must retain per-emitter deterministic seeds');
    near(active.resources[0]!.config.lifetime.min, 1.5, 1e-6, 'scene A emitter A lifetime');
    near(active.resources[1]!.config.lifetime.min, 2.5, 1e-6, 'scene A emitter B lifetime');

    const initial = await renderFrame(device, context, format, wallPipeline, particlePipeline, active, 0, 0, true);
    check(initial, 'initial frame readback was unavailable');
    assertPixel(initial, format, pixelForWorldX(-0.3), height / 2, [0.51,0.11,0.01,1], 0.09, 'scene A emitter A');
    assertPixel(initial, format, pixelForWorldX(0.3), height / 2, [0.01,0.16,0.51,1], 0.09, 'scene A emitter B');

    const blended = await renderFrame(device, context, format, wallPipeline, particlePipeline, active, 0.5, 0.1, false);
    check(blended, 'blended frame readback was unavailable');
    assertPixel(blended, format, pixelForWorldX(0.2), height / 2, [0.255,0.205,0.505,1], 0.09,
      'source-over blend of both independent emitter colors');

    const occluded = await renderFrame(device, context, format, wallPipeline, particlePipeline, active, 1, 0.1, false);
    check(occluded, 'occlusion frame readback was unavailable');
    assertPixel(occluded, format, width / 2, height / 2, [0.55,0.15,0.05,1], 0.09,
      'front particle passes depth; rear particle is blocked by opaque depth');

    await device.queue.onSubmittedWorkDone();
    destroySceneResources(active);
    active = undefined;

    const sceneB = await createTerraGltfParticleEmitterScene(device, fixture.bytes, { sceneIndex: 1 });
    active = setupSceneGpuResources(device, 1, sceneB, particlePipeline, fixture);
    check(Number(active.resources[0]!.binding.capacity) === 8 && Number(active.resources[1]!.binding.capacity) === 12,
      'scene B swap must use its own independent capacities');
    check(Number(active.resources[0]!.config.seed) === 303 && Number(active.resources[1]!.config.seed) === 404,
      'scene B swap must install scene-specific emitter parameters');
    const swapped = await renderFrame(device, context, format, wallPipeline, particlePipeline, active, 0.5, 0, true);
    check(swapped, 'swapped scene frame readback was unavailable');
    assertPixel(swapped, format, pixelForWorldX(0.2), height / 2, [0.53,0.255,0.4425,1], 0.1,
      'scene B swap must render its own two emitter states and colors');
    check(uncaptured === '', 'uncaptured WebGPU error: ' + uncaptured);

    report.textContent = [
      'PASS · GLB scene 0: two independent compute simulations → animated node transforms → alpha/depth-tested raster.',
      'PASS · overlapping emitters match source-over color; opaque depth blocker rejects only the rear emitter.',
      'PASS · 16/24 and 8/12 capacities, seeds, lifetimes stay per-emitter; aggregate cap falls back without truncation.',
      'PASS · scene 0 resources are retired after queue completion; selected scene 1 renders its own emitters.',
      'No viewer integration, particle sorting/collision/shadows, realtime, or performance claim.',
    ].join('\n');

    // Keep the page visibly animated after the deterministic assertions complete.
    let lastTime = performance.now();
    let elapsed = 0;
    let spawnAccumulator = 0;
    const preview = async (now: number) => {
      if (!active || active.controller.status !== 'ready') return;
      const delta = Math.min(0.1, Math.max(0, (now - lastTime) / 1000));
      lastTime = now;
      elapsed = (elapsed + delta) % 1;
      spawnAccumulator += delta;
      const spawn = spawnAccumulator >= 0.18;
      if (spawn) spawnAccumulator = 0;
      try {
        await renderFrame(device, context, format, wallPipeline!, particlePipeline!, active, elapsed, delta, spawn, false);
      } catch (error) {
        report.textContent = 'Preview stopped · ' + (error instanceof Error ? error.message : String(error));
        try { await device.queue.onSubmittedWorkDone(); } catch { /* teardown after loss */ }
        if (active) destroySceneResources(active);
        active = undefined;
        device.removeEventListener('uncapturederror', onError);
        device.destroy();
        return;
      }
      requestAnimationFrame(time => { void preview(time); });
    };
    previewStarted = true;
    requestAnimationFrame(time => { void preview(time); });
  } finally {
    if (!previewStarted) {
      if (active) {
        try { await device.queue.onSubmittedWorkDone(); } catch { /* teardown after device loss */ }
        destroySceneResources(active);
      }
      device.removeEventListener('uncapturederror', onError);
      device.destroy();
    }
  }
}

void run().catch(error => {
  report.textContent = 'FAIL · ' + (error instanceof Error ? error.stack ?? error.message : String(error));
  report.style.color = '#ff9292';
});