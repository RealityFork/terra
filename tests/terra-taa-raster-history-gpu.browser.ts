import {
  packTerraTaaRasterMotionMatrices,
  rasterizeTerraTaaGBufferReference,
  rasterizeTerraTaaMotionReference,
  TERRA_TAA_RASTER_MOTION_WGSL,
  type TerraTaaRasterMotionInput,
  validateTerraTaaRasterMotionGpuLimits,
} from '../src/terra/postprocess/taa-raster-motion.ts';
import { resolveTerraTaaImage } from '../src/terra/postprocess/taa-resolve.ts';
import { createTerraTaaHistoryGpuController } from '../src/terra/postprocess/taa-history-gpu.ts';
import {
  createTerraTaaRasterHistoryInput,
  TERRA_TAA_RASTER_HISTORY_HEIGHT as HEIGHT,
  TERRA_TAA_RASTER_HISTORY_INDICES,
  TERRA_TAA_RASTER_HISTORY_POSITIONS,
  TERRA_TAA_RASTER_HISTORY_VERTEX_COLORS,
  TERRA_TAA_RASTER_HISTORY_WIDTH as WIDTH,
} from './support/terra/fixtures/taa-raster-history-fixture.ts';

const resultNode = document.querySelector<HTMLElement>('#result');
function report(status: 'pass' | 'fail' | 'skip', details: string): void {
  if (resultNode) {
    resultNode.dataset.status = status;
    resultNode.textContent = status.toUpperCase() + ': ' + details;
  }
}
function bytes(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
}
function checkNear(label: string, actual: number, expected: number, tolerance: number): number {
  const delta = Math.abs(actual - expected);
  if (!Number.isFinite(actual) || delta > tolerance) {
    throw new Error(label + ': expected ' + expected + ' ±' + tolerance + ', got ' + actual);
  }
  return delta;
}
function copyCameraInput(current: number, previous: number): TerraTaaRasterMotionInput {
  const full = createTerraTaaRasterHistoryInput(current, previous);
  const { vertexColors: _vertexColors, ...motion } = full;
  return motion;
}
const GBUFFER_WGSL = `struct Params { viewProjection: mat4x4<f32>, };
@group(0) @binding(0) var<uniform> params: Params;
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) viewDepth: f32,
};
@vertex
fn vsMain(@location(0) localPosition: vec3<f32>, @location(1) vertexColor: vec4<f32>) -> VertexOut {
  let clip = params.viewProjection * vec4<f32>(localPosition, 1.0);
  var output: VertexOut;
  output.position = clip;
  output.color = vertexColor;
  output.viewDepth = clip.w;
  return output;
}
struct FragmentOut { @location(0) color: vec4<f32>, @location(1) viewDepth: f32, };
@fragment
fn fsMain(input: VertexOut) -> FragmentOut {
  var output: FragmentOut;
  output.color = input.color;
  output.viewDepth = input.viewDepth;
  return output;
}`;
const ADAPTER_WGSL = `struct Params { width: u32, height: u32, _pad: vec2<u32>, };
@group(0) @binding(0) var motionTexture: texture_2d<f32>;
@group(0) @binding(1) var colorTexture: texture_2d<f32>;
@group(0) @binding(2) var depthTexture: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> motionOut: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> colorOut: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> depthOut: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let coordinate = vec2<i32>(gid.xy);
  let index = gid.y * params.width + gid.x;
  motionOut[index] = textureLoad(motionTexture, coordinate, 0).xy;
  colorOut[index] = textureLoad(colorTexture, coordinate, 0);
  depthOut[index] = textureLoad(depthTexture, coordinate, 0).x;
}`;

async function run(): Promise<void> {
  if (!navigator.gpu) { report('skip', 'WebGPU is unavailable.'); return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { report('skip', 'No WebGPU adapter is available.'); return; }
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  const trackBuffer = (descriptor: GPUBufferDescriptor): GPUBuffer => {
    const buffer = device.createBuffer(descriptor);
    buffers.push(buffer);
    return buffer;
  };
  const trackTexture = (descriptor: GPUTextureDescriptor): GPUTexture => {
    const texture = device.createTexture(descriptor);
    textures.push(texture);
    return texture;
  };
  let controller: Awaited<ReturnType<typeof createTerraTaaHistoryGpuController>> | undefined;
  try {
    const pixels = WIDTH * HEIGHT;
    const maxAttachmentBytes = device.limits.maxColorAttachmentBytesPerSample;
    const fixtureBytes = pixels * 148 + TERRA_TAA_RASTER_HISTORY_POSITIONS.byteLength +
      TERRA_TAA_RASTER_HISTORY_VERTEX_COLORS.byteLength + TERRA_TAA_RASTER_HISTORY_INDICES.length * 4 +
      272 + 64 + 16;
    if (WIDTH > device.limits.maxTextureDimension2D || HEIGHT > device.limits.maxTextureDimension2D ||
        device.limits.maxColorAttachments < 2 || device.limits.maxStorageBuffersPerShaderStage < 6 ||
        maxAttachmentBytes < 20 || pixels * 16 > device.limits.maxStorageBufferBindingSize ||
        pixels * 44 > device.limits.maxBufferSize || fixtureBytes > 64 * 1024 * 1024) {
      report('skip', 'Required bounded MRT/storage/attachment limits are unavailable.');
      return;
    }
    const currentInput = copyCameraInput(0, 0);
    validateTerraTaaRasterMotionGpuLimits(currentInput, {
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
      maxTextureDimension2D: device.limits.maxTextureDimension2D,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
      maxColorAttachmentBytesPerSample: maxAttachmentBytes,
    });

    const colorBuffer = trackBuffer({ label: 'raster G-buffer color adapter output', size: pixels * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const depthBuffer = trackBuffer({ label: 'raster G-buffer depth adapter output', size: pixels * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const motionBuffer = trackBuffer({ label: 'raster motion adapter output', size: pixels * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const positions = trackBuffer({ label: 'static indexed positions', size: TERRA_TAA_RASTER_HISTORY_POSITIONS.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const colors = trackBuffer({ label: 'fixture linear vertex colors', size: TERRA_TAA_RASTER_HISTORY_VERTEX_COLORS.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const indices32 = new Uint32Array(TERRA_TAA_RASTER_HISTORY_INDICES);
    const indices = trackBuffer({ label: 'static indexed triangles', size: indices32.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    const motionUniform = trackBuffer({ label: 'raster motion matrices', size: 272, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const gbufferUniform = trackBuffer({ label: 'G-buffer view projection', size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const adapterUniform = trackBuffer({ label: 'raster-to-history adapter dimensions', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const readback = trackBuffer({ label: 'raster plus TAA frame readback', size: pixels * 44, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const motionTexture = trackTexture({ label: 'raster backward motion RG32F', size: { width: WIDTH, height: HEIGHT }, format: 'rg32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const motionDepth = trackTexture({ label: 'motion raster depth', size: { width: WIDTH, height: HEIGHT }, format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const gbufferColor = trackTexture({ label: 'fixture current linear color', size: { width: WIDTH, height: HEIGHT }, format: 'rgba32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const gbufferDepth = trackTexture({ label: 'fixture current positive view depth', size: { width: WIDTH, height: HEIGHT }, format: 'r32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const gbufferZ = trackTexture({ label: 'G-buffer depth test attachment', size: { width: WIDTH, height: HEIGHT }, format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    device.queue.writeBuffer(positions, 0, bytes(TERRA_TAA_RASTER_HISTORY_POSITIONS));
    device.queue.writeBuffer(colors, 0, bytes(TERRA_TAA_RASTER_HISTORY_VERTEX_COLORS));
    device.queue.writeBuffer(indices, 0, bytes(indices32));
    const dim = new ArrayBuffer(16);
    new DataView(dim).setUint32(0, WIDTH, true);
    new DataView(dim).setUint32(4, HEIGHT, true);
    device.queue.writeBuffer(adapterUniform, 0, new Uint8Array(dim));

    const motionModule = device.createShaderModule({ label: 'production raster motion WGSL', code: TERRA_TAA_RASTER_MOTION_WGSL });
    const gbufferModule = device.createShaderModule({ label: 'fixture static color/depth G-buffer', code: GBUFFER_WGSL });
    const adapterModule = device.createShaderModule({ label: 'fixture attachment-to-TAA-input adapter', code: ADAPTER_WGSL });
    for (const [name, module] of [['motion', motionModule], ['G-buffer', gbufferModule], ['adapter', adapterModule]] as const) {
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter(message => message.type === 'error');
      if (errors.length) throw new Error(name + ' WGSL compilation failed: ' + errors.map(message => message.message).join('; '));
    }

    device.pushErrorScope('validation');
    const motionPipeline = device.createRenderPipeline({
      label: 'depth-tested production static raster motion',
      layout: 'auto',
      vertex: { module: motionModule, entryPoint: 'vsMain', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
      fragment: { module: motionModule, entryPoint: 'fsMain', targets: [{ format: 'rg32float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const gbufferPipeline = device.createRenderPipeline({
      label: 'static indexed color and view-depth G-buffer',
      layout: 'auto',
      vertex: { module: gbufferModule, entryPoint: 'vsMain', buffers: [
        { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
        { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
      ] },
      fragment: { module: gbufferModule, entryPoint: 'fsMain', targets: [{ format: 'rgba32float' }, { format: 'r32float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const adapterPipeline = device.createComputePipeline({ label: 'raster attachment adapter to history buffers', layout: 'auto', compute: { module: adapterModule, entryPoint: 'main' } });

    const motionBind = device.createBindGroup({ layout: motionPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: motionUniform } }] });
    const gbufferBind = device.createBindGroup({ layout: gbufferPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: gbufferUniform } }] });
    const adapterBind = device.createBindGroup({ layout: adapterPipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: motionTexture.createView() },
      { binding: 1, resource: gbufferColor.createView() },
      { binding: 2, resource: gbufferDepth.createView() },
      { binding: 3, resource: { buffer: motionBuffer } },
      { binding: 4, resource: { buffer: colorBuffer } },
      { binding: 5, resource: { buffer: depthBuffer } },
      { binding: 6, resource: { buffer: adapterUniform } },
    ] });
    const pipelineValidation = await device.popErrorScope();
    if (pipelineValidation) throw new Error('raster/G-buffer/adapter pipeline validation failed: ' + pipelineValidation.message);

    controller = await createTerraTaaHistoryGpuController(device, {
      width: WIDTH, height: HEIGHT, historyWeight: 0.6,
      relativeDepthThreshold: 0.01, neighborhoodExpansion: 0.05,
    });

    let previousResolved: Float32Array | undefined;
    let previousDepth: Float32Array | undefined;
    let previousShift = 0;
    let maximumDelta = 0;
    let disoccluded = 0;
    const shifts = [0, 0.25, 0.5, 0.5];
    const samples = [4 * WIDTH + 4, 4 * WIDTH + 3, 4 * WIDTH + 1, 0];

    for (let frame = 0; frame < shifts.length; frame++) {
      const shift = shifts[frame]!;
      const cameraCut = frame === 3;
      if (cameraCut) {
        controller.reset();
        previousResolved = undefined;
        previousDepth = undefined;
      }
      const matrices = createTerraTaaRasterHistoryInput(shift, frame === 0 || cameraCut ? shift : previousShift);
      const motionInput = copyCameraInput(shift, frame === 0 || cameraCut ? shift : previousShift);
      const expectedMotion = rasterizeTerraTaaMotionReference(motionInput);
      const expectedGbuffer = rasterizeTerraTaaGBufferReference(matrices);
      if (frame > 0 && !cameraCut) {
        for (let i = 0; i < pixels; i++) {
          const oldZ = previousDepth![i]!;
          const currentZ = expectedGbuffer.viewDepth[i]!;
          if (currentZ > 0 && (oldZ === 0 || Math.abs(currentZ - oldZ) > 0.01)) disoccluded++;
        }
      }

      const packedMotion = packTerraTaaRasterMotionMatrices(motionInput, WIDTH, HEIGHT);
      device.queue.writeBuffer(motionUniform, 0, packedMotion);
      device.queue.writeBuffer(gbufferUniform, 0, bytes(matrices.currentViewProjection));
      const encoder = device.createCommandEncoder({ label: 'frame ' + frame + ' raster motion, G-buffer, adapter' });
      const motionPass = encoder.beginRenderPass({
        colorAttachments: [{ view: motionTexture.createView(), clearValue: { r: 1048577, g: 1048577, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: motionDepth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      motionPass.setPipeline(motionPipeline);
      motionPass.setBindGroup(0, motionBind);
      motionPass.setVertexBuffer(0, positions);
      motionPass.setIndexBuffer(indices, 'uint32');
      motionPass.drawIndexed(TERRA_TAA_RASTER_HISTORY_INDICES.length);
      motionPass.end();

      const gbufferPass = encoder.beginRenderPass({
        colorAttachments: [
          { view: gbufferColor.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
          { view: gbufferDepth.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: { view: gbufferZ.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      gbufferPass.setPipeline(gbufferPipeline);
      gbufferPass.setBindGroup(0, gbufferBind);
      gbufferPass.setVertexBuffer(0, positions);
      gbufferPass.setVertexBuffer(1, colors);
      gbufferPass.setIndexBuffer(indices, 'uint32');
      gbufferPass.drawIndexed(TERRA_TAA_RASTER_HISTORY_INDICES.length);
      gbufferPass.end();

      const adapterPass = encoder.beginComputePass({ label: 'raster attachments to TAA input buffers' });
      adapterPass.setPipeline(adapterPipeline);
      adapterPass.setBindGroup(0, adapterBind);
      adapterPass.dispatchWorkgroups(1, 1);
      adapterPass.end();
      device.queue.submit([encoder.finish()]);

      const resolvedFrame = controller.submitFrame({ currentColor: colorBuffer, currentDepth: depthBuffer, motion: motionBuffer });
      if (resolvedFrame.bypassed) throw new Error('TAA controller bypassed frame ' + frame + ': ' + String(controller.error));
      const expectedResolved = resolveTerraTaaImage({
        width: WIDTH, height: HEIGHT, historyWidth: WIDTH, historyHeight: HEIGHT,
        historyValid: previousResolved !== undefined && !cameraCut,
        currentColor: expectedGbuffer.color,
        currentDepth: expectedGbuffer.viewDepth,
        motion: expectedMotion,
        ...(previousResolved ? { historyColor: previousResolved } : {}),
        ...(previousDepth ? { historyDepth: previousDepth } : {}),
        historyWeight: 0.6, relativeDepthThreshold: 0.01, neighborhoodExpansion: 0.05,
      });
      if (resolvedFrame.historyUsed !== (frame > 0 && !cameraCut)) {
        throw new Error('history/reset state mismatch at frame ' + frame);
      }

      const colorOffset = pixels * 28;
      device.pushErrorScope('validation');
      const encoderRead = device.createCommandEncoder({ label: 'frame ' + frame + ' CPU-oracle readback' });
      encoderRead.copyBufferToBuffer(colorBuffer, 0, readback, 0, pixels * 16);
      encoderRead.copyBufferToBuffer(depthBuffer, 0, readback, pixels * 16, pixels * 4);
      encoderRead.copyBufferToBuffer(motionBuffer, 0, readback, pixels * 20, pixels * 8);
      encoderRead.copyBufferToBuffer(resolvedFrame.outputColor, 0, readback, colorOffset, pixels * 16);
      device.queue.submit([encoderRead.finish()]);
      const readbackValidation = await device.popErrorScope();
      if (readbackValidation) throw new Error('frame ' + frame + ' readback validation failed: ' + readbackValidation.message);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const actualColor = new Float32Array(mapped.slice(0, pixels * 16).buffer);
      const actualDepth = new Float32Array(mapped.slice(pixels * 16, pixels * 20).buffer);
      const actualMotion = new Float32Array(mapped.slice(pixels * 20, pixels * 28).buffer);
      const actualResolved = new Float32Array(mapped.slice(colorOffset, colorOffset + pixels * 16).buffer);

      for (const pixel of samples) {
        const rgba = pixel * 4;
        const mv = pixel * 2;
        for (let channel = 0; channel < 4; channel++) {
          maximumDelta = Math.max(maximumDelta, checkNear('frame ' + frame + ' G-buffer color pixel ' + pixel + ' channel ' + channel,
            actualColor[rgba + channel]!, expectedGbuffer.color[rgba + channel]!, 0.002));
        }
        maximumDelta = Math.max(maximumDelta, checkNear('frame ' + frame + ' G-buffer depth pixel ' + pixel,
          actualDepth[pixel]!, expectedGbuffer.viewDepth[pixel]!, 0.002));
        for (let channel = 0; channel < 2; channel++) {
          maximumDelta = Math.max(maximumDelta, checkNear('frame ' + frame + ' raster motion pixel ' + pixel + ' channel ' + channel,
            actualMotion[mv + channel]!, expectedMotion[mv + channel]!, 0.02));
        }
        for (let channel = 0; channel < 4; channel++) {
          maximumDelta = Math.max(maximumDelta, checkNear('frame ' + frame + ' TAA output pixel ' + pixel + ' channel ' + channel,
            actualResolved[rgba + channel]!, expectedResolved[rgba + channel]!, 0.003));
        }
      }
      previousResolved = expectedResolved;
      previousDepth = expectedGbuffer.viewDepth;
      previousShift = shift;
    }

    if (disoccluded === 0) throw new Error('moving camera did not produce depth/background disocclusion');
    report('pass', shifts.length + ' sequential static indexed raster frames passed through production motion WGSL, color/depth G-buffer, attachment adapter and ping-pong TAA controller. Camera moved across frames; frame 3 reset history; ' + disoccluded + ' CPU samples changed visible depth/background. Selected GPU readbacks matched CPU raster/resolve oracles; max delta ' + maximumDelta + '. Static geometry only: no skin/morph, no viewer integration, no TAA quality/performance claim.');
  } finally {
    if (controller) await controller.dispose();
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* partial allocation/device loss */ } }
    for (const texture of textures) { try { texture.destroy(); } catch { /* partial allocation/device loss */ } }
    try { device.destroy(); } catch { /* device loss */ }
  }
}

void run().catch(error => report('fail', error instanceof Error ? error.message : String(error)));
