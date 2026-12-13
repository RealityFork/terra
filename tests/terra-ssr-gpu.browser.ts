import {
  createTerraSsrGpuPass,
  terraSsrCpu,
  type TerraSsrCpuInput,
  type TerraSsrOptions,
} from '../src/terra/postprocess/ssr.ts';

const WIDTH = 64;
const HEIGHT = 32;
const NEAR = 1;
const FAR = 10;
const A = FAR / (NEAR - FAR);
const B = FAR * NEAR / (NEAR - FAR);
const PROJECTION = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, A, -1,
  0, 0, B, 0,
]);
const INVERSE_PROJECTION = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 0, 1 / B,
  0, 0, -1, A / B,
]);
const OPTIONS: TerraSsrOptions = {
  maxSteps: 64,
  maxDistance: 3,
  stepLength: 0.05,
  thickness: 0.05,
  selfBias: 0.25,
  strength: 0.8,
  edgeFadePixels: 0,
  roughness: 0.225,
};

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (mantissa / 1024);
  if (exponent === 31) return mantissa === 0 ? sign * Infinity : Number.NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + mantissa / 1024);
}

function addVertex(
  destination: number[],
  position: readonly [number, number, number],
  normal: readonly [number, number, number],
  radiance: readonly [number, number, number],
): void {
  destination.push(...position, ...normal, ...radiance);
}

function addQuad(
  destination: number[],
  center: readonly [number, number, number],
  tangent: readonly [number, number, number],
  bitangent: readonly [number, number, number],
  halfTangent: number,
  halfBitangent: number,
  normal: readonly [number, number, number],
  radiance: readonly [number, number, number],
): void {
  const point = (u: number, v: number): [number, number, number] => [
    center[0] + tangent[0] * u + bitangent[0] * v,
    center[1] + tangent[1] * u + bitangent[1] * v,
    center[2] + tangent[2] * u + bitangent[2] * v,
  ];
  const corners = [
    point(-halfTangent, -halfBitangent),
    point(halfTangent, -halfBitangent),
    point(halfTangent, halfBitangent),
    point(-halfTangent, halfBitangent),
  ];
  for (const index of [0, 1, 2, 0, 2, 3]) addVertex(destination, corners[index]!, normal, radiance);
}

function createSceneVertices(): Float32Array {
  const nx = Math.sqrt(0.75);
  const receiverNormal: [number, number, number] = [nx, 0, 0.5];
  const receiverCenter: [number, number, number] = [
    (((20 + 0.5) / WIDTH) * 2 - 1) * 2,
    (1 - ((16 + 0.5) / HEIGHT) * 2) * 2,
    -2,
  ];
  const view = receiverCenter.map((value) => -value);
  const viewLength = Math.hypot(...view);
  const incident = view.map((value) => -value / viewLength);
  const dot = incident[0]! * receiverNormal[0] + incident[1]! * receiverNormal[1] + incident[2]! * receiverNormal[2];
  const reflected = [
    incident[0]! - 2 * dot * receiverNormal[0],
    incident[1]! - 2 * dot * receiverNormal[1],
    incident[2]! - 2 * dot * receiverNormal[2],
  ];
  const reflectedLength = Math.hypot(...reflected);
  const hit = receiverCenter.map((value, axis) => value + reflected[axis]! / reflectedLength * 2) as [number, number, number];
  const vertices: number[] = [];
  const receiverTangent: [number, number, number] = [0.5, 0, -nx];
  addQuad(vertices, receiverCenter, receiverTangent, [0, 1, 0], 3, 1, receiverNormal, [0.05, 0.1, 0.2]);
  // A bright opaque panel sits directly on the projected reflection ray.
  addQuad(vertices, hit, [1, 0, 0], [0, 1, 0], 0.35, 0.35, [0, 0, 1], [3, 0.25, 0.05]);
  return new Float32Array(vertices);
}

function createReadback(device: GPUDevice, bytesPerRow: number): GPUBuffer {
  return device.createBuffer({
    label: 'SSR fixture texture readback',
    size: bytesPerRow * HEIGHT,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
}

async function mapReadback(buffer: GPUBuffer): Promise<ArrayBuffer> {
  await buffer.mapAsync(GPUMapMode.READ);
  const bytes = buffer.getMappedRange().slice(0);
  buffer.unmap();
  return bytes;
}

async function run(): Promise<void> {
  const status = document.querySelector<HTMLPreElement>('#result');
  assert(status, 'missing #result status element');
  const report: string[] = [];
  status.textContent = 'Running actual-geometry SSR GPU fixture…';
  let adapter: GPUAdapter | null = null;
  let device: GPUDevice | undefined;
  let pass: Awaited<ReturnType<typeof createTerraSsrGpuPass>> | undefined;
  const textures: GPUTexture[] = [];
  const buffers: GPUBuffer[] = [];
  try {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable');
    adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter');
    device = await adapter.requestDevice();
    device.lost.then((info) => { report.push('device lost: ' + info.message); });
    const limits = device.limits;
    pass = await createTerraSsrGpuPass(device, WIDTH, HEIGHT);

    const depthTexture = device.createTexture({
      label: 'rasterized SSR fixture forward-Z depth',
      size: [WIDTH, HEIGHT],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    textures.push(depthTexture);
    const normalTexture = device.createTexture({
      label: 'rasterized SSR fixture view-space normals',
      size: [WIDTH, HEIGHT],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    textures.push(normalTexture);
    const hdrTexture = device.createTexture({
      label: 'rasterized SSR fixture linear HDR radiance',
      size: [WIDTH, HEIGHT],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    textures.push(hdrTexture);

    const renderShader = device.createShaderModule({
      label: 'actual plane and source panel SSR fixture',
      code: `
struct Camera { projection: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
struct Input { @location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) radiance: vec3<f32> }
struct Output { @builtin(position) clip: vec4<f32>, @location(0) normal: vec3<f32>, @location(1) radiance: vec3<f32> }
@vertex fn vs(input: Input) -> Output {
  var output: Output;
  output.clip = camera.projection * vec4<f32>(input.position, 1.0);
  output.normal = input.normal;
  output.radiance = input.radiance;
  return output;
}
struct FragmentOutput { @location(0) hdr: vec4<f32>, @location(1) normal: vec4<f32> }
@fragment fn fs(input: Output) -> FragmentOutput {
  var output: FragmentOutput;
  output.hdr = vec4<f32>(input.radiance, 1.0);
  output.normal = vec4<f32>(normalize(input.normal), 1.0);
  return output;
}
`,
    });
    const compilation = await renderShader.getCompilationInfo();
    const compileErrors = compilation.messages.filter((message) => message.type === 'error');
    if (compileErrors.length) throw new Error('Fixture geometry WGSL compile failed: ' + compileErrors.map((item) => item.message).join('; '));
    const cameraBuffer = device.createBuffer({
      label: 'SSR fixture perspective projection',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    buffers.push(cameraBuffer);
    device.queue.writeBuffer(cameraBuffer, 0, PROJECTION);
    const cameraLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 64 } }],
    });
    const cameraBindGroup = device.createBindGroup({
      layout: cameraLayout,
      entries: [{ binding: 0, resource: { buffer: cameraBuffer } }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [cameraLayout] });
    const geometryPipeline = device.createRenderPipeline({
      label: 'SSR fixture real geometry G-buffer pipeline',
      layout: pipelineLayout,
      vertex: {
        module: renderShader,
        entryPoint: 'vs',
        buffers: [{
          arrayStride: 36,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x3' },
          ],
        }],
      },
      fragment: {
        module: renderShader,
        entryPoint: 'fs',
        targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const sourceVertices = createSceneVertices();
    const vertexBuffer = device.createBuffer({
      label: 'SSR fixture receiver plane and bright source panel',
      size: sourceVertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(vertexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, sourceVertices);

    const depthRowBytes = Math.ceil(WIDTH * 4 / 256) * 256;
    const colorRowBytes = Math.ceil(WIDTH * 8 / 256) * 256;
    const depthReadback = createReadback(device, depthRowBytes);
    const normalReadback = createReadback(device, colorRowBytes);
    const hdrReadback = createReadback(device, colorRowBytes);
    const ssrReadback = createReadback(device, colorRowBytes);
    buffers.push(depthReadback, normalReadback, hdrReadback, ssrReadback);

    const encoder = device.createCommandEncoder({ label: 'rasterize geometry, trace screen rays and capture fixture inputs' });
    const render = encoder.beginRenderPass({
      label: 'rasterize actual opaque receiver and bright source',
      colorAttachments: [
        { view: hdrTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: normalTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: { view: depthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    render.setPipeline(geometryPipeline);
    render.setBindGroup(0, cameraBindGroup);
    render.setVertexBuffer(0, vertexBuffer);
    render.draw(sourceVertices.length / 9);
    render.end();

    pass.encode(encoder, { depth: depthTexture, normals: normalTexture, hdr: hdrTexture }, {
      projection: PROJECTION,
      inverseProjection: INVERSE_PROJECTION,
    }, OPTIONS);

    encoder.copyTextureToBuffer({ texture: depthTexture, aspect: 'depth-only' }, { buffer: depthReadback, bytesPerRow: depthRowBytes, rowsPerImage: HEIGHT }, [WIDTH, HEIGHT, 1]);
    encoder.copyTextureToBuffer({ texture: normalTexture }, { buffer: normalReadback, bytesPerRow: colorRowBytes, rowsPerImage: HEIGHT }, [WIDTH, HEIGHT, 1]);
    encoder.copyTextureToBuffer({ texture: hdrTexture }, { buffer: hdrReadback, bytesPerRow: colorRowBytes, rowsPerImage: HEIGHT }, [WIDTH, HEIGHT, 1]);
    encoder.copyTextureToBuffer({ texture: pass.outputTexture }, { buffer: ssrReadback, bytesPerRow: colorRowBytes, rowsPerImage: HEIGHT }, [WIDTH, HEIGHT, 1]);
    device.queue.submit([encoder.finish()]);

    const [depthBytes, normalBytes, hdrBytes, ssrBytes] = await Promise.all([
      mapReadback(depthReadback), mapReadback(normalReadback), mapReadback(hdrReadback), mapReadback(ssrReadback),
    ]);
    const depthView = new DataView(depthBytes);
    const normalView = new DataView(normalBytes);
    const hdrView = new DataView(hdrBytes);
    const ssrView = new DataView(ssrBytes);
    const depth = new Float32Array(WIDTH * HEIGHT);
    const normals = new Float32Array(WIDTH * HEIGHT * 3);
    const hdr = new Float32Array(WIDTH * HEIGHT * 4);
    const gpuSsr = new Float32Array(WIDTH * HEIGHT * 4);
    for (let y = 0; y < HEIGHT; y += 1) {
      for (let x = 0; x < WIDTH; x += 1) {
        const pixel = y * WIDTH + x;
        depth[pixel] = depthView.getFloat32(y * depthRowBytes + x * 4, true);
        const colorByte = y * colorRowBytes + x * 8;
        for (let c = 0; c < 4; c += 1) {
          hdr[pixel * 4 + c] = halfToFloat(hdrView.getUint16(colorByte + c * 2, true));
          gpuSsr[pixel * 4 + c] = halfToFloat(ssrView.getUint16(colorByte + c * 2, true));
          if (c < 3) normals[pixel * 3 + c] = halfToFloat(normalView.getUint16(colorByte + c * 2, true));
        }
      }
    }
    const cpu = terraSsrCpu({ width: WIDTH, height: HEIGHT, depth, normals, hdr, projection: PROJECTION, inverseProjection: INVERSE_PROJECTION } satisfies TerraSsrCpuInput, OPTIONS);
    let maxDelta = 0;
    for (let i = 0; i < gpuSsr.length; i += 1) maxDelta = Math.max(maxDelta, Math.abs(gpuSsr[i]! - cpu[i]!));
    const receiverIndex = (16 * WIDTH + 20) * 4;
    const reflected = Array.from(gpuSsr.slice(receiverIndex, receiverIndex + 4));
    assert(reflected[0]! > 2.5 && reflected[1]! > 0.2 && reflected[2]! > 0.02 && reflected[3]! > 0.05,
      'receiver plane did not obtain the bright panel radiance hit; got ' + reflected.join(','));
    assert(maxDelta < 0.03, 'SSR GPU/CPU fixture mismatch max component delta=' + maxDelta);
    const backgroundIndex = 0;
    assert(gpuSsr.slice(backgroundIndex, backgroundIndex + 4).every((value) => Math.abs(value) < 1e-4),
      'clear-background pixels must return zero reflection/confidence');
    report.push('PASS actual rasterized tilted receiver reflected the bright opaque panel: ' + reflected.map((value) => value.toFixed(4)).join(', '));
    report.push('PASS same-frame forward-Z depth + view-space normal + linear HDR GPU input matches CPU oracle; max component delta=' + maxDelta.toExponential(3));
    report.push('No environment fallback: clear/background and misses return zero confidence. Supports only finite forward-Z perspective; off-screen/occluded geometry is unavailable.');
    report.push('Adapter reported maxTextureDimension2D=' + limits.maxTextureDimension2D + '; no performance or general visual-quality claim.');
    status.textContent = report.join('\n');
  } catch (error) {
    const message = error instanceof Error ? error.stack || error.message : String(error);
    status.textContent = 'FAIL\n' + message + (report.length ? '\n' + report.join('\n') : '');
    throw error;
  } finally {
    if (device) {
      try { await device.queue.onSubmittedWorkDone(); } catch { /* device loss */ }
    }
    try { pass?.dispose(); } catch { /* best-effort fixture teardown */ }
    for (const buffer of buffers) try { buffer.destroy(); } catch { /* best-effort fixture teardown */ }
    for (const texture of textures) try { texture.destroy(); } catch { /* best-effort fixture teardown */ }
    try { device?.destroy(); } catch { /* device loss */ }
  }
}

void run().catch((error: unknown) => {
  const status = document.querySelector<HTMLPreElement>('#result');
  if (status && !status.textContent?.startsWith('FAIL')) {
    status.textContent = 'FAIL\n' + (error instanceof Error ? error.message : String(error));
  }
});
