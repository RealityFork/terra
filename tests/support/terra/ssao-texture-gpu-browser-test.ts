import {
  computeTerraTextureSsaoReference,
  createTerraTextureSsaoGpuPass,
  type TerraTextureSsaoCpuInput,
  type TerraTextureSsaoProjection,
} from '../../../src/terra/postprocess/ssao-texture-gpu.ts';

const WIDTH = 17;
const HEIGHT = 13;
const OPTIONS = { radius: 1, bias: 0.01, sampleRadiusPixels: 1, intensity: 1 };

function makePerspective(): TerraTextureSsaoProjection {
  const near = 0.1, far = 10, f = 1 / Math.tan(Math.PI / 6), aspect = WIDTH / HEIGHT;
  const a = -far / (far - near), b = -near * far / (far - near);
  const projection = new Float32Array(16);
  projection[0] = f / aspect;
  projection[5] = f;
  projection[10] = a;
  projection[11] = -1;
  projection[14] = b;
  const inverseProjection = new Float32Array(16);
  inverseProjection[0] = aspect / f;
  inverseProjection[5] = 1 / f;
  inverseProjection[11] = 1 / b;
  inverseProjection[14] = -1;
  inverseProjection[15] = a / b;
  return { projection, inverseProjection };
}

function makeOrthographic(): TerraTextureSsaoProjection {
  const near = 0.1, far = 10, a = -1 / (far - near), b = -near / (far - near);
  const projection = new Float32Array(16);
  projection[0] = 0.5;
  projection[5] = 0.5;
  projection[10] = a;
  projection[14] = b;
  projection[15] = 1;
  const inverseProjection = new Float32Array(16);
  inverseProjection[0] = 2;
  inverseProjection[5] = 2;
  inverseProjection[10] = 1 / a;
  inverseProjection[14] = -b / a;
  inverseProjection[15] = 1;
  return { projection, inverseProjection };
}

function depthAt(projection: ArrayLike<number>, viewZ: number): number {
  return (projection[10]! * viewZ + projection[14]!) / (projection[11]! * viewZ + projection[15]!);
}

const depthFillWGSL = `
struct Fill {
  baseDepth: f32,
  frontDepth: f32,
  center: vec2<u32>,
  foreground: u32,
  padding: u32,
}
struct VertexOut { @builtin(position) position: vec4<f32>, }
@group(0) @binding(0) var<uniform> fill: Fill;
@vertex
fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
  );
  var out: VertexOut;
  out.position = vec4<f32>(positions[index], 0.0, 1.0);
  return out;
}
@fragment
fn fs(input: VertexOut) -> @builtin(frag_depth) f32 {
  let pixel = vec2<u32>(input.position.xy);
  if (pixel.x == 0u && pixel.y == 0u) { return 1.0; }
  if (fill.foreground != 0u && all(pixel == fill.center)) { return fill.frontDepth; }
  return fill.baseDepth;
}
`;

function setDepthFill(device: GPUDevice, depthTexture: GPUTexture, pipeline: GPURenderPipeline,
  bindGroup: GPUBindGroup, uniformBuffer: GPUBuffer, flatDepth: number, frontDepth: number, foreground: boolean): void {
  const data = new DataView(new ArrayBuffer(32));
  data.setFloat32(0, flatDepth, true);
  data.setFloat32(4, frontDepth, true);
  data.setUint32(8, Math.floor(WIDTH / 2), true);
  data.setUint32(12, Math.floor(HEIGHT / 2), true);
  data.setUint32(16, foreground ? 1 : 0, true);
  device.queue.writeBuffer(uniformBuffer, 0, new Uint8Array(data.buffer));
  const encoder = device.createCommandEncoder({ label: 'Fixture depth prepass' });
  const pass = encoder.beginRenderPass({
    label: 'Fixture depth fill',
    colorAttachments: [],
    depthStencilAttachment: {
      view: depthTexture.createView(),
      depthClearValue: 1,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    },
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

function cpuInput(kind: 'perspective' | 'orthographic', foreground: boolean, flatViewZ = -4, frontViewZ = -3.5): TerraTextureSsaoCpuInput {
  const matrices = kind === 'perspective' ? makePerspective() : makeOrthographic();
  const flat = Math.fround(depthAt(matrices.projection, flatViewZ));
  const front = Math.fround(depthAt(matrices.projection, frontViewZ));
  const depth = new Float32Array(WIDTH * HEIGHT).fill(flat);
  const normals = new Float32Array(WIDTH * HEIGHT * 3);
  for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel += 1) {
    normals[pixel * 3] = 0.5;
    normals[pixel * 3 + 1] = 0.25;
    normals[pixel * 3 + 2] = 0.75;
  }
  depth[0] = 1;
  normals[0] = normals[1] = normals[2] = 0;
  if (foreground) depth[Math.floor(HEIGHT / 2) * WIDTH + Math.floor(WIDTH / 2)] = front;
  return { width: WIDTH, height: HEIGHT, depth, normals, ...matrices };
}

export async function runTerraTextureSsaoGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  let pass: Awaited<ReturnType<typeof createTerraTextureSsaoGpuPass>> | undefined;
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) =>
    diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  void device.lost.then((info) => diagnostics.push('device lost: ' + info.message));
  try {
    const depthTexture = device.createTexture({
      label: 'Fixture caller-owned depth32float',
      size: [WIDTH, HEIGHT],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const normalTexture = device.createTexture({
      label: 'Fixture caller-owned view normals',
      size: [WIDTH, HEIGHT],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    ownedTextures.push(depthTexture, normalTexture);
    const normalData = new Uint16Array(WIDTH * HEIGHT * 4);
    for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel += 1) {
      // Exact binary fractions in Float16 exercise xyz unpacking without conversion ambiguity.
      normalData[pixel * 4] = 0x3800;
      normalData[pixel * 4 + 1] = 0x3400;
      normalData[pixel * 4 + 2] = 0x3a00;
      normalData[pixel * 4 + 3] = 0x3c00;
    }
    normalData[0] = normalData[1] = normalData[2] = normalData[3] = 0;
    // Normal alpha is intentionally irrelevant to the visibility pass.
    normalData[(Math.floor(HEIGHT / 2) * WIDTH + Math.floor(WIDTH / 2)) * 4 + 3] = 0;
    device.queue.writeTexture(
      { texture: normalTexture },
      new Uint8Array(normalData.buffer),
      { bytesPerRow: WIDTH * 8, rowsPerImage: HEIGHT },
      [WIDTH, HEIGHT],
    );

    const fillUniform = device.createBuffer({
      label: 'Fixture depth fill parameters',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(fillUniform);
    const fillModule = device.createShaderModule({ label: 'Fixture depth fill WGSL', code: depthFillWGSL });
    const fillCompile = await fillModule.getCompilationInfo();
    const fillErrors = fillCompile.messages.filter((message) => message.type === 'error');
    if (fillErrors.length) throw new Error('Depth fill WGSL failed: ' + fillErrors.map((item) => item.message).join('; '));
    const fillPipeline = device.createRenderPipeline({
      label: 'Fixture depth fill pipeline',
      layout: 'auto',
      vertex: { module: fillModule, entryPoint: 'vs' },
      fragment: { module: fillModule, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    const fillBindGroup = device.createBindGroup({
      layout: fillPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: fillUniform } }],
    });
    pass = await createTerraTextureSsaoGpuPass(device, {
      width: WIDTH, height: HEIGHT, depthTexture, normalTexture,
    });
    const bytesPerRow = Math.ceil((WIDTH * 4) / 256) * 256;
    const readback = device.createBuffer({
      label: 'Fixture-only AO readback',
      size: bytesPerRow * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(readback);
    const lines: string[] = [];
    for (const kind of ['perspective', 'orthographic'] as const) {
      const matrices = kind === 'perspective' ? makePerspective() : makeOrthographic();
      for (const foreground of [false, true]) {
        const input = cpuInput(kind, foreground);
        const flatDepth = Math.fround(depthAt(matrices.projection, -4));
        const frontDepth = Math.fround(depthAt(matrices.projection, -3.5));
        setDepthFill(device, depthTexture, fillPipeline, fillBindGroup, fillUniform,
          flatDepth, frontDepth, foreground);
        const output = pass.encode(matrices, OPTIONS);
        const encoder = device.createCommandEncoder({ label: kind + ' AO readback' });
        encoder.copyTextureToBuffer(
          { texture: output },
          { buffer: readback, bytesPerRow, rowsPerImage: HEIGHT },
          [WIDTH, HEIGHT],
        );
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(readback.getMappedRange().slice(0));
        readback.unmap();
        const cpu = computeTerraTextureSsaoReference(input, OPTIONS);
        let darkened = false;
        for (let y = 0; y < HEIGHT; y += 1) {
          for (let x = 0; x < WIDTH; x += 1) {
            const index = y * bytesPerRow + x * 4;
            const pixel = y * WIDTH + x;
            const actual = bytes[index]! / 255;
            const expected = cpu[pixel]!;
            if (bytes[index + 1] !== bytes[index] || bytes[index + 2] !== bytes[index] || bytes[index + 3] !== 255) {
              throw new Error(kind + ' pixel=' + pixel + ' output must be grayscale visibility with alpha 1');
            }
            if (Math.abs(actual - expected) > 2 / 255 + 1e-5) {
              throw new Error(kind + ' foreground=' + foreground + ' pixel=' + pixel +
                ' GPU=' + actual + ' CPU=' + expected);
            }
            if (foreground && x === 0 && y === 0 && bytes[index] !== 255) {
              throw new Error(kind + ' background pixel is not white');
            }
            if (foreground && expected < 0.999 && actual < 0.999) darkened = true;
          }
        }
        if (foreground && !darkened) throw new Error(kind + ' foreground occluder did not reduce neighboring visibility');
        lines.push('PASS ' + kind + (foreground ? ' foreground occluder' : ' flat/background') +
          ': texture-only GPU pass matches CPU reference');
      }
    }
    for (const kind of ['perspective', 'orthographic'] as const) {
      const matrices = kind === 'perspective' ? makePerspective() : makeOrthographic();
      const farZ = -9.999995, frontZ = -9.9;
      const input = cpuInput(kind, true, farZ, frontZ);
      const farDepth = Math.fround(depthAt(matrices.projection, farZ));
      const frontDepth = Math.fround(depthAt(matrices.projection, frontZ));
      if (!(farDepth >= 0.999999 && farDepth < 1)) throw new Error(kind + ' far-plane edge fixture is outside the background tolerance band');
      setDepthFill(device, depthTexture, fillPipeline, fillBindGroup, fillUniform, farDepth, frontDepth, true);
      const output = pass.encode(matrices, OPTIONS);
      const encoder = device.createCommandEncoder({ label: kind + ' near-far AO readback' });
      encoder.copyTextureToBuffer(
        { texture: output },
        { buffer: readback, bytesPerRow, rowsPerImage: HEIGHT },
        [WIDTH, HEIGHT],
      );
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const cpu = computeTerraTextureSsaoReference(input, OPTIONS);
      let darkened = false;
      for (let y = 0; y < HEIGHT; y += 1) for (let x = 0; x < WIDTH; x += 1) {
        const pixel = y * WIDTH + x;
        const index = y * bytesPerRow + x * 4;
        const actual = bytes[index]! / 255;
        if (bytes[index + 1] !== bytes[index] || bytes[index + 2] !== bytes[index] || bytes[index + 3] !== 255) {
          throw new Error(kind + ' near-far pixel=' + pixel + ' has non-grayscale/alpha output');
        }
        if (Math.abs(actual - cpu[pixel]!) > 2 / 255 + 1e-5) {
          throw new Error(kind + ' near-far pixel=' + pixel + ' GPU=' + actual + ' CPU=' + cpu[pixel]);
        }
        if (cpu[pixel]! < 0.999 && actual < 0.999) darkened = true;
      }
      if (!darkened) throw new Error(kind + ' geometry below far depth was incorrectly treated as background');
      lines.push('PASS ' + kind + ' valid geometry immediately below far depth remains visible to SSAO');
    }
    if (diagnostics.length) throw new Error('WebGPU diagnostic: ' + diagnostics.join('; '));
    pass.dispose();
    return lines.join('\\n');
  } finally {
    pass?.dispose();
    for (const buffer of ownedBuffers) { try { buffer.destroy(); } catch {} }
    for (const texture of ownedTextures) { try { texture.destroy(); } catch {} }
    try { device.destroy(); } catch {}
  }
}
