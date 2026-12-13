import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB, type StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { createViewerTexcoord1Geometry } from '../src/terra/viewer/materials/viewer-texcoord1-geometry.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
const drawItems: Array<{
  entry: ReturnType<typeof createViewerTexcoord1Geometry>;
  vertex: GPUBuffer;
  uv1: GPUBuffer;
  group: GPUBindGroup;
}> = [];

function report(state: 'running' | 'pass' | 'fail', message: string): void {
  status!.dataset.state = state;
  status!.textContent = message;
}
function ensure(value: boolean, message: string): asserts value {
  if (!value) throw new Error(message);
}
function align4(value: number): number { return Math.ceil(value / 4) * 4; }
function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  output.set(bin, binOffset + 8);
  return output;
}
function makeFixtureGlb(): Uint8Array {
  const leftPositions = new Float32Array([
    -1, -1, 0, 0, -1, 0, 0, 1, 0, -1, -1, 0, 0, 1, 0, -1, 1, 0,
  ]);
  const rightPositions = new Float32Array([
    0, -1, 0, 1, -1, 0, 1, 1, 0, 0, -1, 0, 1, 1, 0, 0, 1, 0,
  ]);
  const leftUv0 = new Float32Array(12);
  const rightUv0 = new Float32Array(12);
  leftUv0.fill(0.25);
  rightUv0.fill(0.25);
  const leftUv1 = new Float32Array(12);
  const rightUv1 = new Float32Array(12);
  for (let vertex = 0; vertex < 6; vertex += 1) {
    leftUv1[vertex * 2] = 0.25;
    leftUv1[vertex * 2 + 1] = 0.75;
    rightUv1[vertex * 2] = 0.75;
    rightUv1[vertex * 2 + 1] = 0.25;
  }
  const streams = [leftPositions, rightPositions, leftUv0, rightUv0, leftUv1, rightUv1]
    .map((values) => new Uint8Array(values.buffer.slice(0)));
  const offsets: number[] = [];
  let byteLength = 0;
  for (const stream of streams) {
    offsets.push(byteLength);
    byteLength += stream.byteLength;
  }
  const bin = new Uint8Array(byteLength);
  streams.forEach((stream, index) => bin.set(stream, offsets[index]!));
  const views = streams.map((stream, index) => ({
    buffer: 0, byteOffset: offsets[index], byteLength: stream.byteLength, target: 34962,
  }));
  return packGlb({
    asset: { version: '2.0', generator: 'Terra TEXCOORD_1 packed-stream GPU fixture' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: views,
    accessors: [
      { bufferView: 0, componentType: 5126, count: 6, type: 'VEC3', min: [-1, -1, 0], max: [0, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 6, type: 'VEC3', min: [0, -1, 0], max: [1, 1, 0] },
      { bufferView: 2, componentType: 5126, count: 6, type: 'VEC2' },
      { bufferView: 3, componentType: 5126, count: 6, type: 'VEC2' },
      { bufferView: 4, componentType: 5126, count: 6, type: 'VEC2' },
      { bufferView: 5, componentType: 5126, count: 6, type: 'VEC2' },
    ],
    textures: [{}],
    materials: [
      { pbrMetallicRoughness: { baseColorTexture: { index: 0, texCoord: 0 } } },
      { pbrMetallicRoughness: { baseColorTexture: { index: 0, texCoord: 1 } } },
    ],
    meshes: [{
      primitives: [
        { attributes: { POSITION: 0, TEXCOORD_0: 2, TEXCOORD_1: 4 }, material: 0 },
        { attributes: { POSITION: 1, TEXCOORD_0: 3, TEXCOORD_1: 5 }, material: 1 },
      ],
    }],
  }, bin);
}
function exactBytes(values: ArrayLike<number>): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.length));
  for (let i = 0; i < values.length; i += 1) bytes[i] = values[i]!;
  return bytes;
}
function exactFloatBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter.');
  const device = await adapter.requestDevice();
  const resources: Array<{ destroy(): void }> = [];
  try {
    const glb = makeFixtureGlb();
    const parsed = parseGLB(glb);
    const document = parsed.json as Record<string, unknown>;
    const imported = parseStaticGLB(glb, { textureHandling: 'external' });
    ensure(imported.primitives.length === 2 && imported.materials.length === 2,
      'GLB must import two material-bound primitives.');
    const materials = document.materials as Array<Record<string, unknown>>;
    const rawMaterial0 = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
    const rawMaterial1 = materials[1]!.pbrMetallicRoughness as Record<string, unknown>;
    ensure((rawMaterial0.baseColorTexture as Record<string, unknown>).texCoord === 0 &&
      (rawMaterial1.baseColorTexture as Record<string, unknown>).texCoord === 1,
      'The two materials must select different UV sets.');

    const prepared = imported.primitives.map((primitive: StaticPrimitive) =>
      createViewerTexcoord1Geometry(primitive));
    ensure(prepared.every((entry) => entry.vertexCount === 6),
      'Flat triangle expansion expected 6 packed vertices; got ' +
      JSON.stringify(prepared.map((entry, index) => ({
        vertices: entry.vertexCount,
        normals: imported.primitives[index]?.normals?.length ?? null,
        indices: imported.primitives[index]?.indices.length,
        mesh: imported.primitives[index]?.meshIndex,
        primitive: imported.primitives[index]?.primitiveIndex,
      }))));
    const module = device.createShaderModule({
      label: 'actual GLB UV0/UV1 packed stream readback',
      code: [
        'struct SelectUv { useUv1: u32, padding0: u32, padding1: u32, padding2: u32, }',
        '@group(0) @binding(0) var<uniform> selection: SelectUv;',
        '@group(0) @binding(1) var image: texture_2d<f32>;',
        '@group(0) @binding(2) var imageSampler: sampler;',
        'struct VertexInput { @location(0) position: vec3<f32>, @location(2) uv0: vec2<f32>, @location(5) uv1: vec2<f32>, }',
        'struct VertexOutput { @builtin(position) position: vec4<f32>, @location(0) uv0: vec2<f32>, @location(1) uv1: vec2<f32>, }',
        '@vertex fn vertexMain(input: VertexInput) -> VertexOutput {',
        '  var output: VertexOutput;',
        '  output.position = vec4<f32>(input.position, 1.0);',
        '  output.uv0 = input.uv0;',
        '  output.uv1 = input.uv1;',
        '  return output;',
        '}',
        '@fragment fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {',
        '  let uv = select(input.uv0, input.uv1, selection.useUv1 != 0u);',
        '  return textureSample(image, imageSampler, uv);',
        '}',
      ].join('\n'),
    });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    ensure(errors.length === 0, 'WGSL compilation failed: ' + errors.map((error) => error.message).join(' | '));

    const pipeline = device.createRenderPipeline({
      label: 'two material UV set raster readback',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 64, attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' },
          ] },
          { arrayStride: 8, attributes: [{ shaderLocation: 5, offset: 0, format: 'float32x2' }] },
        ],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const image = device.createTexture({
      label: 'distinct UV0 and UV1 sample texels',
      size: [2, 2, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const target = device.createTexture({
      label: 'two material UV-set output',
      size: [4, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'two material pixel readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(image, target, readback);
    device.queue.writeTexture(
      { texture: image },
      exactBytes([
        255, 0, 0, 255, 0, 255, 0, 255,
        0, 0, 255, 255, 255, 255, 255, 255,
      ]),
      { bytesPerRow: 8, rowsPerImage: 2 },
      { width: 2, height: 2, depthOrArrayLayers: 1 },
    );
    const sampler = device.createSampler({
      minFilter: 'nearest', magFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    for (let index = 0; index < 2; index += 1) {
      const entry = prepared[index]!;
      const primitive = imported.primitives[index]!;
      const info = imported.materials[index]!.textureInfos?.baseColor;
      ensure(info !== null && info !== undefined, 'each material must retain its source TextureInfo');
      const selector = (info.texCoord ?? 0) as number;
      const vertex = device.createBuffer({
        label: 'GLB primitive ' + index + ' existing packed geometry',
        size: entry.geometry.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      const uv1 = device.createBuffer({
        label: 'GLB primitive ' + index + ' packed UV1 stream',
        size: entry.texcoord1.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      const selection = device.createBuffer({
        label: 'GLB material ' + primitive.materialIndex + ' UV selection',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      resources.push(vertex, uv1, selection);
      device.queue.writeBuffer(vertex, 0, exactFloatBytes(entry.geometry.vertices));
      device.queue.writeBuffer(uv1, 0, exactFloatBytes(entry.texcoord1));
      device.queue.writeBuffer(selection, 0, new Uint32Array([selector, 0, 0, 0]));
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: selection } },
          { binding: 1, resource: image.createView() },
          { binding: 2, resource: sampler },
        ],
      });
      drawItems.push({ entry, vertex, uv1, group });
    }

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'actual GLB UV1 stream draw' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    for (const item of drawItems) {
      pass.setBindGroup(0, item.group);
      pass.setVertexBuffer(0, item.vertex);
      pass.setVertexBuffer(1, item.uv1);
      pass.draw(item.entry.vertexCount);
    }
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 4, height: 1, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    const validationError = await device.popErrorScope();
    ensure(!validationError, 'WebGPU validation failed: ' + (validationError?.message ?? ''));
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange()).slice(0, 16);
    readback.unmap();
    const leftPixel = Array.from(pixels.subarray(4, 8));
    const rightPixel = Array.from(pixels.subarray(8, 12));
    ensure(leftPixel.every((value, i) => value === [255, 0, 0, 255][i]),
      'Material 0 must sample UV0 red texel after flat-normal triangle expansion: ' + JSON.stringify(leftPixel));
    ensure(rightPixel.every((value, i) => value === [0, 255, 0, 255][i]),
      'Material 1 must sample UV1 green texel after flat-normal triangle expansion: ' + JSON.stringify(rightPixel));

    report('pass',
      'PASS — actual GLB import → UV1 packed stream → GPU raster; material 0 sampled TEXCOORD_0 red [255,0,0,255], material 1 sampled TEXCOORD_1 green [0,255,0,255]. Both primitives omit NORMAL, so UV1 is checked through the existing flat-triangle expansion remap.');
  } catch (error) {
    report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error)));
  } finally {
    for (const resource of resources) {
      try { resource.destroy(); } catch {}
    }
    device.destroy();
  }
}

void run();
