import { parseGLB } from '../../../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../../../src/terra/gltf/gltf-static-mesh.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './fixtures/viewer-pbr-texture-uv-fixture.ts';
import { createInterleavedGeometry } from '../../../src/terra/viewer/viewer-geometry.ts';
import {
  packViewerPbrTextureUvTransforms,
  prepareViewerPbrTextureUvTransforms,
  TERRA_VIEWER_PBR_TEXTURE_UV_WGSL,
} from '../../../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
function report(state: 'running' | 'pass' | 'fail', message: string): void {
  status!.dataset.state = state;
  status!.textContent = message;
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
function ensure(value: boolean, message: string): asserts value {
  if (!value) throw new Error(message);
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter.');
  const device = await adapter.requestDevice();
  const resources: Array<{ destroy(): void }> = [];
  try {
    const glb = buildViewerPbrTextureUvFixtureGlb();
    const document = parseGLB(glb).json as Record<string, unknown>;
    const imported = parseStaticGLB(glb, { textureHandling: 'external', textureTransformHandling: 'external' });
    const primitive = imported.primitives[0];
    ensure(primitive !== undefined, 'GLB must import one mesh primitive.');
    const perMaterial = prepareViewerPbrTextureUvTransforms(document, imported.primitives, { enabled: true });
    const transforms = perMaterial.get(0);
    ensure(transforms?.metallicRoughness !== undefined && transforms.emissive !== undefined,
      'Both independent transforms must resolve for the selected material.');
    const packed = packViewerPbrTextureUvTransforms(transforms);
    const geometry = createInterleavedGeometry(primitive);
    ensure(geometry.indices.length === 3, 'Fixture should pack one full-screen triangle.');

    const module = device.createShaderModule({
      label: 'independent MR/emissive UV transform probe',
      code: `
        struct TextureUvRows {
          mrRow0: vec4<f32>,
          mrRow1: vec4<f32>,
          emissiveRow0: vec4<f32>,
          emissiveRow1: vec4<f32>,
        }
        @group(0) @binding(0) var<uniform> uvRows: TextureUvRows;
        @group(0) @binding(1) var mrTexture: texture_2d<f32>;
        @group(0) @binding(2) var mrSampler: sampler;
        @group(0) @binding(3) var emissiveTexture: texture_2d<f32>;
        @group(0) @binding(4) var emissiveSampler: sampler;
        struct VertexInput {
          @location(0) position: vec3<f32>,
          @location(2) uv: vec2<f32>,
        }
        struct VertexOutput {
          @builtin(position) position: vec4<f32>,
          @location(0) uv: vec2<f32>,
        }
        @vertex fn vertexMain(input: VertexInput) -> VertexOutput {
          var output: VertexOutput;
          output.position = vec4<f32>(input.position, 1.0);
          output.uv = input.uv;
          return output;
        }
        ${TERRA_VIEWER_PBR_TEXTURE_UV_WGSL}
        @fragment fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
          let mrUv = terraViewerTransformTextureUvRows(input.uv, uvRows.mrRow0, uvRows.mrRow1);
          let emissiveUv = terraViewerTransformTextureUvRows(input.uv, uvRows.emissiveRow0, uvRows.emissiveRow1);
          let mr = textureSample(mrTexture, mrSampler, mrUv).gb;
          let emissive = textureSample(emissiveTexture, emissiveSampler, emissiveUv).r;
          return vec4<f32>(mr, emissive, 1.0);
        }
      `,
    });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((entry) => entry.type === 'error');
    ensure(shaderErrors.length === 0, 'WGSL compilation failed: ' + shaderErrors.map((entry) => entry.message).join(' | '));

    const uniform = device.createBuffer({
      label: 'packed independent material UV rows',
      size: packed.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const vertex = device.createBuffer({
      label: 'production packed triangle geometry',
      size: geometry.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const mrTexture = device.createTexture({
      label: 'linear metallic-roughness decoy and target texels',
      size: [2, 2, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const emissiveTexture = device.createTexture({
      label: 'sRGB emissive decoy and target texels',
      size: [2, 2, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const target = device.createTexture({
      label: 'independent material UV sample output',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'material UV pixel readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(uniform, vertex, mrTexture, emissiveTexture, target, readback);

    device.queue.writeBuffer(uniform, 0, exactFloatBytes(packed));
    device.queue.writeBuffer(vertex, 0, exactFloatBytes(geometry.vertices));
    device.queue.writeTexture(
      { texture: mrTexture },
      exactBytes([
        10, 20, 30, 255,  40, 204, 51, 255,
        60, 70, 80, 255,  90, 100, 110, 255,
      ]),
      { bytesPerRow: 8, rowsPerImage: 2 },
      { width: 2, height: 2, depthOrArrayLayers: 1 },
    );
    device.queue.writeTexture(
      { texture: emissiveTexture },
      exactBytes([
        64, 0, 0, 255,  10, 0, 0, 255,
        188, 0, 0, 255,  32, 0, 0, 255,
      ]),
      { bytesPerRow: 8, rowsPerImage: 2 },
      { width: 2, height: 2, depthOrArrayLayers: 1 },
    );
    const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const pipeline = device.createRenderPipeline({
      label: 'independent UV material-channel GPU sample',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [{ arrayStride: 64, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
        ] }],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: mrTexture.createView() },
        { binding: 2, resource: sampler },
        { binding: 3, resource: emissiveTexture.createView() },
        { binding: 4, resource: sampler },
      ],
    });

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'material UV transform probe' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.setVertexBuffer(0, vertex);
    pass.draw(geometry.indices.length);
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    const validationError = await device.popErrorScope();
    ensure(!validationError, 'WebGPU validation failed: ' + (validationError?.message ?? ''));
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const pixel = Array.from(new Uint8Array(readback.getMappedRange()).subarray(0, 4));
    readback.unmap();
    const expected = [204, 51, 128, 255];
    ensure(pixel.every((value, index) => Math.abs(value - expected[index]!) <= 2),
      'Independent MR/emissive transforms should sample their distinct target texels: got ' +
      JSON.stringify(pixel) + ', expected approximately ' + JSON.stringify(expected));

    report('pass',
      'PASS — metallicRoughnessTexture sampled TEXCOORD_0 + offset(0.5,0), while emissiveTexture sampled TEXCOORD_0 + offset(0,0.5).\n' +
      'linear MR G/B and sRGB-decoded emissive R output: ' + JSON.stringify(pixel) + '\n' +
      'This fixture validates parser→per-slot CPU preparation→packed rows→GPU sampling; it does not enable these transforms in the viewer.');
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
