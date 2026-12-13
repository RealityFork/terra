import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareViewerSceneLoad } from '../src/terra/viewer/viewer-scene-load-preparation.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { packViewerBaseColorUvTransform } from '../src/terra/viewer/materials/viewer-base-color-uv.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { quantizedTexturedFixture } from './terra-quantized-textured-fixture.ts';

// Diagnostic shader: consumes the viewer's packed vertex and UV rows; this is
// deliberately not the production viewer shader or a full viewer render.
const shaderSource = `
struct Rows { first: vec4<f32>, second: vec4<f32> }
@group(0) @binding(0) var imageTexture: texture_2d<f32>;
@group(0) @binding(1) var imageSampler: sampler;
@group(0) @binding(2) var<uniform> rows: Rows;
struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOut {
  var out: VertexOut;
  out.position = vec4<f32>(position.x, position.y * 2.0 - 1.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}
@fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {
  let uv = vec2<f32>(dot(rows.first.xy, input.uv) + rows.first.z,
                     dot(rows.second.xy, input.uv) + rows.second.z);
  return textureSample(imageTexture, imageSampler, uv);
}`;

export async function runQuantizedTexturedGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let output: GPUTexture | undefined;
  let uploaded: ReturnType<typeof uploadImageBitmap> | undefined;
  let imported: Awaited<ReturnType<typeof importViewerGlb>> | undefined;
  try {
    const bytes = quantizedTexturedFixture();
    const source = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    imported = await importViewerGlb(source, {
      gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: true,
      pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    });
    const prepared = prepareViewerSceneLoad({
      parsed: imported.parsed, gltfDocument: imported.gltfDocument, hasAnimations: imported.hasAnimations,
      sceneHasSkins: imported.sceneHasSkins, sceneHasMorphTargets: imported.sceneHasMorphTargets,
      textureTransformEnabled: true, pbrUv1Enabled: false, normalOcclusionUvEnabled: false,
      normalOcclusionPipelineReady: false, normalOcclusionPipelineUnavailableReason: '',
      pbrUv1PipelineReady: false, pbrUv1PipelineUnavailableReason: '',
    });
    const primitive = imported.parsed.primitives[0];
    const image = imported.textureScene?.textureImages.textures[0]?.image;
    if (!primitive || !image || primitive.attributes.POSITION?.componentType !== 5122 ||
        primitive.attributes.POSITION.normalized !== true ||
        prepared.bounds.center[0] !== 10 || prepared.bounds.center[1] !== 1.5) {
      throw new Error('Expected decoded quantized POSITION, dequantized scene bounds, and imported PNG');
    }
    const transform = prepared.baseColorUvTransforms.get(0);
    if (!transform) throw new Error('Viewer did not prepare the base color texture transform');
    const packed = createInterleavedGeometry(primitive);
    const rows = packViewerBaseColorUvTransform(transform);
    uploaded = uploadImageBitmap(device, image, {
      colorSpace: 'srgb', sampler: { minFilter: 9728, magFilter: 9728, wrapS: 33071, wrapT: 33071 },
    });
    function buffer(data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
      const result = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      const copy = new Uint8Array(data.byteLength);
      copy.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      buffers.push(result); device.queue.writeBuffer(result, 0, copy); return result;
    }
    const vertices = buffer(packed.vertices, GPUBufferUsage.VERTEX);
    const indices = buffer(packed.indices, GPUBufferUsage.INDEX);
    const uniforms = buffer(rows, GPUBufferUsage.UNIFORM);
    const shader = device.createShaderModule({ code: shaderSource });
    const info = await shader.getCompilationInfo();
    const errors = info.messages.filter(message => message.type === 'error');
    if (errors.length) throw new Error('Diagnostic shader compilation failed: ' + errors.map(error => error.message).join('; '));
    device.pushErrorScope('validation');
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: shader, entryPoint: 'vs', buffers: [{ arrayStride: 64, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 24, format: 'float32x2' },
      ] }] },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm-srgb' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const binding = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: uploaded.view }, { binding: 1, resource: uploaded.sampler },
      { binding: 2, resource: { buffer: uniforms } },
    ] });
    output = device.createTexture({ size: [32, 32], format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const readback = device.createBuffer({ size: 256 * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    buffers.push(readback);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{
      view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store',
    }] });
    pass.setPipeline(pipeline); pass.setBindGroup(0, binding); pass.setVertexBuffer(0, vertices);
    pass.setIndexBuffer(indices, 'uint32'); pass.drawIndexed(packed.indices.length); pass.end();
    encoder.copyTextureToBuffer({ texture: output }, { buffer: readback, bytesPerRow: 256 }, [32, 32]);
    device.queue.submit([encoder.finish()]);
    const validation = await device.popErrorScope();
    if (validation) throw new Error('GPU validation failed: ' + validation.message);
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();
    // Independent fixture oracle: nearest samples from the authored 4x4 PNG.
    // At (10,24), transformed UV selects red (0,1); at (23,24), blue (0,2).
    for (const [x, y, expected] of [
      [10, 24, [255, 24, 20, 255]], [23, 24, [24, 48, 255, 255]],
    ] as const) {
      const offset = y * 256 + x * 4;
      for (let channel = 0; channel < 4; channel++) {
        if (Math.abs(pixels[offset + channel]! - expected[channel]!) > 3) {
          throw new Error(`Pixel (${x},${y}) differs: got ${Array.from(pixels.slice(offset, offset + 4))}, expected ${expected}`);
        }
      }
    }
    return 'PASS: quantized textured GLB imported and packed by viewer code; GPU samples match two independent PNG pixel expectations. Diagnostic shader only; not the production viewer shader.';
  } finally {
    output?.destroy();
    for (const item of buffers) item.destroy();
    uploaded?.destroy();
    imported?.textureScene?.dispose();
    device.destroy();
  }
}
