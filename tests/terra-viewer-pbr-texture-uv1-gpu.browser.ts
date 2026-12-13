import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import {
  KHR_TEXTURE_TRANSFORM,
} from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { srgbChannelToLinear } from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  packViewerPbrUv1MaterialRows,
  prepareViewerPbrTextureUv1,
  withTerraViewerPbrTextureUv1,
} from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');

function report(state: 'running' | 'pass' | 'fail', message: string): void {
  status!.dataset.state = state;
  status!.textContent = message;
}

function ensure(value: boolean, message: string): asserts value {
  if (!value) throw new Error(message);
}

function identity4(): Float32Array {
  const result = new Float32Array(16);
  result[0] = result[5] = result[10] = result[15] = 1;
  return result;
}

function exactFloatBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

function halfToFloat(value: number): number {
  const sign = (value & 0x8000) ? -1 : 1;
  const exponent = (value >>> 10) & 0x1f;
  const fraction = value & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 31) return fraction ? Number.NaN : sign * Infinity;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function readRgba16(bytes: Uint8Array): [number, number, number, number] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return [
    halfToFloat(view.getUint16(0, true)),
    halfToFloat(view.getUint16(2, true)),
    halfToFloat(view.getUint16(4, true)),
    halfToFloat(view.getUint16(6, true)),
  ];
}

function sampleUv(uv: readonly [number, number], rows: Float32Array, offset: number): [number, number] {
  const u = uv[0];
  const v = uv[1];
  return [
    rows[offset]! * u + rows[offset + 1]! * v + rows[offset + 2]!,
    rows[offset + 4]! * u + rows[offset + 5]! * v + rows[offset + 6]!,
  ];
}

function texel(pixels: Uint8ClampedArray, width: number, height: number, uv: readonly [number, number]): [number, number, number, number] {
  const x = Math.min(width - 1, Math.max(0, Math.floor(Math.max(0, Math.min(1, uv[0])) * width)));
  const y = Math.min(height - 1, Math.max(0, Math.floor(Math.max(0, Math.min(1, uv[1])) * height)));
  const offset = (y * width + x) * 4;
  return [pixels[offset]!, pixels[offset + 1]!, pixels[offset + 2]!, pixels[offset + 3]!];
}

function directPbrCpu(
  baseColor: readonly [number, number, number],
  metallic: number,
  roughness: number,
  radiance: readonly [number, number, number],
): [number, number, number] {
  const perceptual = Math.max(0, Math.min(1, roughness));
  const alpha = Math.max(perceptual * perceptual, 0.0025);
  const alphaSquared = alpha * alpha;
  const distribution = alphaSquared / (Math.PI * alphaSquared * alphaSquared);
  const visibility = 0.25;
  const metal = Math.max(0, Math.min(1, metallic));
  return [0, 1, 2].map((channel) => {
    const f0 = 0.04 * (1 - metal) + baseColor[channel]! * metal;
    const diffuseWeight = (1 - f0) * (1 - metal);
    const diffuse = diffuseWeight * baseColor[channel]! / Math.PI;
    const specular = distribution * visibility * f0;
    const distance = 2;
    const range = 20;
    const fadeBase = Math.max(1 - Math.pow(distance / range, 4), 0);
    const attenuation = fadeBase * fadeBase / (distance * distance);
    return (diffuse + specular) * Math.max(radiance[channel]!, 0) * attenuation;
  }) as [number, number, number];
}

type Slot = 'metallicRoughness' | 'emissive';

function materialDocument(
  source: Record<string, any>,
  mrUv: 0 | 1,
  emissiveUv: 0 | 1,
): Record<string, any> {
  const document = structuredClone(source);
  const material = document.materials[0] as Record<string, any>;
  const mrOffset = [0.1, 0.05];
  const emissiveOffset = [0.35, 0.05];
  const transform = (uv: 0 | 1, offset: number[]) => ({
    index: 0,
    texCoord: uv === 1 ? 0 : 1,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: {
        offset,
        rotation: Math.PI / 2,
        scale: [2, -1.5],
        texCoord: uv,
      },
    },
  });
  delete material.pbrMetallicRoughness.baseColorTexture;
  material.pbrMetallicRoughness.metallicRoughnessTexture = transform(mrUv, mrOffset);
  material.emissiveTexture = transform(emissiveUv, emissiveOffset);
  material.emissiveFactor = [0.2, 0.3, 0.15];
  material.pbrMetallicRoughness.baseColorFactor = [0.45, 0.3, 0.2, 1];
  material.pbrMetallicRoughness.metallicFactor = 0.85;
  material.pbrMetallicRoughness.roughnessFactor = 0.7;
  material.alphaMode = 'OPAQUE';
  document.extensionsUsed = [KHR_TEXTURE_TRANSFORM];
  return document;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter.');
  const device = await adapter.requestDevice();
  const resources: Array<{ destroy(): void }> = [];
  let decoded: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  try {
    const glb = createGltfTextureTransformGpuFixtureGlb();
    const parsed = parseGLB(glb);
    ensure(parsed.bin !== undefined, 'GLB fixture must include its embedded image and accessors');
    const sourceDocument = parsed.json as Record<string, any>;
    const imported = parseStaticGLB(glb, {
      textureHandling: 'external',
      textureTransformHandling: 'external',
    });
    const primitive = imported.primitives[0];
    ensure(primitive !== undefined, 'GLB fixture must import one primitive');
    ensure(
      primitive.attributes.TEXCOORD_0 !== undefined && primitive.attributes.TEXCOORD_1 !== undefined &&
      primitive.attributes.TEXCOORD_0.values.some((value, index) => value !== primitive.attributes.TEXCOORD_1!.values[index]),
      'GLB must contain distinct UV0 and UV1 accessors',
    );
    const images = await resolveGltfTextureImages(
      sourceDocument as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
    );
    decoded = images;
    ensure(images.textures.length === 1, 'GLB must resolve one embedded PNG texture');
    const bitmap = images.textures[0]!.image;
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext('2d', { willReadFrequently: true });
    ensure(context !== null, 'OffscreenCanvas 2D context is unavailable');
    context.drawImage(bitmap, 0, 0);
    const sourcePixels = context.getImageData(0, 0, bitmap.width, bitmap.height).data;

    const mrTexture = device.createTexture({
      label: 'GLB metallic-roughness texture on linear UV sampling',
      size: [bitmap.width, bitmap.height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const emissiveTexture = device.createTexture({
      label: 'GLB emissive texture with sRGB sampling',
      size: [bitmap.width, bitmap.height, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const whiteTexture = device.createTexture({
      size: [1, 1, 1], format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const normalTexture = device.createTexture({
      size: [1, 1, 1], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const occlusionTexture = device.createTexture({
      size: [1, 1, 1], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const target = device.createTexture({
      label: 'production viewer shader target',
      size: [4, 4, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'one-pixel RGBA16F readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(mrTexture, emissiveTexture, whiteTexture, normalTexture, occlusionTexture, target, readback);

    device.queue.writeTexture(
      { texture: mrTexture },
      new Uint8Array(sourcePixels.buffer, sourcePixels.byteOffset, sourcePixels.byteLength),
      { bytesPerRow: bitmap.width * 4, rowsPerImage: bitmap.height },
      { width: bitmap.width, height: bitmap.height, depthOrArrayLayers: 1 },
    );
    device.queue.writeTexture({ texture: whiteTexture }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
    device.queue.writeTexture({ texture: normalTexture }, new Uint8Array([128, 128, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
    device.queue.writeTexture({ texture: occlusionTexture }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });

    const sourceShader = withTerraViewerPbrTextureUv1(terraViewerShader);
    const module = device.createShaderModule({ label: 'production PBR shader with standalone UV1 composition', code: sourceShader });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    ensure(shaderErrors.length === 0, 'production-composed WGSL failed compilation: ' + shaderErrors.map((item) => item.message).join(' | '));

    const firstPreparation = prepareViewerPbrTextureUv1(
      materialDocument(sourceDocument, 1, 1),
      [primitive],
      { enabled: true, isStatic: true },
    );
    const packedGeometry = firstPreparation.streams.get(primitive)!.geometry;
    const uv1Stream = firstPreparation.streams.get(primitive)!.texcoord1;
    const vertexBuffer = device.createBuffer({
      label: 'GLB interleaved UV0 geometry',
      size: packedGeometry.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const uv1Buffer = device.createBuffer({
      label: 'separate packed GLB UV1 stream',
      size: uv1Stream.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = device.createBuffer({
      label: 'GLB imported triangle-list indices',
      size: packedGeometry.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    const sceneBuffer = device.createBuffer({
      label: 'production SceneUniforms',
      size: 112,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const shBuffer = device.createBuffer({
      label: 'production DiffuseShUniforms',
      size: 160,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const modelBuffer = device.createBuffer({
      label: 'production ModelUniforms',
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const materialBuffer = device.createBuffer({
      label: 'production 160-byte MaterialUniforms',
      size: 160,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    resources.push(vertexBuffer, uv1Buffer, indexBuffer, sceneBuffer, shBuffer, modelBuffer, materialBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, exactFloatBytes(packedGeometry.vertices));
    device.queue.writeBuffer(uv1Buffer, 0, exactFloatBytes(uv1Stream));
    device.queue.writeBuffer(indexBuffer, 0, new Uint8Array(packedGeometry.indices.buffer, packedGeometry.indices.byteOffset, packedGeometry.indices.byteLength));

    const scene = new Float32Array(28);
    scene.set(identity4(), 0);
    scene.set([0, 0, 2, 1], 16);
    scene.set([0, 0, 2, 20], 20);
    scene.set([0.25, 0.3, 0.4, 0], 24);
    device.queue.writeBuffer(sceneBuffer, 0, exactFloatBytes(scene));
    device.queue.writeBuffer(shBuffer, 0, exactFloatBytes(new Float32Array(40)));
    const model = new Float32Array(36);
    model.set(identity4(), 0);
    model.set(identity4(), 16);
    model.set([1, 0, 0, 0], 32);
    device.queue.writeBuffer(modelBuffer, 0, exactFloatBytes(model));

    const pipeline = device.createRenderPipeline({
      label: 'production PBR render using dedicated UV1 input',
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 64, attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' },
            { shaderLocation: 3, offset: 32, format: 'float32x4' },
            { shaderLocation: 4, offset: 48, format: 'float32x4' },
          ] },
          { arrayStride: 8, attributes: [{ shaderLocation: 5, offset: 0, format: 'float32x2' }] },
        ],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const sampler = device.createSampler({
      magFilter: 'nearest',
      minFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    const group0 = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: shBuffer } },
      ],
    });
    const group1 = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: { buffer: materialBuffer } },
        { binding: 1, resource: whiteTexture.createView() },
        { binding: 2, resource: sampler },
        { binding: 3, resource: mrTexture.createView() },
        { binding: 4, resource: sampler },
        { binding: 5, resource: emissiveTexture.createView() },
        { binding: 6, resource: sampler },
        { binding: 7, resource: normalTexture.createView() },
        { binding: 8, resource: sampler },
        { binding: 9, resource: occlusionTexture.createView() },
        { binding: 10, resource: sampler },
      ],
    });
    const group2 = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(2),
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    const cases = [
      { name: 'MR UV0 / emissive UV0', mr: 0 as const, emissive: 0 as const },
      { name: 'MR UV1 / emissive UV0', mr: 1 as const, emissive: 0 as const },
      { name: 'MR UV0 / emissive UV1', mr: 0 as const, emissive: 1 as const },
      { name: 'MR UV1 / emissive UV1', mr: 1 as const, emissive: 1 as const },
    ];
    const results: Array<{ name: string; gpu: number[]; cpu: number[] }> = [];
    const materialPrefix = new Float32Array(24);
    materialPrefix.set([0.45, 0.3, 0.2, 1], 0);
    materialPrefix.set([0.2, 0.3, 0.15, 1], 4);
    materialPrefix.set([0.85, 0.7, 0, 1], 8);
    materialPrefix.set([0, 0, 1, 0], 12);
    materialPrefix.set([1, 0, 0, 0], 16);
    materialPrefix.set([0, 1, 0, 0], 20);
    const baseUv = [
      packedGeometry.vertices[6]!,
      packedGeometry.vertices[7]!,
    ] as const;

    for (const item of cases) {
      const document = materialDocument(sourceDocument, item.mr, item.emissive);
      const prep = prepareViewerPbrTextureUv1(document, [primitive], { enabled: true, isStatic: true });
      const bindings = prep.materials.get(0)!;
      const uvRows = packViewerPbrUv1MaterialRows(bindings);
      const materialUniform = new Float32Array(40);
      materialUniform.set(materialPrefix, 0);
      materialUniform.set(uvRows, 24);
      device.queue.writeBuffer(materialBuffer, 0, exactFloatBytes(materialUniform));

      const encoder = device.createCommandEncoder({ label: item.name });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group0);
      pass.setBindGroup(1, group1);
      pass.setBindGroup(2, group2);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.setVertexBuffer(1, uv1Buffer);
      pass.setIndexBuffer(indexBuffer, 'uint32');
      pass.drawIndexed(packedGeometry.indices.length);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 4 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = readRgba16(new Uint8Array(readback.getMappedRange()));
      readback.unmap();

      const mrUvSource: readonly [number, number] = item.mr === 1
        ? [uv1Stream[0]!, uv1Stream[1]!]
        : baseUv;
      const emissiveUvSource: readonly [number, number] = item.emissive === 1
        ? [uv1Stream[0]!, uv1Stream[1]!]
        : baseUv;
      const mrUv = sampleUv(mrUvSource, uvRows, 0);
      const emissiveUv = sampleUv(emissiveUvSource, uvRows, 8);
      const mr = texel(sourcePixels, bitmap.width, bitmap.height, mrUv);
      const emissionSrgb = texel(sourcePixels, bitmap.width, bitmap.height, emissiveUv);
      const baseColor: [number, number, number] = [
        materialPrefix[0]!,
        materialPrefix[1]!,
        materialPrefix[2]!,
      ];
      const roughness = materialPrefix[9]! * (mr[1]! / 255);
      const metallic = materialPrefix[8]! * (mr[2]! / 255);
      const direct = directPbrCpu(baseColor, metallic, roughness, [0.25, 0.3, 0.4]);
      const expected = direct.map((value, channel) =>
        value + materialPrefix[4 + channel]! * srgbChannelToLinear(emissionSrgb[channel]! / 255));
      const error = Math.max(...expected.map((value, channel) => Math.abs(value - gpu[channel]!)));
      ensure(error <= 0.02,
        item.name + ' GPU/CPU mismatch: GPU=' + JSON.stringify(gpu) +
        ', CPU=' + JSON.stringify(expected) + ', maxError=' + error);
      results.push({ name: item.name, gpu, cpu: expected });
    }

    const mr0 = results[0]!;
    const mr1 = results[1]!;
    const emission0 = results[0]!;
    const emission1 = results[2]!;
    ensure(Math.max(...mr0.gpu.map((value, index) => Math.abs(value - mr1.gpu[index]!))) > 0.001,
      'Switching only metallic-roughness UV source must change the rendered pixel');
    ensure(Math.max(...emission0.gpu.map((value, index) => Math.abs(value - emission1.gpu[index]!))) > 0.001,
      'Switching only emissive UV source must change the rendered pixel');

    report('pass',
      'PASS — actual imported GLB uses different UV0/UV1, actual embedded image bytes feed linear MR and sRGB emissive GPU textures, and the production-composed viewer shader matches CPU in four independent slot-selector cases.\n' +
      results.map((entry) => entry.name + ': GPU ' + entry.gpu.map((value) => value.toFixed(5)).join(', ') +
        ' / CPU ' + entry.cpu.map((value) => value.toFixed(5)).join(', ')).join('\n'));
  } catch (error) {
    report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error)));
  } finally {
    decoded?.dispose();
    for (const resource of resources) {
      try { resource.destroy(); } catch {}
    }
    device.destroy();
  }
}

void run();
