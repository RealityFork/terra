import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerTexcoord1VertexStream } from '../src/terra/viewer/materials/viewer-texcoord1-geometry.ts';
import { TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT, withTerraViewerPbrTextureUv1 } from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { transformGltfUv } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import {
  packViewerNormalOcclusionUvRows,
  prepareViewerNormalOcclusionTextureUv,
  TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES,
  withTerraViewerNormalOcclusionTextureUv,
} from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

const W = 64;
const H = 64;
const PIXEL_TOLERANCE = 5;
type Rgb = readonly [number, number, number];

function ensure(ok: boolean, message: string): asserts ok { if (!ok) throw new Error(message); }
function align4(n: number): number { return Math.ceil(n / 4) * 4; }

function makePng(width: number, height: number, pixels: Uint8Array): Uint8Array {
  const crc32 = (bytes: Uint8Array) => {
    let crc = 0xffffffff;
    for (const byte of bytes) {
      crc ^= byte;
      for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
    return (crc ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Uint8Array) => {
    const typeBytes = new TextEncoder().encode(type);
    const out = new Uint8Array(data.length + 12);
    const view = new DataView(out.buffer);
    view.setUint32(0, data.length, false); out.set(typeBytes, 4); out.set(data, 8);
    const crcData = new Uint8Array(typeBytes.length + data.length);
    crcData.set(typeBytes); crcData.set(data, typeBytes.length);
    view.setUint32(data.length + 8, crc32(crcData), false);
    return out;
  };
  const ihdr = new Uint8Array(13);
  const iv = new DataView(ihdr.buffer);
  iv.setUint32(0, width, false); iv.setUint32(4, height, false); ihdr[8] = 8; ihdr[9] = 6;
  const rowBytes = width * 4 + 1;
  const raw = new Uint8Array(rowBytes * height);
  for (let y = 0; y < height; y += 1) raw.set(pixels.subarray(y * width * 4, (y + 1) * width * 4), y * rowBytes + 1);
  const zlib = new Uint8Array(raw.length + 11);
  zlib.set([0x78, 0x01, 0x01, raw.length & 255, raw.length >>> 8, (~raw.length) & 255, ((~raw.length) >>> 8) & 255]);
  zlib.set(raw, 7);
  let a = 1, b = 0;
  for (const value of raw) { a = (a + value) % 65521; b = (b + a) % 65521; }
  new DataView(zlib.buffer).setUint32(7 + raw.length, ((b << 16) | a) >>> 0, false);
  const chunks = [chunk('IHDR', ihdr), chunk('IDAT', zlib), chunk('IEND', new Uint8Array())];
  const signature = new Uint8Array([137,80,78,71,13,10,26,10]);
  const out = new Uint8Array(signature.length + chunks.reduce((n, c) => n + c.length, 0));
  let cursor = 0; out.set(signature, cursor); cursor += signature.length;
  for (const c of chunks) { out.set(c, cursor); cursor += c.length; }
  return out;
}

function makeOcclusionPng(): Uint8Array {
  const pixels = new Uint8Array(4 * 4 * 4);
  for (let y = 0; y < 4; y += 1) for (let x = 0; x < 4; x += 1) {
    const i = (y * 4 + x) * 4;
    pixels[i] = 35 + x * 48 + y * 9;
    pixels[i + 1] = 64 + y * 20;
    pixels[i + 2] = 180 - x * 17;
    pixels[i + 3] = 255;
  }
  return makePng(4, 4, pixels);
}

function extendFixtureGlb(): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('source GLB is missing BIN');
  const doc = structuredClone(parsed.json) as Record<string, any>;
  const png = makeOcclusionPng();
  const start = align4(parsed.bin.byteLength);
  const bin = new Uint8Array(start + png.byteLength);
  bin.set(parsed.bin); bin.set(png, start);
  doc.buffers[0].byteLength = bin.byteLength;
  const imageView = doc.bufferViews.length;
  doc.bufferViews.push({ buffer: 0, byteOffset: start, byteLength: png.byteLength });
  doc.images.push({ bufferView: imageView, mimeType: 'image/png' });
  doc.textures.push({ source: 1, sampler: 0 });
  doc.extensionsUsed = [KHR_TEXTURE_TRANSFORM];
  const mat = doc.materials[0];
  mat.normalTexture = {
    index: 0,
    texCoord: 0,
    extensions: { [KHR_TEXTURE_TRANSFORM]: { texCoord: 1, offset: [0, 0], rotation: 0, scale: [1, 1] } },
  };
  mat.occlusionTexture = {
    index: 1,
    texCoord: 1,
    strength: 0.8,
    extensions: { [KHR_TEXTURE_TRANSFORM]: { texCoord: 0, offset: [0.15, -0.2], rotation: -0.2, scale: [1, 1] } },
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(doc));
  const jsonLength = align4(jsonBytes.length);
  const binLength = align4(bin.length);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jsonLength); out.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true); view.setUint32(binHeader + 4, 0x004e4942, true);
  out.set(bin, binHeader + 8);
  return out;
}

function identity(): Float32Array {
  const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m;
}
function sampleNearest(pixels: Uint8ClampedArray, uv: readonly [number, number]): Rgb {
  const x = Math.max(0, Math.min(3, Math.floor(uv[0] * 4)));
  const y = Math.max(0, Math.min(3, Math.floor(uv[1] * 4)));
  const i = (y * 4 + x) * 4;
  return [pixels[i]! / 255, pixels[i + 1]! / 255, pixels[i + 2]! / 255];
}
function normalize(v: Rgb): [number, number, number] {
  const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l];
}
function directPbr(base: Rgb, n: Rgb, p: Rgb, lightPosition: Rgb, lightRadiance: Rgb, metallic: number, roughness: number): [number, number, number] {
  const v = normalize([0 - p[0], 0 - p[1], 3 - p[2]]);
  const toL: Rgb = [lightPosition[0] - p[0], lightPosition[1] - p[1], lightPosition[2] - p[2]];
  const distance = Math.hypot(...toL);
  const l = normalize(toL), h = normalize([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
  const dot = (a: Rgb, b: Rgb) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const noV = Math.max(dot(n, v), 0), noL = Math.max(dot(n, l), 0);
  const noH = Math.max(0, Math.min(1, dot(n, h))), voH = Math.max(0, Math.min(1, dot(v, h)));
  const alpha = Math.max(roughness * roughness, 0.0025), alpha2 = alpha * alpha;
  const denomBase = (1 - noH) * (1 + noH) + noH * noH * alpha2;
  const D = alpha2 / (Math.PI * denomBase * denomBase);
  const visibility = 0.5 / Math.max(
    noL * Math.sqrt(Math.max(noV * noV * (1 - alpha2) + alpha2, 0)) +
    noV * Math.sqrt(Math.max(noL * noL * (1 - alpha2) + alpha2, 0)), 1e-6);
  const fade0 = Math.max(1 - Math.pow(distance / 20, 4), 0);
  const attenuation = fade0 * fade0 / Math.max(distance * distance, 1e-4);
  return [0, 1, 2].map(c => {
    const f0 = 0.04 * (1 - metallic) + base[c]! * metallic;
    const fresnel = f0 + (1 - f0) * Math.pow(1 - Math.max(0, Math.min(1, voH)), 5);
    const diffuse = (1 - fresnel) * (1 - metallic) * base[c]! / Math.PI;
    const specular = D * visibility * fresnel;
    return (diffuse + specular) * lightRadiance[c]! * noL * attenuation;
  }) as [number, number, number];
}
function assertPixel(actual: Uint8Array, expected: readonly number[], label: string): void {
  for (let c = 0; c < 3; c += 1) if (Math.abs(actual[c]! - expected[c]!) > PIXEL_TOLERANCE) {
    throw new Error(label + ' GPU=' + Array.from(actual) + ' expected=' + expected);
  }
}

export async function runNormalOcclusionUvRasterFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const textures: GPUTexture[] = [];
  const buffers: GPUBuffer[] = [];
  let decoded: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let uploaded: ReturnType<typeof uploadImageBitmap>[] = [];
  try {
    const bytes = extendFixtureGlb();
    const parsed = parseGLB(bytes);
    if (!parsed.bin) throw new Error('actual GLB fixture has no BIN');
    const document = parsed.json as Record<string, any>;
    const scene = parseStaticGLB(bytes, { textureHandling: 'external', textureTransformHandling: 'external' });
    const prepared = prepareViewerNormalOcclusionTextureUv(document, scene.primitives, {
      enabled: true, isStatic: true, allowTexCoord1: true,
    });
    const uv1Stream = createViewerTexcoord1VertexStream(scene.primitives[0]!);
    ensure(prepared.has(0), 'both transformed material slots should prepare');
    decoded = await resolveGltfTextureImages(document as any, [parsed.bin], {
      createImageBitmap: blob => createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }),
    });
    const images = [decoded.images.get(0), decoded.images.get(1)];
    ensure(images.every(Boolean), 'both embedded GLB image resources should resolve');
    ensure(images[0]!.width === 4 && images[1]!.width === 4, 'both source textures should be 4x4');

    for (const image of images as ImageBitmap[]) uploaded.push(uploadImageBitmap(device, image, {
      colorSpace: 'linear',
      sampler: { minFilter: 9728, magFilter: 9728, wrapS: 33071, wrapT: 33071 },
      flipY: false,
    }));
    // Convert decoded images once for the CPU texel oracle.
    const imagePixels = (images as ImageBitmap[]).map(image => {
      const canvas = documentCanvas(image);
      return canvas;
    });

    const layout224 = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112, diffuseShUniformBytes: 160, shadowUniformBytes: 96,
      materialUniformBytes: 224, modelUniformBytes: 144,
    });
    const shader = withTerraViewerNormalOcclusionTextureUv(
      withTerraViewerPbrTextureUv1(terraViewerShader),
      { allowTexCoord1: true },
    );
    const module = device.createShaderModule({ label: 'production PBR with normal/occlusion UV transforms', code: shader });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(m => m.type === 'error');
    ensure(errors.length === 0, 'production shader compilation failed: ' + errors.map(e => e.message).join('; '));

    const sceneData = new Float32Array(28);
    sceneData.set(identity(), 0);
    sceneData.set([0, 0, 2, 20], 16);
    sceneData.set([0.35, 0.2, 1.8, 20], 20);
    sceneData.set([8, 7, 6, 1], 24);
    const sceneBuffer = device.createBuffer({ label: '224B probe scene', size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shData = new Float32Array(40);
    shData.set([0.5, 0.7, 0.9, 0], 0); shData[36] = 1;
    const shBuffer = device.createBuffer({ label: '224B probe SH', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shadowBuffer = device.createBuffer({ label: '224B probe shadow placeholder', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(sceneBuffer, shBuffer, shadowBuffer);
    device.queue.writeBuffer(sceneBuffer, 0, sceneData);
    device.queue.writeBuffer(shBuffer, 0, shData);
    const sceneGroup = device.createBindGroup({ layout: layout224.scene, entries: [
      { binding: 0, resource: { buffer: sceneBuffer, size: 112 } },
      { binding: 1, resource: { buffer: shBuffer, size: 160 } },
      { binding: 2, resource: { buffer: shadowBuffer, size: 96 } },
    ] });
    const uvRows = packViewerNormalOcclusionUvRows(prepared.get(0)!);
    const materialFloats = new Float32Array(56);
    materialFloats.set([0.8, 0.7, 0.6, 1], 0);
    materialFloats.set([0, 0, 0, 1], 4);
    materialFloats.set([0.12, 0.6, 0, 1], 8);
    materialFloats.set([0, 0.5, 0.8, 0], 12);
    materialFloats.set(new Float32Array(32), 16);
    materialFloats.set(uvRows, 40);
    ensure(materialFloats.byteLength === 224, 'material upload must be exactly 224 bytes');
    const materialBuffer = device.createBuffer({ label: '224-byte material uniform', size: 224, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(materialBuffer);
    device.queue.writeBuffer(materialBuffer, 0, materialFloats);
    const dummy = device.createTexture({ size: { width: 1, height: 1 }, format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    textures.push(dummy);
    device.queue.writeTexture({ texture: dummy }, new Uint8Array([255,255,255,255]), { bytesPerRow: 4 }, { width: 1, height: 1 });
    const samplers = [
      device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' }),
      device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' }),
    ];
    const materialGroup = device.createBindGroup({ layout: layout224.material, entries: [
      { binding: 0, resource: { buffer: materialBuffer, size: 224 } },
      { binding: 1, resource: dummy.createView() }, { binding: 2, resource: samplers[0]! },
      { binding: 3, resource: dummy.createView() }, { binding: 4, resource: samplers[0]! },
      { binding: 5, resource: dummy.createView() }, { binding: 6, resource: samplers[0]! },
      { binding: 7, resource: uploaded[0]!.view }, { binding: 8, resource: uploaded[0]!.sampler },
      { binding: 9, resource: uploaded[1]!.view }, { binding: 10, resource: uploaded[1]!.sampler },
    ] });

    const geometry = createInterleavedGeometry(scene.primitives[0]!);
    const uv1Buffer = device.createBuffer({ label: 'fixture GLB UV1 sidecar', size: uv1Stream.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uv1Buffer, 0, uv1Stream.texcoord1);
    const vb = device.createBuffer({ label: 'fixture GLB packed vertex data', size: geometry.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const ib = device.createBuffer({ label: 'fixture GLB packed indices', size: geometry.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    const modelData = new Float32Array(36);
    modelData.set(identity(), 0); modelData.set(identity(), 16); modelData.set([1,0,0,0], 32);
    const modelBuffer = device.createBuffer({ label: 'identity model', size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(uv1Buffer, vb, ib, modelBuffer);
    device.queue.writeBuffer(vb, 0, geometry.vertices); device.queue.writeBuffer(ib, 0, geometry.indices); device.queue.writeBuffer(modelBuffer, 0, modelData);
    const modelGroup = device.createBindGroup({ layout: layout224.model, entries: [{ binding: 0, resource: { buffer: modelBuffer, size: 144 } }] });
    const pipeline = device.createRenderPipeline({ layout: layout224.directPipeline,
      vertex: { module, entryPoint: 'vertexMain', buffers: [{ arrayStride: 64, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ] }, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT] },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const target = device.createTexture({ size: { width: W, height: H }, format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const readback = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    textures.push(target); buffers.push(readback);

    const uv0 = [0.53, 0.46] as const;
    const uv1 = [uv1Stream.texcoord1[0]!, uv1Stream.texcoord1[1]!] as const;
    const render = async (which: 'baseline' | 'normalMoved' | 'occlusionMoved') => {
      document.materials[0].normalTexture.extensions[KHR_TEXTURE_TRANSFORM].texCoord = which === 'baseline' ? 1 : 0;
      document.materials[0].occlusionTexture.extensions[KHR_TEXTURE_TRANSFORM].texCoord = which === 'occlusionMoved' ? 1 : 0;
      const preparedNow = prepareViewerNormalOcclusionTextureUv(document, scene.primitives, {
        enabled: true, isStatic: true, allowTexCoord1: true,
      });
      const rows = packViewerNormalOcclusionUvRows(preparedNow.get(0)!);
      const data = new Float32Array(56); data.set(materialFloats.subarray(0, 40)); data.set(rows, 40);
      device.queue.writeBuffer(materialBuffer, 0, data);
      const expected = cpuPixel(document, imagePixels, uv0, uv1, [
        -1 + 2 * 8.5 / W, 1 - 2 * 8.5 / H, 0,
      ]);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipeline); pass.setBindGroup(0, sceneGroup); pass.setBindGroup(1, materialGroup); pass.setBindGroup(2, modelGroup);
      pass.setVertexBuffer(0, vb); pass.setVertexBuffer(1, uv1Buffer); pass.setIndexBuffer(ib, 'uint32'); pass.drawIndexed(geometry.indices.length); pass.end();
      encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: W * 4, rowsPerImage: H }, { width: W, height: H });
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const result = new Uint8Array(readback.getMappedRange().slice(0)); readback.unmap();
      return { pixel: result.subarray((8 * W + 8) * 4, (8 * W + 8) * 4 + 4), expected };
    };

    // Sample the first GLB tile, where UV1 is constant and UV0 deliberately decoyed.
    const baseline = await render('baseline');
    const normalMoved = await render('normalMoved');
    const occlusionMoved = await render('occlusionMoved');
    assertPixel(baseline.pixel, baseline.expected, 'normal UV1 / occlusion UV0');
    assertPixel(normalMoved.pixel, normalMoved.expected, 'normal UV0 / occlusion UV0');
    assertPixel(occlusionMoved.pixel, occlusionMoved.expected, 'normal UV0 / occlusion UV1');
    ensure(baseline.pixel.some((v, i) => i < 3 && v !== normalMoved.pixel[i]), 'normal UV selector did not affect PBR output');
    ensure(normalMoved.pixel.some((v, i) => i < 3 && v !== occlusionMoved.pixel[i]), 'occlusion UV selector did not affect PBR output');

    // Explicit ABI mismatch must be rejected at bind-group creation.
    const bad = device.createBuffer({ label: 'invalid legacy 160-byte uniform', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(bad);
    device.pushErrorScope('validation');
    device.createBindGroup({ layout: layout224.material, entries: [
      { binding: 0, resource: { buffer: bad, size: 160 } },
      ...Array.from({ length: 10 }, (_, i) => i % 2 === 0
        ? ({ binding: i + 1, resource: dummy.createView() } as GPUBindGroupEntry)
        : ({ binding: i + 1, resource: samplers[0]! } as GPUBindGroupEntry)),
    ] });
    const layoutError = await device.popErrorScope();
    ensure(layoutError !== null, '224-byte material layout unexpectedly accepted a 160-byte uniform binding');

    return 'PASS — actual embedded two-image GLB, production 224-byte shader ABI: baseline pixel ' +
      Array.from(baseline).join(',') + ', normal-only transform ' + Array.from(normalMoved).join(',') +
      ', occlusion-only transform ' + Array.from(occlusionMoved).join(','); 
  } finally {
    for (const t of textures) t.destroy();
    for (const b of buffers) b.destroy();
    for (const u of uploaded) u.destroy();
    decoded?.dispose();
    device.destroy();
  }
}

function documentCanvas(image: ImageBitmap): Uint8ClampedArray {
  const canvas = document.createElement('canvas'); canvas.width = image.width; canvas.height = image.height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('2d canvas context unavailable');
  context.drawImage(image, 0, 0);
  return context.getImageData(0, 0, image.width, image.height).data;
}
function cpuPixel(
  doc: Record<string, any>,
  pixels: Uint8ClampedArray[],
  uv0: readonly [number, number],
  uv1: readonly [number, number],
  point: Rgb,
): number[] {
  const material = doc.materials[0];
  const normalInfo = material.normalTexture.extensions[KHR_TEXTURE_TRANSFORM];
  const occlusionInfo = material.occlusionTexture.extensions[KHR_TEXTURE_TRANSFORM];
  const normalUv = transformGltfUv(normalInfo.texCoord === 1 ? uv1 : uv0, {
    offset: normalInfo.offset, rotation: normalInfo.rotation, scale: normalInfo.scale, texCoord: normalInfo.texCoord ?? 0,
  });
  const occlusionUv = transformGltfUv(occlusionInfo.texCoord === 1 ? uv1 : uv0, {
    offset: occlusionInfo.offset, rotation: occlusionInfo.rotation, scale: occlusionInfo.scale, texCoord: occlusionInfo.texCoord ?? 0,
  });
  const encodedNormal = sampleNearest(pixels[0]!, normalUv);
  const tangentNormal = normalize([
    encodedNormal[0] * 2 - 1, encodedNormal[1] * 2 - 1, encodedNormal[2] * 2 - 1,
  ]);
  const occlusionSample = sampleNearest(pixels[1]!, occlusionUv)[0];
  const baseColor: Rgb = [0.8, 0.7, 0.6];
  const metallic = 0.12, roughness = 0.6;
  const normal = normalize([tangentNormal[0], tangentNormal[1], tangentNormal[2]]);
  const direct = directPbr(baseColor, normal, point, [0, 0, 2], [8, 7, 6], metallic, roughness);
  const viewDirection = normalize([-point[0], -point[1], 3 - point[2]]);
  const noV = Math.max(0, Math.min(1, normal[0] * viewDirection[0] + normal[1] * viewDirection[1] + normal[2] * viewDirection[2]));
  const f0 = baseColor.map(channel => 0.04 * (1 - metallic) + channel * metallic);
  const fresnel = f0.map(channel => channel + (1 - channel) * Math.pow(1 - noV, 5));
  const diffuseWeight = fresnel.map(channel => (1 - channel) * (1 - metallic));
  const irradiance: Rgb = [0.5, 0.7, 0.9].map(channel => channel * 0.2820947918 * Math.PI) as [number, number, number];
  const occlusion = 1 + 0.8 * (occlusionSample - 1);
  return [0, 1, 2].map(c => {
    const ambient = irradiance[c]! * occlusion * baseColor[c]! * diffuseWeight[c]! / Math.PI;
    return Math.round(Math.max(0, Math.min(1, direct[c]! + ambient)) * 255);
  });
}
