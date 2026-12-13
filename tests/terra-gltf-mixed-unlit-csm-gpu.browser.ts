import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import { prepareGltfUnlitGpuMaterialInputs, evaluateGltfUnlitMaterial, srgbChannelToLinear } from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';
import { prepareGltfMaterialDrawPlan } from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import { prepareGltfMaterialCsmPlan } from '../src/terra/gltf/lighting/gltf-material-csm-plan.ts';
import { createGltfUnlitCsmCompatibleShader, withGltfPbrMaskCsmReceiver } from '../src/terra/gltf/lighting/gltf-material-csm-shader.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { packViewerBaseColorUvTransform } from '../src/terra/viewer/materials/viewer-base-color-uv.ts';
import { packViewerPbrTextureUvTransforms } from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';
import { packViewerEmissiveFactor } from '../src/terra/viewer/materials/viewer-emissive-strength.ts';
import { createGltfMixedMaterialPipelineGpuFixtureGlb } from './terra-gltf-unlit-material-gpu.browser.ts';

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function align4(value: number): number { return Math.ceil(value / 4) * 4; }
function repackGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonSize = align4(json.length);
  const binSize = align4(bin.length);
  const total = 12 + 8 + jsonSize + 8 + binSize;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonSize, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonSize); bytes.set(json, 20);
  const binHeader = 20 + jsonSize;
  view.setUint32(binHeader, binSize, true); view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return bytes;
}
function identity(): Float32Array {
  const value = new Float32Array(16);
  value[0] = value[5] = value[10] = value[15] = 1;
  return value;
}
function modelBuffer(device: GPUDevice, x: number): GPUBuffer {
  const data = new Float32Array(36);
  data.set(identity(), 0); data[0] = data[5] = 0.12; data[12] = x;
  const normal = identity(); normal[0] = normal[5] = normal[10] = 1 / 0.12;
  data.set(normal, 16); data.set([1, 0, 0, 0], 32);
  const buffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}
function fallbackTexture(device: GPUDevice, rgba: readonly number[], srgb: boolean): GPUTexture {
  const texture = device.createTexture({
    size: [1, 1, 1], format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
  return texture;
}
function expectPixel(pixel: Uint8Array, expected: readonly number[], label: string, tolerance = 3): void {
  if (pixel.length < 4 || expected.length !== 4 ||
      expected.some((value, index) => Math.abs(pixel[index]! - value) > tolerance)) {
    throw new Error(label + ' expected [' + expected.join(',') + '] but got [' + Array.from(pixel).join(',') + ']');
  }
}

export async function runGltfMixedUnlitCsmGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let images: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let baseUpload: ReturnType<typeof uploadImageBitmap> | undefined;
  try {
    const initial = parseGLB(createGltfMixedMaterialPipelineGpuFixtureGlb([1, 2]));
    if (!initial.bin) throw new Error('mixed material fixture has no BIN chunk');
    const json = initial.json as Record<string, unknown>;
    const materials = json.materials as Array<Record<string, unknown>>;
    const materialOnePbr = materials[1]!.pbrMetallicRoughness as Record<string, unknown>;
    const factor = [...materialOnePbr.baseColorFactor as number[]];
    factor[3] = 0.95;
    materialOnePbr.baseColorFactor = factor;
    const glb = repackGlb(json, initial.bin);
    const parsed = parseGLB(glb);
    if (!parsed.bin) throw new Error('repacked mixed fixture has no BIN chunk');
    const document = parsed.json as Record<string, unknown>;
    const scene = parseStaticGLB(glb, { sceneHandling: 'external', textureHandling: 'external', unlitHandling: 'external' });
    const descriptors = resolveGltfUnlitMaterialDescriptors(document);
    const drawPlan = prepareGltfMaterialDrawPlan(document, scene, descriptors);
    const csm = prepareGltfMaterialCsmPlan(drawPlan, { maskCasterReady: true });
    assert(csm.canSubmitCsmFrame, 'CSM plan unexpectedly disabled');
    assert(csm.draws[0]?.receiver === 'unlit' && csm.draws[0].caster === 'mask', 'unlit MASK must cast without receiving CSM');
    assert(csm.draws[1]?.receiver === 'pbr-mask-shadow' && csm.draws[1].caster === 'mask', 'PBR MASK route is missing');
    assert(csm.draws[2]?.receiver === 'pbr-shadow' && csm.draws[2].caster === 'opaque', 'PBR OPAQUE route is missing');

    images = await resolveGltfTextureImages(
      document as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
      { createImageBitmap: blob => createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }) },
    );
    baseUpload = uploadImageBitmap(device, images.textures[0]!.image, {
      colorSpace: 'srgb',
      sampler: { minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 },
    });
    const unlitInput = prepareGltfUnlitGpuMaterialInputs(descriptors.materials[0]!, images.textures.length);

    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112, diffuseShUniformBytes: 160, shadowUniformBytes: 96,
      materialUniformBytes: 160, modelUniformBytes: 144,
    });
    const sceneData = new Float32Array(28);
    sceneData.set(identity(), 0); sceneData.set([0, 0, 2, 1], 16);
    sceneData.set([0, 0, 2, 100], 20); sceneData.set([10, 10, 10, 1], 24);
    const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shadowLight = new Float32Array(24);
    shadowLight[10] = 0; shadowLight[14] = 0.8;
    shadowLight.set([0, 0, 1, 0], 16); shadowLight.set([10, 10, 10, 1], 20);
    const shadowBuffer = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(sceneBuffer, shBuffer, shadowBuffer);
    device.queue.writeBuffer(sceneBuffer, 0, sceneData);
    device.queue.writeBuffer(shadowBuffer, 0, shadowLight);
    const sceneGroup = device.createBindGroup({
      layout: layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer, size: 112 } },
        { binding: 1, resource: { buffer: shBuffer, size: 160 } },
        { binding: 2, resource: { buffer: shadowBuffer, size: 96 } },
      ],
    });

    const shadowDepth = device.createTexture({
      label: 'uniformly occluding CSM probe map',
      size: [8, 8, 1], format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    textures.push(shadowDepth);
    const depthEncoder = device.createCommandEncoder();
    const depthPass = depthEncoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: shadowDepth.createView(), depthLoadOp: 'clear', depthClearValue: 0.1, depthStoreOp: 'store' },
    });
    depthPass.end();
    device.queue.submit([depthEncoder.finish()]);
    const compareSampler = device.createSampler({ compare: 'less-equal', minFilter: 'nearest', magFilter: 'nearest' });
    const shadowGroup = device.createBindGroup({
      layout: layouts.shadowMap,
      entries: [
        { binding: 0, resource: shadowDepth.createView() },
        { binding: 1, resource: compareSampler },
      ],
    });

    const materialGroups = scene.materials.map((material, index) => {
      const alphaMode = material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0;
      const uniformData = new Float32Array([
        ...material.baseColorFactor,
        ...packViewerEmissiveFactor(material.emissiveFactor, 1),
        material.metallicFactor, material.roughnessFactor, material.doubleSided ? 1 : 0, 1,
        alphaMode, material.alphaCutoff, 1, 0,
        ...packViewerBaseColorUvTransform(),
        ...packViewerPbrTextureUvTransforms(),
      ]);
      if (uniformData.length !== 40) throw new Error('Production material uniform ABI changed');
      const uniform = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      buffers.push(uniform); device.queue.writeBuffer(uniform, 0, uniformData);
      const mr = fallbackTexture(device, [255,255,255,255], false);
      const em = fallbackTexture(device, [0,0,0,255], true);
      const normal = fallbackTexture(device, [128,128,255,255], false);
      const ao = fallbackTexture(device, [255,255,255,255], false);
      textures.push(mr, em, normal, ao);
      const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
      return device.createBindGroup({
        layout: layouts.material,
        entries: [
          { binding: 0, resource: { buffer: uniform, size: 160 } },
          { binding: 1, resource: baseUpload!.view }, { binding: 2, resource: baseUpload!.sampler },
          { binding: 3, resource: mr.createView() }, { binding: 4, resource: sampler },
          { binding: 5, resource: em.createView() }, { binding: 6, resource: sampler },
          { binding: 7, resource: normal.createView() }, { binding: 8, resource: sampler },
          { binding: 9, resource: ao.createView() }, { binding: 10, resource: sampler },
        ],
      });
    });

    const selected = [0, 1, 2];
    const layoutsForVertex: GPUVertexBufferLayout = {
      arrayStride: 64,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ],
    };
    const geometries = selected.map(index => createInterleavedGeometry(scene.primitives[index]!));
    const vertexBuffers = geometries.map(geometry => {
      const buffer = device.createBuffer({ size: geometry.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      buffers.push(buffer); device.queue.writeBuffer(buffer, 0, geometry.vertices); return buffer;
    });
    const indexBuffers = geometries.map(geometry => {
      const buffer = device.createBuffer({ size: geometry.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      buffers.push(buffer); device.queue.writeBuffer(buffer, 0, geometry.indices); return buffer;
    });
    const modelBuffers = [-0.55, 0, 0.55].map(x => modelBuffer(device, x));
    buffers.push(...modelBuffers);
    const modelGroups = modelBuffers.map(buffer => device.createBindGroup({
      layout: layouts.model, entries: [{ binding: 0, resource: { buffer, size: 144 } }],
    }));

    const pbrShader = device.createShaderModule({ label: 'viewer PBR CSM receiver', code: terraViewerShadowShader });
    const pbrMaskShader = device.createShaderModule({ label: 'viewer PBR MASK CSM receiver', code: withGltfPbrMaskCsmReceiver() });
    const unlitShader = device.createShaderModule({ label: 'viewer unlit CSM-compatible variant', code: createGltfUnlitCsmCompatibleShader() });
    const shaderErrors = [];
    for (const [name, module] of [['PBR OPAQUE',pbrShader],['PBR MASK',pbrMaskShader],['unlit',unlitShader]] as const) {
      const info = await module.getCompilationInfo();
      shaderErrors.push(...info.messages.filter(message => message.type === 'error').map(message => name + ' WGSL line ' + message.lineNum + ': ' + message.message));
    }
    if (shaderErrors.length) throw new Error(shaderErrors.join('; '));

    const pipelines = new Map<string, GPURenderPipeline>();
    const variants = [
      { key: 'unlit:MASK:double', module: unlitShader, cullMode: 'none' as GPUCullMode },
      { key: 'pbr-mask-shadow:MASK:double', module: pbrMaskShader, cullMode: 'none' as GPUCullMode },
      { key: 'pbr-shadow:OPAQUE:single', module: pbrShader, cullMode: 'back' as GPUCullMode },
    ];
    device.pushErrorScope('validation');
    for (const variant of variants) {
      pipelines.set(variant.key, device.createRenderPipeline({
        label: variant.key,
        layout: layouts.shadowPipeline,
        vertex: { module: variant.module, entryPoint: 'vertexMain', buffers: [layoutsForVertex] },
        fragment: { module: variant.module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: variant.cullMode },
      }));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('CSM receiver pipeline validation failed: ' + pipelineError.message);

    const output = device.createTexture({
      label: 'mixed unlit and PBR CSM receiver output',
      size: [64, 64, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(output);
    const readback = device.createBuffer({ size: 64 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    buffers.push(readback);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{
      view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store',
    }] });
    for (let drawIndex = 0; drawIndex < selected.length; drawIndex += 1) {
      const csmDraw = csm.draws[drawIndex]!;
      const key = csmDraw.csmReceiverPipelineKey;
      const pipeline = pipelines.get(key);
      if (!pipeline) throw new Error('required CSM receiver pipeline unavailable: ' + key);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, materialGroups[csmDraw.materialIndex!]!);
      pass.setBindGroup(2, modelGroups[drawIndex]!);
      pass.setBindGroup(3, shadowGroup);
      pass.setVertexBuffer(0, vertexBuffers[drawIndex]!);
      pass.setIndexBuffer(indexBuffers[drawIndex]!, 'uint32');
      pass.drawIndexed(geometries[drawIndex]!.indices.length);
    }
    pass.end();
    encoder.copyTextureToBuffer({ texture: output }, { buffer: readback, bytesPerRow: 256, rowsPerImage: 64 }, [64,64,1]);
    device.queue.submit([encoder.finish()]);
    const error = await device.popErrorScope();
    if (error) throw new Error('mixed CSM GPU validation failed: ' + error.message);
    await readback.mapAsync(GPUMapMode.READ);
    const pixelData = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const pixel = (x: number) => pixelData.subarray(32 * 256 + x * 4, 32 * 256 + x * 4 + 4);
    const unlitPixel = pixel(14);
    const pbrMaskPixel = pixel(32);
    const pbrOpaquePixel = pixel(50);
    const color = scene.primitives[0]!.attributes.COLOR_0!.values;
    const cpu = evaluateGltfUnlitMaterial(unlitInput, {
      baseColorTextureLinearRgba: [
        srgbChannelToLinear(128 / 255), srgbChannelToLinear(64 / 255), srgbChannelToLinear(192 / 255), 128 / 255,
      ],
      vertexColor: color.values.slice(0, 4),
    });
    const expectedUnlit = [...cpu.rgba.slice(0,3).map(value => Math.round(value * 255)), 255];
    expectPixel(unlitPixel, expectedUnlit, 'accepted unlit MASK receiver');
    expectPixel(pbrMaskPixel, [0,0,0,255], 'shadowed PBR MASK receiver', 4);
    expectPixel(pbrOpaquePixel, [0,0,0,255], 'shadowed PBR OPAQUE receiver', 4);
    assert(unlitPixel[0]! + unlitPixel[1]! + unlitPixel[2]! > 8,
      'unlit MASK unexpectedly received directional shadow');
    assert(pbrMaskPixel[0]! + pbrMaskPixel[1]! + pbrMaskPixel[2]! < 8,
      'PBR MASK did not receive directional shadow');
    assert(pbrOpaquePixel[0]! + pbrOpaquePixel[1]! + pbrOpaquePixel[2]! < 8,
      'PBR OPAQUE did not receive directional shadow');

    return 'PASS: actual mixed GLB, MASK alpha (factor×sRGB texture×COLOR_0), and production viewer CSM shaders/layout. ' +
      'Unlit stays lit independent of CSM [' + Array.from(unlitPixel).join(',') + ']; shadowed PBR MASK [' +
      Array.from(pbrMaskPixel).join(',') + ']; shadowed PBR OPAQUE [' + Array.from(pbrOpaquePixel).join(',') + '].';
  } finally {
    images?.dispose();
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* teardown */ } }
    for (const texture of textures) { try { texture.destroy(); } catch { /* teardown */ } }
    baseUpload?.destroy();
    device.destroy();
  }
}
