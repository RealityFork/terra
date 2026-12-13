import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import {
  evaluateGltfUnlitMaterial,
  prepareGltfUnlitGpuMaterialInputs,
  srgbChannelToLinear,
} from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';
import {
  prepareGltfMaterialDrawPlan,
  requireGltfMaterialPipeline,
  type GltfMaterialDrawPlan,
} from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import { withGltfUnlitViewerShader } from '../src/terra/gltf/materials/gltf-unlit-viewer-shader.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { packViewerBaseColorUvTransform } from '../src/terra/viewer/materials/viewer-base-color-uv.ts';
import { packViewerPbrTextureUvTransforms } from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';
import { packViewerEmissiveFactor } from '../src/terra/viewer/materials/viewer-emissive-strength.ts';
import { createGltfMixedMaterialPipelineGpuFixtureGlb } from './terra-gltf-unlit-material-gpu.browser.ts';

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function identityMatrix(): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  return matrix;
}

function materialUniform(
  material: ReturnType<typeof parseStaticGLB>['materials'][number],
  alphaCutoff: number,
): Float32Array {
  return new Float32Array([
    material.baseColorFactor[0]!, material.baseColorFactor[1]!, material.baseColorFactor[2]!, material.baseColorFactor[3]!,
    ...packViewerEmissiveFactor(material.emissiveFactor, 1),
    material.metallicFactor, material.roughnessFactor, material.doubleSided ? 1 : 0, 1,
    material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0,
    alphaCutoff, 1, 0,
    ...packViewerBaseColorUvTransform(),
    ...packViewerPbrTextureUvTransforms(),
  ]);
}

function matrixBuffer(
  device: GPUDevice,
  translation: readonly [number, number],
  scale: number,
): GPUBuffer {
  const model = new Float32Array(36);
  model.set(identityMatrix(), 0);
  model[0] = model[5] = scale;
  model[12] = translation[0];
  model[13] = translation[1];
  const normal = new Float32Array(identityMatrix());
  normal[0] = normal[5] = normal[10] = 1 / scale;
  model.set(normal, 16);
  model.set([1, 0, 0, 0], 32);
  const buffer = device.createBuffer({
    label: 'mixed material viewer model instance',
    size: model.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, model);
  return buffer;
}

function solidTexture(device: GPUDevice, rgba: readonly [number, number, number, number], srgb: boolean): GPUTexture {
  const texture = device.createTexture({
    label: 'mixed material viewer fallback texture',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, {
    width: 1, height: 1, depthOrArrayLayers: 1,
  });
  return texture;
}

function assertPixelNear(actual: Uint8Array, expected: readonly number[], label: string): void {
  for (let i = 0; i < 4; i += 1) {
    if (Math.abs(actual[i]! - expected[i]!) > 3) {
      throw new Error(label + ' mismatch: GPU [' + Array.from(actual).join(',') + '] CPU [' + expected.join(',') + ']');
    }
  }
}

export async function runGltfMixedMaterialPipelineGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let imageResolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let uploadedBase: ReturnType<typeof uploadImageBitmap> | undefined;
  try {
    const glb = createGltfMixedMaterialPipelineGpuFixtureGlb();
    const parsed = parseGLB(glb);
    if (!parsed.bin) throw new Error('Mixed fixture GLB has no BIN chunk');
    const document = parsed.json as Record<string, unknown>;
    const scene = parseStaticGLB(glb, {
      sceneHandling: 'external',
      textureHandling: 'external',
      unlitHandling: 'external',
    });
    const descriptors = resolveGltfUnlitMaterialDescriptors(document);
    const route = prepareGltfMaterialDrawPlan(document, scene, descriptors);
    assert(route[0]?.pipeline === 'unlit' && route[0].alphaMode === 'MASK',
      'first material did not route to the unlit MASK variant');
    assert(route[2]?.pipeline === 'pbr' && route[2].alphaMode === 'OPAQUE',
      'material 2 did not route to the ordinary PBR variant');
    assert(route[3]?.pipeline === 'unlit' && route[3].alphaMode === 'BLEND',
      'unlit BLEND did not retain its alpha variant in the mixed plan');

    imageResolution = await resolveGltfTextureImages(
      document as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
      { createImageBitmap: blob => createImageBitmap(blob, {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
      }) },
    );
    uploadedBase = uploadImageBitmap(device, imageResolution.textures[0]!.image, {
      colorSpace: 'srgb',
      sampler: { minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 },
    });

    const unlitInputs = descriptors.materials.map((descriptor) => descriptor === null
      ? null
      : prepareGltfUnlitGpuMaterialInputs(descriptor, imageResolution!.textures.length));

    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112,
      diffuseShUniformBytes: 160,
      shadowUniformBytes: 96,
      materialUniformBytes: 160,
      modelUniformBytes: 144,
    });
    const shBuffer = device.createBuffer({ label: 'mixed direct pipeline disabled SH', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shadowBuffer = device.createBuffer({ label: 'mixed direct pipeline shadow placeholder', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(shBuffer, shadowBuffer);
    const sceneData = new Float32Array(28);
    sceneData.set(identityMatrix(), 0);
    sceneData.set([0, 0, 2, 1], 16);
    sceneData.set([0, 0, 2, 100], 20);
    sceneData.set([100, 100, 100, 1], 24);
    const sceneBuffer = device.createBuffer({ label: 'mixed viewer scene uniforms', size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(sceneBuffer);
    device.queue.writeBuffer(sceneBuffer, 0, sceneData);
    const sceneGroup = device.createBindGroup({
      layout: layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer, size: 112 } },
        { binding: 1, resource: { buffer: shBuffer, size: 160 } },
        { binding: 2, resource: { buffer: shadowBuffer, size: 96 } },
      ],
    });

    const materialGroups = scene.materials.map((material, index) => {
      const descriptor = descriptors.materials[index];
      const materialInput = unlitInputs[index];
      if (descriptor && !materialInput) throw new Error('unlit descriptor did not produce GPU material inputs');
      const cutoff = index === 1 ? 0.2 : material.alphaCutoff;
      // Both pipeline families consume the same 160-byte production viewer material ABI.
      const uniformData = materialUniform(material, cutoff);
      assert(uniformData.length === 40, 'material ABI must remain 160 bytes for both PBR and unlit');
      const uniform = device.createBuffer({ label: 'mixed viewer material ABI ' + index, size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      buffers.push(uniform);
      device.queue.writeBuffer(uniform, 0, uniformData);
      const dummyMr = solidTexture(device, [255, 255, 255, 255], false);
      const dummyEmissive = solidTexture(device, [0, 0, 0, 255], true);
      const dummyNormal = solidTexture(device, [128, 128, 255, 255], false);
      const dummyOcclusion = solidTexture(device, [255, 255, 255, 255], false);
      textures.push(dummyMr, dummyEmissive, dummyNormal, dummyOcclusion);
      const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
      return device.createBindGroup({
        layout: layouts.material,
        entries: [
          { binding: 0, resource: { buffer: uniform, size: 160 } },
          { binding: 1, resource: uploadedBase!.view },
          { binding: 2, resource: uploadedBase!.sampler },
          { binding: 3, resource: dummyMr.createView() },
          { binding: 4, resource: sampler },
          { binding: 5, resource: dummyEmissive.createView() },
          { binding: 6, resource: sampler },
          { binding: 7, resource: dummyNormal.createView() },
          { binding: 8, resource: sampler },
          { binding: 9, resource: dummyOcclusion.createView() },
          { binding: 10, resource: sampler },
        ],
      });
    });

    const selectedPrimitiveIndices = [0, 2, 3];
    const vertexLayout: GPUVertexBufferLayout = {
      arrayStride: 64,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ],
    };
    const geometries = selectedPrimitiveIndices.map(index => createInterleavedGeometry(scene.primitives[index]!));
    const vertexBuffers = geometries.map((geometry, index) => {
      const buffer = device.createBuffer({
        label: 'mixed draw viewer interleaved vertices ' + index,
        size: geometry.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      buffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, geometry.vertices);
      return buffer;
    });
    const indexBuffers = geometries.map((geometry, index) => {
      const buffer = device.createBuffer({
        label: 'mixed draw viewer indices ' + index,
        size: geometry.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      buffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, geometry.indices);
      return buffer;
    });
    const modelBuffers = [
      matrixBuffer(device, [-0.5, 0], 0.2),
      matrixBuffer(device, [0.5, 0], 0.2),
      matrixBuffer(device, [0, 0.72], 0.08),
    ];
    buffers.push(...modelBuffers);
    const modelGroups = modelBuffers.map(buffer => device.createBindGroup({
      layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer, size: 144 } }],
    }));

    const pbrModule = device.createShaderModule({ label: 'mixed material production PBR viewer shader', code: terraViewerShader });
    const unlitModule = device.createShaderModule({
      label: 'mixed material production unlit viewer shader',
      code: withGltfUnlitViewerShader(terraViewerShader),
    });
    const compilationErrors = [
      ...((await pbrModule.getCompilationInfo()).messages.filter(message => message.type === 'error')
        .map(message => 'PBR line ' + message.lineNum + ': ' + message.message)),
      ...((await unlitModule.getCompilationInfo()).messages.filter(message => message.type === 'error')
        .map(message => 'unlit line ' + message.lineNum + ': ' + message.message)),
    ];
    if (compilationErrors.length) throw new Error('Mixed production shader compilation failed: ' + compilationErrors.join('; '));

    const modules = { pbr: pbrModule, unlit: unlitModule };
    const uniquePlans = new Map(route.map(draw => [draw.pipelineKey, draw]));
    const pipelines = new Map<string, GPURenderPipeline>();
    device.pushErrorScope('validation');
    for (const [key, draw] of uniquePlans) {
      const module = modules[draw.pipeline];
      const blend = draw.alphaMode === 'BLEND' ? {
        color: { srcFactor: 'src-alpha' as const, dstFactor: 'one-minus-src-alpha' as const, operation: 'add' as const },
        alpha: { srcFactor: 'one' as const, dstFactor: 'one-minus-src-alpha' as const, operation: 'add' as const },
      } : undefined;
      pipelines.set(key, device.createRenderPipeline({
        label: 'mixed material ' + key,
        layout: layouts.directPipeline,
        vertex: { module, entryPoint: 'vertexMain', buffers: [vertexLayout] },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm', ...(blend ? { blend } : {}) }] },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: draw.doubleSided ? 'none' : 'back' },
      }));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Mixed material pipeline validation failed: ' + pipelineError.message);

    const colorTarget = device.createTexture({
      label: 'mixed PBR/unlit material output',
      size: { width: 64, height: 64, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(colorTarget);
    const readback = device.createBuffer({
      label: 'mixed material pixel readback',
      size: 64 * 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(readback);
    const drawIndices = [0, 2, 3];
    const modelGroupIndices = [0, 1, 2];
    const passEncoder = device.createCommandEncoder({ label: 'mixed PBR and unlit draw list' });
    const pass = passEncoder.beginRenderPass({
      colorAttachments: [{
        view: colorTarget.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    for (let drawIndex = 0; drawIndex < drawIndices.length; drawIndex += 1) {
      const sourcePrimitiveIndex = drawIndices[drawIndex]!;
      const drawPlan = route[sourcePrimitiveIndex]!;
      const pipeline = requireGltfMaterialPipeline(drawPlan, pipelines);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, materialGroups[drawPlan.materialIndex!]!);
      pass.setBindGroup(2, modelGroups[modelGroupIndices[drawIndex]!]!);
      const selectedGeometry = geometries[drawIndex]!;
      pass.setVertexBuffer(0, vertexBuffers[drawIndex]!);
      pass.setIndexBuffer(indexBuffers[drawIndex]!, 'uint32');
      pass.drawIndexed(selectedGeometry.indices.length);
    }
    pass.end();
    passEncoder.copyTextureToBuffer(
      { texture: colorTarget },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 64 },
      { width: 64, height: 64, depthOrArrayLayers: 1 },
    );
    device.queue.submit([passEncoder.finish()]);
    const validation = await device.popErrorScope();
    if (validation) throw new Error('Mixed PBR/unlit command validation failed: ' + validation.message);
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const pixelAt = (x: number, y: number) => pixels.subarray(y * 256 + x * 4, y * 256 + x * 4 + 4);
    const maskPixel = pixelAt(16, 32);
    const pbrPixel = pixelAt(48, 32);
    assert(maskPixel[3] === 255, 'mixed-pass unlit MASK draw did not write accepted coverage: ' + Array.from(maskPixel).join(','));
    assert(pbrPixel[3] === 255 && pbrPixel[0]! + pbrPixel[1]! + pbrPixel[2]! > 12,
      'mixed-pass PBR draw did not produce lit output: ' + Array.from(pbrPixel).join(','));

    const alphaBytes = 128 / 255;
    const vertexColor = scene.primitives[0]!.attributes.COLOR_0!.values;
    const cpuUnlit = evaluateGltfUnlitMaterial(unlitInputs[0]!, {
      baseColorTextureLinearRgba: [
        srgbChannelToLinear(128 / 255),
        srgbChannelToLinear(64 / 255),
        srgbChannelToLinear(192 / 255),
        alphaBytes,
      ],
      vertexColor: vertexColor.values.slice(0, 4),
    });
    const expectedRgb = cpuUnlit.rgba.slice(0, 3).map(value => Math.round(Math.max(0, Math.min(1, value)) * 255));
    assertPixelNear(maskPixel, [...expectedRgb, 255], 'mixed unlit MASK output');

    const noUnlitPipeline = new Map([...pipelines].filter(([key]) => !key.startsWith('unlit:')));
    let fallbackRejected = false;
    try { requireGltfMaterialPipeline(route[0]!, noUnlitPipeline); } catch { fallbackRejected = true; }
    assert(fallbackRejected, 'missing unlit variant must not fall through to a PBR pipeline');

    return 'PASS: mixed material GLB routed in one render pass; unlit MASK and PBR OPAQUE use compatible production viewer layouts. ' +
      'Unlit pixel [' + Array.from(maskPixel).join(',') + '], PBR pixel [' + Array.from(pbrPixel).join(',') +
      '], unavailable unlit route rejected.';
  } finally {
    imageResolution?.dispose();
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* device teardown */ }
    }
    for (const texture of textures) {
      try { texture.destroy(); } catch { /* device teardown */ }
    }
    uploadedBase?.destroy();
    device.destroy();
  }
}
