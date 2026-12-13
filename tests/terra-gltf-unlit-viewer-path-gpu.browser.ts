import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import {
  evaluateGltfUnlitMaterial,
  prepareGltfUnlitGpuMaterialInputs,
  srgbChannelToLinear,
} from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';
import { withGltfUnlitViewerShader } from '../src/terra/gltf/materials/gltf-unlit-viewer-shader.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { packViewerBaseColorUvTransform } from '../src/terra/viewer/materials/viewer-base-color-uv.ts';
import { packViewerPbrTextureUvTransforms } from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';
import { packViewerEmissiveFactor } from '../src/terra/viewer/materials/viewer-emissive-strength.ts';
import { createGltfUnlitMaterialGpuFixtureGlb } from './terra-gltf-unlit-material-gpu.browser.ts';

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function identityMatrix(): Float32Array {
  const result = new Float32Array(16);
  result[0] = result[5] = result[10] = result[15] = 1;
  return result;
}

function shaderErrors(info: GPUCompilationInfo): string[] {
  return info.messages.filter(message => message.type === 'error')
    .map(message => 'line ' + message.lineNum + ': ' + message.message);
}

function packMaterial(material: ReturnType<typeof parseStaticGLB>['materials'][number], alphaCutoff: number): Float32Array {
  const uv0 = packViewerBaseColorUvTransform();
  const pbrUv = packViewerPbrTextureUvTransforms();
  const emissive = packViewerEmissiveFactor(material.emissiveFactor, 1);
  return new Float32Array([
    material.baseColorFactor[0]!, material.baseColorFactor[1]!, material.baseColorFactor[2]!, material.baseColorFactor[3]!,
    ...emissive,
    material.metallicFactor, material.roughnessFactor, material.doubleSided ? 1 : 0, 1,
    material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0,
    alphaCutoff, 1, 0,
    ...uv0,
    ...pbrUv,
  ]);
}

function createSolidTexture(device: GPUDevice, rgba: readonly [number, number, number, number], srgb: boolean): GPUTexture {
  const texture = device.createTexture({
    label: 'viewer-compatible unlit fixture fallback',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, {
    width: 1, height: 1, depthOrArrayLayers: 1,
  });
  return texture;
}

export async function runGltfUnlitViewerPathGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let imageResolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  try {
    const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
    if (!parsed.bin) throw new Error('Fixture GLB has no BIN chunk');
    const document = parsed.json as Record<string, unknown>;
    const mesh = parseStaticGLB(createGltfUnlitMaterialGpuFixtureGlb(), {
      sceneHandling: 'external',
      textureHandling: 'external',
      unlitHandling: 'external',
    });
    imageResolution = await resolveGltfTextureImages(
      document as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
      { createImageBitmap: blob => createImageBitmap(blob, {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
      }) },
    );
    assert(imageResolution.textures.length === 1, 'GLB image resolver did not produce the embedded base-color texture');
    const uploadedBase = uploadImageBitmap(device, imageResolution.textures[0]!.image, {
      colorSpace: 'srgb',
      sampler: { minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 },
    });
    textures.push(uploadedBase.texture);

    const descriptors = resolveGltfUnlitMaterialDescriptors(document);
    const inputs = descriptors.materials.map(descriptor => {
      if (!descriptor) throw new Error('Expected every fixture material to use KHR_materials_unlit');
      return prepareGltfUnlitGpuMaterialInputs(descriptor, imageResolution!.textures.length);
    });
    const selectedMaterials = [0, 1, 2];
    const selectedPrimitives = [0, 1, 2];
    const materialUniforms = selectedMaterials.map(index => packMaterial(
      mesh.materials[index]!,
      index === 1 ? 0.2 : mesh.materials[index]!.alphaCutoff,
    ));
    const geometry = selectedPrimitives.map(index => createInterleavedGeometry(mesh.primitives[index]!));
    const vertexBuffers = geometry.map((packed, i) => {
      const buffer = device.createBuffer({
        label: 'production viewer 64-byte interleaved GLB vertices ' + i,
        size: packed.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      buffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, packed.vertices);
      return buffer;
    });
    const indexBuffers = geometry.map((packed, i) => {
      const buffer = device.createBuffer({
        label: 'production viewer expanded triangle indices ' + i,
        size: packed.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      buffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, packed.indices);
      return buffer;
    });

    const shBuffer = device.createBuffer({ label: 'disabled viewer diffuse SH', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(shBuffer);
    const shadowBuffer = device.createBuffer({ label: 'viewer shadow fallback uniforms', size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(shadowBuffer);
    const modelData = new Float32Array(36);
    modelData.set(identityMatrix(), 0);
    modelData.set(identityMatrix(), 16);
    modelData.set([1, 0, 0, 0], 32);
    const modelBuffer = device.createBuffer({ label: 'production viewer model uniforms', size: modelData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(modelBuffer);
    device.queue.writeBuffer(modelBuffer, 0, modelData);

    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112,
      diffuseShUniformBytes: 160,
      shadowUniformBytes: 96,
      materialUniformBytes: 160,
      modelUniformBytes: 144,
    });
    const sceneGroup = (sceneBuffer: GPUBuffer) => device.createBindGroup({
      layout: layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer, size: 112 } },
        { binding: 1, resource: { buffer: shBuffer, size: 160 } },
        { binding: 2, resource: { buffer: shadowBuffer, size: 96 } },
      ],
    });
    const materialGroups = materialUniforms.map(data => {
      const uniform = device.createBuffer({ label: 'production viewer material uniform', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      buffers.push(uniform);
      device.queue.writeBuffer(uniform, 0, data);
      const dummyMr = createSolidTexture(device, [255, 255, 255, 255], false);
      const dummyEmissive = createSolidTexture(device, [0, 0, 0, 255], true);
      const dummyNormal = createSolidTexture(device, [128, 128, 255, 255], false);
      const dummyOcclusion = createSolidTexture(device, [255, 255, 255, 255], false);
      textures.push(dummyMr, dummyEmissive, dummyNormal, dummyOcclusion);
      const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
      return device.createBindGroup({
        layout: layouts.material,
        entries: [
          { binding: 0, resource: { buffer: uniform, size: 160 } },
          { binding: 1, resource: uploadedBase.view },
          { binding: 2, resource: uploadedBase.sampler },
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
    const modelGroup = device.createBindGroup({
      layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer: modelBuffer, size: 144 } }],
    });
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
    const pbrModule = device.createShaderModule({ label: 'production Terra viewer PBR', code: terraViewerShader });
    const unlitModule = device.createShaderModule({
      label: 'production Terra viewer KHR_materials_unlit variant',
      code: withGltfUnlitViewerShader(terraViewerShader),
    });
    for (const [name, module] of [['PBR', pbrModule], ['unlit', unlitModule]] as const) {
      const errors = shaderErrors(await module.getCompilationInfo());
      if (errors.length) throw new Error(name + ' production shader compilation failed: ' + errors.join('; '));
    }

    const pipelines = new Map<string, GPURenderPipeline>();
    for (const [key, module, materialIndex] of [
      ['unlit-mask', unlitModule, 0],
      ['unlit-rejected-mask', unlitModule, 1],
      ['unlit-pbr-control', unlitModule, 2],
      ['pbr-lit-control', pbrModule, 2],
    ] as const) {
      const material = inputs[materialIndex]!;
      pipelines.set(key, device.createRenderPipeline({
        label: key,
        layout: layouts.directPipeline,
        vertex: { module, entryPoint: 'vertexMain', buffers: [vertexLayout] },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: material.doubleSided ? 'none' : 'back' },
      }));
    }

    // The test render helper creates its own scene group per light. Supply the
    // shared SH/shadow buffers and the selected material/model groups.
    const render = async (
      pipeline: GPURenderPipeline,
      primitiveIndex: number,
      materialIndex: number,
      light: readonly [number, number, number],
    ) => {
      const sceneData = new Float32Array(28);
      sceneData.set(identityMatrix(), 0);
      sceneData.set([0, 0, 2, 1], 16);
      sceneData.set([...light, 100], 20);
      sceneData.set([100, 100, 100, 1], 24);
      const sceneBuffer = device.createBuffer({
        label: 'production viewer per-draw scene uniforms',
        size: 112,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(sceneBuffer, 0, sceneData);
      const bindGroup = sceneGroup(sceneBuffer);
      const pixel = await renderDraw(
        device, pipeline, bindGroup, materialGroups[materialIndex]!, modelGroup,
        vertexBuffers[primitiveIndex]!, indexBuffers[primitiveIndex]!,
        geometry[primitiveIndex]!.indices.length,
      );
      sceneBuffer.destroy();
      return pixel;
    };

    const maskAccept = await render(pipelines.get('unlit-mask')!, 0, 0, [0, 0, 2]);
    const maskReject = await render(pipelines.get('unlit-rejected-mask')!, 1, 1, [0, 0, 2]);
    const unlitFront = await render(pipelines.get('unlit-pbr-control')!, 2, 2, [0, 0, 2]);
    const unlitBack = await render(pipelines.get('unlit-pbr-control')!, 2, 2, [0, 0, -2]);
    const pbrFront = await render(pipelines.get('pbr-lit-control')!, 2, 2, [0, 0, 2]);
    const pbrBack = await render(pipelines.get('pbr-lit-control')!, 2, 2, [0, 0, -2]);

    const texelLinear = [
      srgbChannelToLinear(128 / 255),
      srgbChannelToLinear(64 / 255),
      srgbChannelToLinear(192 / 255),
      128 / 255,
    ] as const;
    const vertexColors = mesh.primitives[2]!.attributes.COLOR_0!.values;
    const cpuUnlit = evaluateGltfUnlitMaterial(inputs[2]!, {
      baseColorTextureLinearRgba: texelLinear,
      vertexColor: vertexColors.slice(0, 4),
    });
    assert(!cpuUnlit.discarded, 'OPAQUE CPU oracle unexpectedly discarded');
    const expected = cpuUnlit.rgba.map(value => Math.round(Math.max(0, Math.min(1, value)) * 255));
    assert(maskAccept[3] === 255, 'MASK cutoff below alpha product should retain opaque depth/color coverage');
    assert(maskReject[3] === 0, 'MASK cutoff above alpha product should discard');
    for (let i = 0; i < 4; i += 1) {
      assert(Math.abs(unlitFront[i]! - unlitBack[i]!) <= 1,
        'production unlit pixel changed with punctual light at channel ' + i +
        ': front=' + Array.from(unlitFront).join(',') + ' back=' + Array.from(unlitBack).join(','));
      assert(Math.abs(unlitFront[i]! - expected[i]!) <= 2,
        'production unlit output differs from decoded GLB CPU product at channel ' + i +
        ': GPU=' + Array.from(unlitFront).join(',') + ' CPU=' + expected.join(','));
    }
    assert(pbrFront.slice(0, 3).some((value, i) => Math.abs(value - pbrBack[i]!) > 2),
      'production PBR control did not change under opposite punctual light directions: front=' +
      Array.from(pbrFront).join(',') + ' back=' + Array.from(pbrBack).join(','));
    return 'PASS: real generated GLB → static importer/unlit descriptors → decoded embedded image and normalized COLOR_0 → production 64-byte geometry, material ABI/layout, and viewer shader. ' +
      'Unlit unchanged across opposite light directions: ' + Array.from(unlitFront).join(',') +
      '; PBR changed: front ' + Array.from(pbrFront).join(',') + ' / back ' + Array.from(pbrBack).join(',') +
      '; MASK keep/discard alpha ' + maskAccept[3] + '/' + maskReject[3] + '.';
  } finally {
    imageResolution?.dispose();
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* device teardown */ }
    }
    for (const texture of textures) {
      try { texture.destroy(); } catch { /* device teardown */ }
    }
    device.destroy();
  }
}

async function renderDraw(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  sceneGroup: GPUBindGroup,
  materialGroup: GPUBindGroup,
  modelGroup: GPUBindGroup,
  vertex: GPUBuffer,
  index: GPUBuffer,
  indexCount: number,
): Promise<Uint8Array> {
  const target = device.createTexture({
    label: 'viewer production shader output target',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    label: 'viewer production shader output readback',
    size: 256,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'viewer production pipeline material draw' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, sceneGroup);
    pass.setBindGroup(1, materialGroup);
    pass.setBindGroup(2, modelGroup);
    pass.setVertexBuffer(0, vertex);
    pass.setIndexBuffer(index, 'uint32');
    pass.drawIndexed(indexCount);
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const pixel = new Uint8Array(readback.getMappedRange().slice(0, 4));
    readback.unmap();
    return pixel;
  } finally {
    readback.destroy();
    target.destroy();
  }
}
