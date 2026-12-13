import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  createTerraPunctualLightViewerIntegration,
  TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
} from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const extent = 16;
const rowPitch = 256;
const baseColor: [number, number, number] = [0.12, 0.07, 0.035];
const roughness = 0.55;

function bytes(view: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(new ArrayBuffer(view.byteLength));
  copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  return copy;
}
function expectNear(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 0.025) {
    throw new Error(label + ': GPU ' + actual + ', CPU ' + expected + ' ± 0.025');
  }
}
function vertexData(): Float32Array {
  const values = new Float32Array(3 * 16);
  const vertices = [
    [-0.85, -0.85, 0], [0.85, -0.85, 0], [0, 0.85, 0],
  ];
  vertices.forEach((position, index) => {
    const offset = index * 16;
    values.set(position, offset);
    values.set([0, 0, 1], offset + 3);
    values.set([0.5, 0.5], offset + 6);
    values.set([1, 0, 0, 1], offset + 8);
    values.set([1, 1, 1, 1], offset + 12);
  });
  return values;
}
function identity4(): number[] {
  return [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
}
function materialData(): Float32Array {
  const values = new Float32Array(TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES / 4);
  values.set([...baseColor, 1], 0);
  values.set([0, 0, 0, 1], 4);
  values.set([0, roughness, 0, 1], 8);
  values.set([0, 0.5, 0, 0], 12);
  values.set([1,0,0,0, 0,1,0,0], 16);
  values.set([1,0,0,0, 0,1,0,0], 24);
  values.set([1,0,0,0, 0,1,0,0], 32);
  return values;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();

  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  let target: GPUTexture | undefined;
  let readback: GPUBuffer | undefined;
  let integration: Awaited<ReturnType<typeof createTerraPunctualLightViewerIntegration>> | undefined;
  let openedScopes = 0;
  let uncapturedError = '';
  const onUncaptured = (event: Event): void => {
    uncapturedError = (event as GPUUncapturedErrorEvent).error.message;
  };
  device.addEventListener('uncapturederror', onUncaptured);
  try {
    device.pushErrorScope('validation');
    openedScopes += 1;
    device.pushErrorScope('out-of-memory');
    openedScopes += 1;
    const glb = buildTerraPunctualLightDemoGlb();
    const parsed = parseGLB(glb);
    integration = await createTerraPunctualLightViewerIntegration(device, glb, {
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
      renderer: {
        format: 'rgba8unorm',
        materialLayout: device.createBindGroupLayout({ entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ] }),
        modelLayout: device.createBindGroupLayout({ entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
            buffer: { type: 'uniform', minBindingSize: 144 } },
        ] }),
        vertexBuffers: [{
          arrayStride: 64,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' },
            { shaderLocation: 3, offset: 32, format: 'float32x4' },
            { shaderLocation: 4, offset: 48, format: 'float32x4' },
          ],
        }],
        alphaMode: 'OPAQUE',
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        label: 'punctual viewer integration 160-byte ABI fixture',
      },
    });
    if (!integration.renderer) throw new Error('direct renderer unavailable: ' + integration.rendererError);

    const scene = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const diffuseSh = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const material = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const model = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const vertex = device.createBuffer({ size: 3 * 64, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    ownedBuffers.push(scene, diffuseSh, material, model, vertex);

    const sceneValues = new Float32Array(28);
    sceneValues.set(identity4(), 0);
    sceneValues.set([0, 0, 3, 1], 16);
    device.queue.writeBuffer(scene, 0, bytes(sceneValues));
    device.queue.writeBuffer(diffuseSh, 0, new Uint8Array(new ArrayBuffer(160)));
    device.queue.writeBuffer(material, 0, bytes(materialData()));
    const modelValues = new Float32Array(36);
    modelValues.set(identity4(), 0);
    modelValues.set(identity4(), 16);
    modelValues.set([1, 0, 0, 0], 32);
    device.queue.writeBuffer(model, 0, bytes(modelValues));
    device.queue.writeBuffer(vertex, 0, bytes(vertexData()));

    const makeTexture = (pixel: number[]): GPUTexture => {
      const texture = device.createTexture({
        size: { width: 1, height: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      ownedTextures.push(texture);
      device.queue.writeTexture({ texture }, new Uint8Array(pixel),
        { bytesPerRow: 4, rowsPerImage: 1 }, { width: 1, height: 1 });
      return texture;
    };
    const white = makeTexture([255,255,255,255]);
    const black = makeTexture([0,0,0,255]);
    const flatNormal = makeTexture([128,128,255,255]);
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const materialGroup = device.createBindGroup({
      layout: integration.renderer.pipeline.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: { buffer: material } },
        { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
        { binding: 3, resource: white.createView() }, { binding: 4, resource: sampler },
        { binding: 5, resource: black.createView() }, { binding: 6, resource: sampler },
        { binding: 7, resource: flatNormal.createView() }, { binding: 8, resource: sampler },
        { binding: 9, resource: white.createView() }, { binding: 10, resource: sampler },
      ],
    });
    const modelGroup = device.createBindGroup({
      layout: integration.renderer.pipeline.getBindGroupLayout(2),
      entries: [{ binding: 0, resource: { buffer: model } }],
    });

    const modes = {
      directPbrEnabled: true,
      directionalShadowActive: false,
      cascadedShadowActive: false,
      ssaoActive: false,
      clusterActive: false,
      workgroupCompactActive: false,
      skinningActive: false,
      morphActive: false,
      mirrorWindingCompatible: true,
      hizActive: false,
      specularIblActive: false,
      attributeAwareLodActive: false,
    } as const;
    const fallbackShader = device.createShaderModule({ code: `
      @vertex fn fallbackVertex(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
        return vec4<f32>(position, 1.0);
      }
      @fragment fn fallbackFragment() -> @location(0) vec4<f32> {
        return vec4<f32>(0.1, 0.1, 0.1, 1.0);
      }
    ` });
    const fallbackPipeline = device.createRenderPipeline({
      layout: integration.renderer.pipelineLayout,
      vertex: { module: fallbackShader, entryPoint: 'fallbackVertex', buffers: [{
        arrayStride: 64, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
      }] },
      fragment: { module: fallbackShader, entryPoint: 'fallbackFragment', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const directInputFallback = {
      pipeline: fallbackPipeline,
      sceneBindGroup: integration.renderer.createSceneBindGroup({
        sceneUniformBuffer: scene,
        diffuseShUniformBuffer: diffuseSh,
        lights: integration.sceneController.lightBuffer!,
      }),
    };
    const frame = integration.selectFrame({
      modes, sceneUniformBuffer: scene, diffuseShUniformBuffer: diffuseSh, fallback: directInputFallback,
    });
    if (frame.lightingMode !== 'punctual-direct') throw new Error('coordinator did not select direct PBR: ' + frame.reason);
    if (frame.selection.lightingMode !== 'punctual-direct') throw new Error('renderer did not bind imported light buffer');

    const unsupportedFrame = integration.selectFrame({
      modes: { ...modes, ssaoActive: true },
      sceneUniformBuffer: scene,
      diffuseShUniformBuffer: diffuseSh,
      fallback: directInputFallback,
    });
    if (unsupportedFrame.lightingMode !== 'fallback' ||
        unsupportedFrame.selection.pipeline !== directInputFallback.pipeline ||
        unsupportedFrame.selection.sceneBindGroup !== directInputFallback.sceneBindGroup) {
      throw new Error('SSAO mode did not return the supplied viewer fallback');
    }

    target = device.createTexture({
      size: { width: extent, height: extent },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    readback = device.createBuffer({
      size: rowPitch * extent,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder({ label: 'punctual light viewer integration draw' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear', storeOp: 'store',
      }],
    });
    pass.setPipeline(frame.selection.pipeline);
    pass.setBindGroup(0, frame.selection.sceneBindGroup);
    pass.setBindGroup(1, materialGroup);
    pass.setBindGroup(2, modelGroup);
    pass.setVertexBuffer(0, vertex);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: rowPitch, rowsPerImage: extent },
      { width: extent, height: extent });
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const pixelBytes = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const document = parsed.json as unknown as Record<string, unknown>;
    const nodes = integration.sceneController.importedScene!.scene;
    const nodeRecords = document.nodes as unknown[];
    const matrices = Array.from({ length: nodeRecords.length }, (_, index) => nodes.getNode(index)?.worldMatrix);
    const lights = adaptGltfPunctualLights(document, matrices);
    const expected = evaluateGltfPunctualPbrDirectSum(
      lights, [0.0625, -0.0625, 0], [0,0,1], [0,0,3], {
        baseColor, metallic: 0, roughness,
      }).map((value) => Math.max(0, Math.min(1, value)));
    const offset = 8 * rowPitch + 8 * 4;
    const actual = [pixelBytes[offset]! / 255, pixelBytes[offset + 1]! / 255, pixelBytes[offset + 2]! / 255];
    for (let channel = 0; channel < 3; channel += 1) expectNear(actual[channel]!, expected[channel]!, 'center RGB ' + channel);
    if (uncapturedError) throw new Error('uncaptured GPU error: ' + uncapturedError);
    const scopePromises: Promise<GPUError | null>[] = [];
    while (openedScopes > 0) {
      openedScopes -= 1;
      scopePromises.push(device.popErrorScope());
    }
    const scopeResults = await Promise.allSettled(scopePromises);
    const scopeFailures = scopeResults.flatMap((entry) =>
      entry.status === 'rejected' ? [String(entry.reason)] : entry.value ? [entry.value.message] : []);
    if (scopeFailures.length > 0) throw new Error('WebGPU validation/OOM error: ' + scopeFailures.join('; '));
    result.textContent =
      'PASS · generated GLB imported lights → per-scene coordinator → PBR renderer with 160-byte material ABI → raster/readback. ' +
      'CPU RGB [' + expected.map((value) => value.toFixed(4)).join(', ') + '], GPU RGB [' +
      actual.map((value) => value.toFixed(4)).join(', ') + ']. SSAO selected caller fallback. ' +
      'This verifies a static triangle and direct-only integration; it does not validate viewer lighting quality or shadow support.';
  } finally {
    device.removeEventListener('uncapturederror', onUncaptured);
    const cleanupScopes: Promise<GPUError | null>[] = [];
    while (openedScopes > 0) {
      openedScopes -= 1;
      try { cleanupScopes.push(device.popErrorScope()); } catch { /* device may already be lost */ }
    }
    await Promise.allSettled(cleanupScopes);
    if (readback?.mapState === 'mapped') readback.unmap();
    readback?.destroy();
    target?.destroy();
    for (const buffer of ownedBuffers) buffer.destroy();
    for (const texture of ownedTextures) texture.destroy();
    await integration?.dispose();
    device.destroy();
  }
}

void run().catch((error) => {
  result.textContent = 'FAIL · ' + (error instanceof Error ? error.stack ?? error.message : String(error));
  result.style.color = '#ff9a9a';
});
