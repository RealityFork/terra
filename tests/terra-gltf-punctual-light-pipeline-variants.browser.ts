import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import {
  createTerraPunctualLightPipelineVariantSet,
  TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  type TerraPunctualVariantViewerModes,
} from '../src/terra/gltf/lighting/gltf-punctual-light-pipeline-variants.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const swatches = document.querySelector<HTMLDivElement>('#swatches')!;
const WIDTH = 128;
const HEIGHT = 48;
const FORMAT: GPUTextureFormat = 'rgba8unorm';
const LIGHTS_EXTENSION = 'KHR_lights_punctual';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }
function ownedBytes(source: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const result = new Uint8Array(new ArrayBuffer(source.byteLength));
  result.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  return result;
}
function packGlb(document: Record<string, unknown>, source: Uint8Array): Uint8Array<ArrayBuffer> {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonSize = align4(json.byteLength), binSize = align4(source.byteLength);
  const total = 12 + 8 + jsonSize + 8 + binSize;
  const result = new Uint8Array(new ArrayBuffer(total));
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonSize, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonSize); result.set(json, 20);
  const binHeader = 20 + jsonSize;
  view.setUint32(binHeader, binSize, true); view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(source, binHeader + 8);
  return result;
}
function buildVariantGlb(alphaMode?: 'MASK' | 'BLEND'): Uint8Array<ArrayBuffer> {
  const parsed = parseGLB(buildTerraPunctualLightDemoGlb());
  if (!parsed.bin) throw new Error('punctual demo GLB has no BIN chunk');
  const json = structuredClone(parsed.json) as unknown as Record<string, unknown>;
  const extensions = json.extensions as Record<string, Record<string, unknown>>;
  const lightExtension = extensions[LIGHTS_EXTENSION]!;
  const lights = lightExtension.lights as Array<Record<string, unknown>>;
  for (const light of lights) light.intensity = 0;
  lights.push(
    { name: 'front key', type: 'directional', color: [1, 1, 1], intensity: 1.2 },
    { name: 'back key', type: 'directional', color: [1, 1, 1], intensity: 1.2 },
  );
  const nodes = json.nodes as Array<Record<string, unknown>>;
  const root = nodes.find((node) => node.name === 'Fixture root')!;
  const children = root.children as number[];
  const frontNode = nodes.length;
  nodes.push({ name: 'front key node', extensions: { [LIGHTS_EXTENSION]: { light: lights.length - 2 } } });
  const backNode = nodes.length;
  nodes.push({
    name: 'back key node', rotation: [0, 1, 0, 0],
    extensions: { [LIGHTS_EXTENSION]: { light: lights.length - 1 } },
  });
  children.push(frontNode, backNode);

  const materials = json.materials as Array<Record<string, unknown>>;
  const doubleMaterial = structuredClone(materials[0]!);
  doubleMaterial.name = 'double-sided OPAQUE variant';
  doubleMaterial.doubleSided = true;
  materials.push(doubleMaterial);
  const meshes = json.meshes as Array<{ primitives: Array<Record<string, unknown>> }>;
  const sourcePrimitive = meshes[0]!.primitives[0]!;
  meshes[0]!.primitives.push({ ...sourcePrimitive, material: materials.length - 1 });
  if (alphaMode) materials[0]!.alphaMode = alphaMode;
  return packGlb(json, parsed.bin);
}
function modes(overrides: Partial<TerraPunctualVariantViewerModes> = {}): TerraPunctualVariantViewerModes {
  return {
    directPbrEnabled: true, directionalShadowActive: false, cascadedShadowActive: false,
    ssaoActive: false, clusterActive: false, workgroupCompactActive: false,
    skinningActive: false, morphActive: false, hizActive: false, specularIblActive: false,
    attributeAwareLodActive: false, ...overrides,
  };
}
function gpuFallback(): { pipeline: GPURenderPipeline; sceneBindGroup: GPUBindGroup } {
  return { pipeline: {} as GPURenderPipeline, sceneBindGroup: {} as GPUBindGroup };
}
function close(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 0.04) {
    throw new Error(label + ': GPU ' + actual + ', CPU ' + expected);
  }
}
function matrixWithPlacement(x: number, mirrored: boolean): Float32Array {
  const result = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  result[0] = mirrored ? -1 : 1;
  result[12] = x;
  return result;
}
function materialValues(doubleSided: boolean): Float32Array {
  const values = new Float32Array(40);
  values.set([0.72, 0.63, 0.48, 1], 0);
  values.set([0, 0, 0, 1], 4);
  values.set([0, 0.75, doubleSided ? 1 : 0, 1], 8);
  values.set([0, 0.5, 0, 0], 12);
  for (const [row0, row1] of [[16,20],[24,28],[32,36]]) {
    values.set([1,0,0,0], row0);
    values.set([0,1,0,0], row1);
  }
  return values;
}
function modelValues(x: number, mirrored: boolean): Float32Array {
  const values = new Float32Array(36);
  values.set([1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1], 0);
  values.set([mirrored ? -1 : 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], 16);
  values.set([mirrored ? -1 : 1,0,0,0], 32);
  return values;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const allBuffers: GPUBuffer[] = [];
  const allTextures: GPUTexture[] = [];
  let uncaptured = '';
  const onError = (event: Event) => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onError);
  void device.lost.then((info) => { if (info.reason !== 'destroyed') uncaptured = 'device lost: ' + info.message; });
  const sets: Array<Awaited<ReturnType<typeof createTerraPunctualLightPipelineVariantSet>>> = [];
  let target: GPUTexture | undefined;
  let readback: GPUBuffer | undefined;
  let scopeOpen = false;
  try {
    const glb = buildVariantGlb();
    const parsed = parseGLB(glb);
    if (!parsed.bin) throw new Error('fixture GLB BIN chunk missing');
    const document = parsed.json as unknown as Record<string, unknown>;
    const set = await createTerraPunctualLightPipelineVariantSet(device, glb, {
      renderer: {
        format: FORMAT,
        materialLayout: device.createBindGroupLayout({ label: 'variant fixture material layout', entries: [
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
        modelLayout: device.createBindGroupLayout({ label: 'variant fixture model layout', entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 144 } },
        ] }),
        vertexBuffers: [{ arrayStride: 64, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
          { shaderLocation: 4, offset: 48, format: 'float32x4' },
        ] }],
        depthStencil: undefined,
      },
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
    });
    sets.push(set);
    const scene = set.sceneController.importedScene;
    if (!scene || set.sceneController.status !== 'direct-ready') throw new Error('selected mixed OPAQUE GLB scene did not produce ready punctual lights');
    const worldMatrices = (document.nodes as unknown[]).map((_, index) => scene.scene.getNode(index)?.worldMatrix);
    const sceneUniformBuffer = makeBuffer(device, allBuffers, 112, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const diffuseShUniformBuffer = makeBuffer(device, allBuffers, 160, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const sceneUniforms = new Float32Array(28);
    sceneUniforms.set([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], 0);
    sceneUniforms.set([0,0,3,0], 16);
    device.queue.writeBuffer(sceneUniformBuffer, 0, ownedBytes(sceneUniforms));
    device.queue.writeBuffer(diffuseShUniformBuffer, 0, new Uint8Array(new ArrayBuffer(160)));
    const frame = set.selectFrame({
      modes: modes(),
      sceneUniformBuffer,
      diffuseShUniformBuffer,
      worldMatrices,
    });
    if (frame.lightingMode !== 'punctual-direct') throw new Error('four-pipeline scene unexpectedly selected fallback: ' + frame.reason);

    const primitive: StaticPrimitive = {
      meshIndex: 0, primitiveIndex: 0, mode: 4,
      positions: new Float32Array([-0.15,-0.18,0, 0.15,-0.18,0, 0,0.18,0]),
      normals: new Float32Array([0,0,1, 0,0,1, 0,0,1]),
      indices: new Uint32Array([0,1,2]),
      attributes: {},
      materialIndex: 0,
    };
    const geometry = createInterleavedGeometry(primitive);
    const backFacingGeometry = createInterleavedGeometry({
      ...primitive,
      normals: new Float32Array([0,0,-1, 0,0,-1, 0,0,-1]),
    });
    const vertex = makeBuffer(device, allBuffers, geometry.vertices.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const backFacingVertex = makeBuffer(device, allBuffers, backFacingGeometry.vertices.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(vertex, 0, ownedBytes(geometry.vertices));
    device.queue.writeBuffer(backFacingVertex, 0, ownedBytes(backFacingGeometry.vertices));
    const indexFront = makeBuffer(device, allBuffers, 12, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    const indexBack = makeBuffer(device, allBuffers, 12, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(indexFront, 0, ownedBytes(new Uint32Array([0,1,2])));
    device.queue.writeBuffer(indexBack, 0, ownedBytes(new Uint32Array([0,2,1])));

    const white = makeTexture(device, allTextures, 'variant base/metal/emissive/occlusion white', [255,255,255,255]);
    const black = makeTexture(device, allTextures, 'variant black emissive', [0,0,0,255]);
    const normal = makeTexture(device, allTextures, 'variant flat normal', [128,128,255,255]);
    const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });
    if (!frame.controllerFrame.lights) throw new Error('direct-ready frame has no light binding');
    const materialBuffers: GPUBuffer[] = [];
    const modelBuffers: GPUBuffer[] = [];
    const materialGroups: GPUBindGroup[] = [];
    const modelGroups: GPUBindGroup[] = [];
    const fallbackObject = gpuFallback();

    const drawItems = [
      { label: 'single-sided / normal winding', center: -0.75, doubleSided: false, mirrored: false, back: false, name: 'single' as const },
      { label: 'single-sided / mirrored', center: -0.25, doubleSided: false, mirrored: true, back: false, name: 'singleMirrored' as const },
      { label: 'double-sided / reversed face', center: 0.25, doubleSided: true, mirrored: false, back: true, name: 'double' as const },
      { label: 'double-sided / mirrored reversed face', center: 0.75, doubleSided: true, mirrored: true, back: true, name: 'doubleMirrored' as const },
    ];
    const rows: Array<{ label: string; color: [number,number,number] }> = [];

    const width = WIDTH, height = HEIGHT, rowPitch = 512;
    target = device.createTexture({ label: 'four pipeline variant pixel target', size: { width, height }, format: FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    readback = makeBuffer(device, allBuffers, rowPitch * height, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    for (const item of drawItems) {
      const material = makeBuffer(device, allBuffers, 160, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const model = makeBuffer(device, allBuffers, 144, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      materialBuffers.push(material); modelBuffers.push(model);
      device.queue.writeBuffer(material, 0, ownedBytes(materialValues(item.doubleSided)));
      device.queue.writeBuffer(model, 0, ownedBytes(modelValues(item.center, item.mirrored)));
      const variant = set.pipelines[item.name];
      materialGroups.push(device.createBindGroup({ layout: variant.pipeline.getBindGroupLayout(1), entries: [
        { binding: 0, resource: { buffer: material } }, { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
        { binding: 3, resource: white.createView() }, { binding: 4, resource: sampler }, { binding: 5, resource: black.createView() },
        { binding: 6, resource: sampler }, { binding: 7, resource: normal.createView() }, { binding: 8, resource: sampler },
        { binding: 9, resource: white.createView() }, { binding: 10, resource: sampler },
      ] }));
      modelGroups.push(device.createBindGroup({ layout: variant.pipeline.getBindGroupLayout(2), entries: [{ binding: 0, resource: { buffer: model } }] }));
    }

    device.pushErrorScope('validation'); scopeOpen = true;
    const encoder = device.createCommandEncoder({ label: 'render four punctual PBR pipeline variants' });
    const pass = encoder.beginRenderPass({ colorAttachments: [{
      view: target.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store',
    }] });
    drawItems.forEach((item, index) => {
      const selected = frame.selectDrawItem({ material: { alphaMode: 'OPAQUE', doubleSided: item.doubleSided }, mirrored: item.mirrored }, fallbackObject);
      if (selected.lightingMode !== 'punctual-direct') throw new Error(item.label + ' did not select its direct pipeline');
      const pipeline = set.pipelines[item.name];
      if (selected.pipeline !== pipeline.pipeline) throw new Error(item.label + ' selected a different pipeline object');
      pass.setPipeline(selected.pipeline);
      pass.setBindGroup(0, selected.sceneBindGroup);
      pass.setBindGroup(1, materialGroups[index]!);
      pass.setBindGroup(2, modelGroups[index]!);
      pass.setVertexBuffer(0, item.back ? backFacingVertex : vertex);
      pass.setIndexBuffer(item.back ? indexBack : indexFront, 'uint32');
      pass.drawIndexed(3);
    });
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: rowPitch, rowsPerImage: height }, { width, height });
    device.queue.submit([encoder.finish()]);
    const validation = await device.popErrorScope(); scopeOpen = false;
    if (validation) throw new Error('render pipeline validation: ' + validation.message);
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const lightRecords = adaptGltfPunctualLights(document, worldMatrices);
    const centers: number[] = [];
    for (let i = 0; i < drawItems.length; i++) {
      const item = drawItems[i]!;
      const pixelX = Math.round((item.center * 0.5 + 0.5) * WIDTH);
      const offset = HEIGHT / 2 * rowPitch + pixelX * 4;
      const actual: [number,number,number] = [pixels[offset]!/255, pixels[offset+1]!/255, pixels[offset+2]!/255];
      const expectedLinear = evaluateGltfPunctualPbrDirectSum(lightRecords, [item.center,0,0], [0,0,1], [0,0,3], {
        baseColor: [0.72,0.63,0.48], metallic: 0, roughness: 0.75,
      });
      const expected: [number,number,number] = expectedLinear.map((value) => Math.max(0,Math.min(1,value))) as [number,number,number];
      for (let c = 0; c < 3; c++) close(actual[c]!, expected[c]!, item.label + ' RGB ' + c);
      if (actual.every((channel) => channel < 0.015)) throw new Error(item.label + ' did not produce a visible lit pixel');
      rows.push({ label: item.label, color: actual });
      centers.push(pixelX);
    }
    for (let i = 1; i < centers.length; i++) {
      if (centers[i] === centers[i-1]) throw new Error('variant test pixels unexpectedly overlap');
    }

    for (const alphaMode of ['MASK','BLEND'] as const) {
      const gatedSet = await createTerraPunctualLightPipelineVariantSet(device, buildVariantGlb(alphaMode), {
        renderer: {
          format: FORMAT, materialLayout: set.pipelines.single.pipeline.getBindGroupLayout(1),
          modelLayout: set.pipelines.single.pipeline.getBindGroupLayout(2),
          vertexBuffers: [{ arrayStride: 64, attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' },
            { shaderLocation: 4, offset: 48, format: 'float32x4' },
          ] }],
        },
        materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
      });
      sets.push(gatedSet);
      const gated = gatedSet.selectFrame({
        modes: modes(), sceneUniformBuffer: frameSceneBuffer(set, device, allBuffers),
        diffuseShUniformBuffer: makeBuffer(device, allBuffers, 160, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      });
      if (gated.lightingMode !== 'fallback' || !/not OPAQUE/.test(gated.reason ?? '')) {
        throw new Error(alphaMode + ' scene did not fail closed to fallback: ' + (gated.reason ?? gated.lightingMode));
      }
      const selected = gated.selectDrawItem({
        material: { alphaMode: 'OPAQUE', doubleSided: false }, mirrored: false,
      }, fallbackObject);
      if (selected.lightingMode !== 'fallback' || selected.pipeline !== fallbackObject.pipeline) {
        throw new Error(alphaMode + ' fallback did not preserve caller pipeline/group');
      }
    }
    if (uncaptured) throw new Error('uncaptured GPU error: ' + uncaptured);

    result.textContent = 'PASS candidate · GPU has not been run by this fixture author.\n' +
      rows.map((row) => row.label + ': rgb [' + row.color.map((v) => v.toFixed(3)).join(', ') + ']').join('\n') +
      '\nMASK and BLEND scene materials selected the supplied fallback pipeline/group. The sample is static, OPAQUE-only for direct draws, and exercises no viewer integration, shadow path, performance, or full extension support.';
    swatches.replaceChildren(...rows.map((row) => {
      const item = document.createElement('div');
      item.className = 'swatch';
      item.style.backgroundColor = 'rgb(' + row.color.map((value) => Math.round(value*255)).join(',') + ')';
      item.textContent = row.label;
      return item;
    }));
    device.removeEventListener('uncapturederror', onError);
  } finally {
    if (scopeOpen) { try { await device.popErrorScope(); } catch { /* cleanup */ } }
    for (const set of sets.reverse()) await set.dispose();
    for (const buffer of allBuffers) { try { buffer.destroy(); } catch { /* device may be lost */ } }
    for (const texture of allTextures) { try { texture.destroy(); } catch { /* device may be lost */ } }
    target?.destroy();
    readback?.destroy();
    device.removeEventListener('uncapturederror', onError);
    device.destroy();
  }
}
function makeBuffer(device: GPUDevice, track: GPUBuffer[], size: number, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ size: Math.max(size, 4), usage });
  track.push(buffer);
  return buffer;
}
function makeTexture(device: GPUDevice, track: GPUTexture[], label: string, pixel: number[]): GPUTexture {
  const texture = device.createTexture({ label, size: { width: 1, height: 1 }, format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  track.push(texture);
  device.queue.writeTexture({ texture }, new Uint8Array(pixel), { bytesPerRow: 4 }, { width: 1, height: 1 });
  return texture;
}
function frameSceneBuffer(
  set: Awaited<ReturnType<typeof createTerraPunctualLightPipelineVariantSet>>,
  device: GPUDevice,
  track: GPUBuffer[],
): GPUBuffer {
  const frame = set.sceneController;
  if (!frame.lightBuffer) throw new Error('fallback check scene controller has no light buffer');
  return makeBuffer(device, track, 112, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
}
void run().catch((error) => {
  result.textContent = 'FAIL · ' + (error instanceof Error ? error.stack ?? error.message : String(error));
  result.style.color = '#ff9a9a';
});
