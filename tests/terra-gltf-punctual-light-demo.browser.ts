import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import { createTerraGltfPunctualPbrRendererPipeline } from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';

const output = document.querySelector<HTMLPreElement>('#result')!;
const extent = 32;
const rowPitch = 256;

function gpuBytes(view: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(new ArrayBuffer(view.byteLength));
  copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  return copy;
}
function assertNear(actual: number, expected: number, tolerance: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(`${label}: GPU ${actual}, CPU ${expected} ± ${tolerance}`);
  }
}
function assertChanged(a: readonly number[], b: readonly number[], label: string): void {
  const delta = Math.max(...a.map((value, index) => Math.abs(value - b[index]!)));
  if (!(delta > 0.01)) throw new Error(`${label}: expected a visible lighting change, max RGB delta was ${delta}`);
}
function worldMatricesFor(document: Record<string, unknown>): Array<Float32Array | undefined> {
  const scene = importGltfScene(document);
  const nodes = document.nodes as unknown[];
  return Array.from({ length: nodes.length }, (_, index) => scene.getNode(index)?.worldMatrix);
}
function matrix4(values: readonly number[]): Float32Array {
  const result = new Float32Array(16);
  result.set(values);
  return result;
}
function makeVertexLayout(): GPUVertexBufferLayout[] {
  return [{
    arrayStride: 64,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
      { shaderLocation: 4, offset: 48, format: 'float32x4' },
    ],
  }];
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  let uncaptured = '';
  const onError = (event: Event): void => {
    uncaptured = (event as GPUUncapturedErrorEvent).error.message;
  };
  device.addEventListener('uncapturederror', onError);
  void device.lost.then((info) => {
    if (info.reason !== 'destroyed') uncaptured = `device lost: ${info.message}`;
  });

  let lightBuffer: Awaited<ReturnType<typeof createGltfPunctualLightGpuBuffer>> | undefined;
  let vertexBuffer: GPUBuffer | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let sceneUniform: GPUBuffer | undefined;
  let diffuseShUniform: GPUBuffer | undefined;
  let materialUniform: GPUBuffer | undefined;
  let modelUniform: GPUBuffer | undefined;
  let target: GPUTexture | undefined;
  let readback: GPUBuffer | undefined;
  const textures: GPUTexture[] = [];
  const standaloneBuffers: GPUBuffer[] = [];
  try {
    const glb = buildTerraPunctualLightDemoGlb();
    const parsed = parseGLB(glb);
    const imported = parseStaticSceneGLB(glb);
    const document = parsed.json as unknown as Record<string, unknown>;
    if (imported.primitives.length !== 1 || imported.scene.meshInstances.length !== 1) {
      throw new Error('Expected one imported static primitive and one mesh instance');
    }
    const primitive = imported.primitives[0]!;
    const meshInstance = imported.scene.meshInstances[0]!;
    const packed = createInterleavedGeometry(primitive);
    const rootWorld = meshInstance.node.worldMatrix;
    const baseWorldMatrices = worldMatricesFor(document);
    const baseLights = adaptGltfPunctualLights(document, baseWorldMatrices);
    if (baseLights.length !== 3) throw new Error(`Expected 3 imported lights, received ${baseLights.length}`);

    // Render one indexed floor triangle from the imported GLB. Its projected centroid
    // lands exactly at pixel (16,16), giving the CPU reference the same surface point.
    const firstTriangle = [primitive.indices[0]!, primitive.indices[1]!, primitive.indices[2]!];
    const localPoint: [number, number, number] = [0, 0, 0];
    const localNormal: [number, number, number] = [0, 0, 0];
    for (const vertex of firstTriangle) {
      const offset = vertex * 3;
      for (let axis = 0; axis < 3; axis += 1) localPoint[axis]! += primitive.positions[offset + axis]! / 3;
      for (let axis = 0; axis < 3; axis += 1) localNormal[axis]! += primitive.normals![offset + axis]! / 3;
    }
    const point: [number, number, number] = [
      rootWorld[0]! * localPoint[0] + rootWorld[4]! * localPoint[1] + rootWorld[8]! * localPoint[2] + rootWorld[12]!,
      rootWorld[1]! * localPoint[0] + rootWorld[5]! * localPoint[1] + rootWorld[9]! * localPoint[2] + rootWorld[13]!,
      rootWorld[2]! * localPoint[0] + rootWorld[6]! * localPoint[1] + rootWorld[10]! * localPoint[2] + rootWorld[14]!,
    ];
    const normal: [number, number, number] = [
      localNormal[0] / Math.hypot(...localNormal),
      localNormal[1] / Math.hypot(...localNormal),
      localNormal[2] / Math.hypot(...localNormal),
    ];
    const camera: [number, number, number] = [point[0], point[1] + 6, point[2] + 2];
    const cameraDirection = [camera[0] - point[0], camera[1] - point[1], camera[2] - point[2]];
    const cameraLength = Math.hypot(...cameraDirection);
    const viewDirection: [number, number, number] = [
      cameraDirection[0]! / cameraLength, cameraDirection[1]! / cameraLength, cameraDirection[2]! / cameraLength,
    ];

    const scaleX = 0.08;
    const scaleZ = 0.08;
    const centerNdcX = 2 * (16.5 / extent) - 1;
    const centerNdcY = 1 - 2 * (16.5 / extent);
    const viewProjection = matrix4([
      scaleX,0,0,0, 0,0,0,0, 0,scaleZ,0,0,
      centerNdcX - scaleX * point[0], centerNdcY - scaleZ * point[2], 0.5, 1,
    ]);

    const sceneLayout = device.createBindGroupLayout({ label: 'punctual demo material layout', entries: [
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
    ] });
    const modelLayout = device.createBindGroupLayout({ label: 'punctual demo model layout', entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 144 } },
    ] });
    const renderer = await createTerraGltfPunctualPbrRendererPipeline(device, {
      format: 'rgba8unorm',
      materialLayout: sceneLayout,
      modelLayout,
      vertexBuffers: makeVertexLayout(),
      alphaMode: 'OPAQUE',
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      label: 'generated GLB imported multi-light PBR fixture',
    });
    const actualMaterialLayout = renderer.pipeline.getBindGroupLayout(1);
    const actualModelLayout = renderer.pipeline.getBindGroupLayout(2);

    const makeTexture = (label: string, pixel: Uint8Array): GPUTexture => {
      const texture = device.createTexture({
        label, size: { width: 1, height: 1 }, format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      textures.push(texture);
      device.queue.writeTexture({ texture }, pixel, { bytesPerRow: 4, rowsPerImage: 1 }, { width: 1, height: 1 });
      return texture;
    };
    const white = makeTexture('neutral white material texture', new Uint8Array([255,255,255,255]));
    const black = makeTexture('neutral black emissive texture', new Uint8Array([0,0,0,255]));
    const flatNormal = makeTexture('flat normal texture', new Uint8Array([128,128,255,255]));
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const material = imported.materials[primitive.materialIndex ?? 0]!;
    const materialData = new Float32Array(40);
    materialData.set([material.baseColorFactor[0]!, material.baseColorFactor[1]!, material.baseColorFactor[2]!, material.baseColorFactor[3]!], 0);
    materialData.set([material.emissiveFactor[0]!, material.emissiveFactor[1]!, material.emissiveFactor[2]!, 1], 4);
    materialData.set([material.metallicFactor, material.roughnessFactor, material.doubleSided ? 1 : 0, 1], 8);
    materialData.set([0, material.alphaCutoff, 0, 0], 12);
    materialData.set([1,0,0,0], 16);
    materialData.set([0,1,0,0], 20);
    materialData.set([1,0,0,0,0,1,0,0,1,0,0,0,0,1,0,0], 24);

    sceneUniform = device.createBuffer({ label: 'demo scene uniforms', size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    diffuseShUniform = device.createBuffer({ label: 'disabled demo SH uniforms', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    materialUniform = device.createBuffer({ label: 'imported material uniforms', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    modelUniform = device.createBuffer({ label: 'imported instance model uniforms', size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    standaloneBuffers.push(sceneUniform, diffuseShUniform, materialUniform, modelUniform);
    const sceneData = new Float32Array(28);
    sceneData.set(viewProjection, 0);
    sceneData.set(camera, 16);
    sceneData.set([0,0,0,0], 20);
    sceneData.set([0,0,0,0], 24);
    device.queue.writeBuffer(sceneUniform, 0, gpuBytes(sceneData));
    device.queue.writeBuffer(diffuseShUniform, 0, new Uint8Array(new ArrayBuffer(160)));
    device.queue.writeBuffer(materialUniform, 0, gpuBytes(materialData));

    const modelData = new Float32Array(36);
    modelData.set(rootWorld, 0);
    modelData.set([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], 16);
    modelData.set([1,0,0,0], 32);
    device.queue.writeBuffer(modelUniform, 0, gpuBytes(modelData));

    const materialGroup = device.createBindGroup({ label: 'imported neutral material group', layout: actualMaterialLayout, entries: [
      { binding: 0, resource: { buffer: materialUniform } },
      { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
      { binding: 3, resource: white.createView() }, { binding: 4, resource: sampler },
      { binding: 5, resource: black.createView() }, { binding: 6, resource: sampler },
      { binding: 7, resource: flatNormal.createView() }, { binding: 8, resource: sampler },
      { binding: 9, resource: white.createView() }, { binding: 10, resource: sampler },
    ] });
    const modelGroup = device.createBindGroup({ label: 'imported scene instance model group', layout: actualModelLayout, entries: [
      { binding: 0, resource: { buffer: modelUniform } },
    ] });

    vertexBuffer = device.createBuffer({
      label: 'generated GLB interleaved static vertices',
      size: packed.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    indexBuffer = device.createBuffer({
      label: 'generated GLB static indices',
      size: packed.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vertexBuffer, 0, gpuBytes(packed.vertices));
    device.queue.writeBuffer(indexBuffer, 0, gpuBytes(packed.indices));

    target = device.createTexture({
      label: 'multi-light control-point raster target',
      size: { width: extent, height: extent }, format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    readback = device.createBuffer({
      label: 'multi-light point pixel readback', size: rowPitch * extent,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    lightBuffer = await createGltfPunctualLightGpuBuffer(device, document, baseWorldMatrices, { capacity: 3 });
    const selection = renderer.selectSceneBinding({
      sceneUniformBuffer: sceneUniform,
      diffuseShUniformBuffer: diffuseShUniform,
      lights: lightBuffer,
    });
    if (selection.lightingMode !== 'punctual-direct') throw new Error(`expected direct punctual pipeline, got ${selection.lightingMode}`);

    async function renderSample(lights: ReturnType<typeof adaptGltfPunctualLights>, label: string): Promise<[number,number,number]> {
      const encoder = device.createCommandEncoder({ label: `${label} render encoder` });
      const pass = encoder.beginRenderPass({ colorAttachments: [{
        view: target!.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }] });
      pass.setPipeline(selection.pipeline);
      pass.setBindGroup(0, selection.sceneBindGroup);
      pass.setBindGroup(1, materialGroup);
      pass.setBindGroup(2, modelGroup);
      pass.setVertexBuffer(0, vertexBuffer!);
      pass.setIndexBuffer(indexBuffer!, 'uint32');
      pass.drawIndexed(6, 1, 0, 0, 0);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target! },
        { buffer: readback!, bytesPerRow: rowPitch, rowsPerImage: extent },
        { width: extent, height: extent },
      );
      device.queue.submit([encoder.finish()]);
      await readback!.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(readback!.getMappedRange().slice(0));
      readback!.unmap();
      const offset = 16 * rowPitch + 16 * 4;
      const rgb: [number,number,number] = [bytes[offset]! / 255, bytes[offset + 1]! / 255, bytes[offset + 2]! / 255];

      const expectedLinear = evaluateGltfPunctualPbrDirectSum(
        lights, point, normal, viewDirection,
        { baseColor: [material.baseColorFactor[0]!, material.baseColorFactor[1]!, material.baseColorFactor[2]!],
          metallic: material.metallicFactor, roughness: material.roughnessFactor },
      );
      const expected = expectedLinear.map((value) => Math.max(0, Math.min(1, value)));
      for (let channel = 0; channel < 3; channel += 1) assertNear(rgb[channel]!, expected[channel]!, 0.025, `${label} control RGB[${channel}]`);
      return rgb;
    }

    const samples: Array<{ label: string; rgb: [number,number,number] }> = [];
    samples.push({ label: 'all three imported lights', rgb: await renderSample(baseLights, 'baseline') });

    const pointMovedDocument = structuredClone(document);
    const pointMovedNodes = pointMovedDocument.nodes as Array<Record<string, unknown>>;
    pointMovedNodes[3]!.translation = [0, 2, 2];
    const pointMovedMatrices = worldMatricesFor(pointMovedDocument);
    lightBuffer.update(pointMovedDocument, pointMovedMatrices);
    const movedPointLights = adaptGltfPunctualLights(pointMovedDocument, pointMovedMatrices);
    samples.push({ label: 'point source moved 2 m toward sample', rgb: await renderSample(movedPointLights, 'point moved') });

    const spotMovedDocument = structuredClone(document);
    const spotMovedNodes = spotMovedDocument.nodes as Array<Record<string, unknown>>;
    spotMovedNodes[4]!.translation = [1, 3, 2];
    const spotMovedMatrices = worldMatricesFor(spotMovedDocument);
    lightBuffer.update(spotMovedDocument, spotMovedMatrices);
    const movedSpotLights = adaptGltfPunctualLights(spotMovedDocument, spotMovedMatrices);
    samples.push({ label: 'spot source moved outside sample cone', rgb: await renderSample(movedSpotLights, 'spot moved') });

    assertChanged(samples[0]!.rgb, samples[1]!.rgb, 'moving point light');
    assertChanged(samples[1]!.rgb, samples[2]!.rgb, 'moving spot light');
    if (uncaptured) throw new Error(`uncaptured GPU error: ${uncaptured}`);
    output.textContent = [
      'PASS · generated GLB → static scene import + transformed punctual lights → GPU light buffer → existing PBR renderer pipeline.',
      ...samples.map((sample) => `${sample.label}: [${sample.rgb.map((value) => value.toFixed(4)).join(', ')}]`),
      'Each GPU control pixel was compared with evaluateGltfPunctualPbrDirectSum after the corresponding light-node world-transform change.',
      'Standalone static direct-light fixture; it does not exercise viewer pipeline gates, shadows, IBL, or performance.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    vertexBuffer?.destroy();
    indexBuffer?.destroy();
    for (const buffer of standaloneBuffers) buffer.destroy();
    readback?.destroy();
    target?.destroy();
    for (const texture of textures) texture.destroy();
    await lightBuffer?.dispose();
    device.destroy();
  }
}
void run().catch((error) => {
  output.textContent = `FAIL · ${error instanceof Error ? error.stack ?? error.message : String(error)}`;
  output.style.color = '#ff9a9a';
});
