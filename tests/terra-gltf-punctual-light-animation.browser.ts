import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { buildTerraPunctualLightAnimatedDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createTerraGltfPunctualPbrRendererPipeline } from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';
import { evaluateGltfPunctualPbrDirectSum } from '../src/terra/gltf/lighting/gltf-punctual-pbr.ts';
import { createTerraPunctualLightSceneController } from '../src/terra/gltf/lighting/gltf-punctual-light-scene-controller.ts';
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
  if (!(delta > 0.01)) throw new Error(`${label}: expected visible RGB change, max delta was ${delta}`);
}
function assertEqualRgb(a: readonly number[], b: readonly number[], label: string): void {
  for (let channel = 0; channel < 3; channel += 1) {
    if (a[channel] !== b[channel]) throw new Error(`${label} channel ${channel}: ${a[channel]} != ${b[channel]}`);
  }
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
  const onError = (event: Event): void => { uncaptured = (event as GPUUncapturedErrorEvent).error.message; };
  device.addEventListener('uncapturederror', onError);
  void device.lost.then((info) => {
    if (info.reason !== 'destroyed') uncaptured = `device lost: ${info.message}`;
  });

  const ownedTextures: GPUTexture[] = [];
  const ownedBuffers: GPUBuffer[] = [];
  let target: GPUTexture | undefined;
  let readback: GPUBuffer | undefined;
  let controller: Awaited<ReturnType<typeof createTerraPunctualLightSceneController>> | undefined;
  try {
    const glb = buildTerraPunctualLightAnimatedDemoGlb();
    const parsed = parseGLB(glb);
    const document = parsed.json as unknown as Record<string, unknown>;
    controller = await createTerraPunctualLightSceneController(device, glb);
    if (controller.status !== 'direct-ready' || !controller.importedScene) {
      throw new Error(`scene-light controller setup fallback: ${controller.reason ?? 'unknown reason'}`);
    }
    const imported = controller.importedScene;
    const primitive = imported.primitives[0]!;
    const meshNode = imported.scene.getNode(imported.scene.meshInstances[0]!.nodeIndex)!;
    const meshWorld = meshNode.worldMatrix;
    const packed = createInterleavedGeometry(primitive);
    const animation = imported.animations[0];
    if (!animation || animation.duration !== 1) throw new Error('expected the generated one-second light-node animation');

    const firstTriangle = [primitive.indices[0]!, primitive.indices[1]!, primitive.indices[2]!];
    const localPoint: [number, number, number] = [0,0,0];
    const localNormal: [number, number, number] = [0,0,0];
    for (const vertex of firstTriangle) {
      const offset = vertex * 3;
      for (let axis = 0; axis < 3; axis += 1) {
        localPoint[axis]! += primitive.positions[offset + axis]! / 3;
        localNormal[axis]! += primitive.normals![offset + axis]! / 3;
      }
    }
    const point: [number,number,number] = [
      meshWorld[0]! * localPoint[0] + meshWorld[4]! * localPoint[1] + meshWorld[8]! * localPoint[2] + meshWorld[12]!,
      meshWorld[1]! * localPoint[0] + meshWorld[5]! * localPoint[1] + meshWorld[9]! * localPoint[2] + meshWorld[13]!,
      meshWorld[2]! * localPoint[0] + meshWorld[6]! * localPoint[1] + meshWorld[10]! * localPoint[2] + meshWorld[14]!,
    ];
    const normalLength = Math.hypot(...localNormal);
    const normal: [number,number,number] = [localNormal[0] / normalLength, localNormal[1] / normalLength, localNormal[2] / normalLength];
    const camera: [number,number,number] = [point[0],point[1] + 6,point[2] + 2];
    const cameraDirection = [camera[0] - point[0],camera[1] - point[1],camera[2] - point[2]];
    const cameraLength = Math.hypot(...cameraDirection);
    const viewDirection: [number,number,number] = [
      cameraDirection[0]! / cameraLength,cameraDirection[1]! / cameraLength,cameraDirection[2]! / cameraLength,
    ];
    const scale = 0.08;
    const centerX = 2 * (16.5 / extent) - 1;
    const centerY = 1 - 2 * (16.5 / extent);
    const viewProjection = new Float32Array([
      scale,0,0,0, 0,0,0,0, 0,scale,0,0,
      centerX - scale * point[0], centerY - scale * point[2], 0.5, 1,
    ]);

    const sceneLayout = device.createBindGroupLayout({ label: 'animated punctual fixture material layout', entries: [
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
    const modelLayout = device.createBindGroupLayout({ label: 'animated punctual fixture model layout', entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 144 } },
    ] });
    const renderer = await createTerraGltfPunctualPbrRendererPipeline(device, {
      format: 'rgba8unorm',
      materialLayout: sceneLayout,
      modelLayout,
      vertexBuffers: makeVertexLayout(),
      alphaMode: 'OPAQUE',
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      label: 'animated glTF punctual scene PBR fixture',
    });
    const materialLayout = renderer.pipeline.getBindGroupLayout(1);
    const actualModelLayout = renderer.pipeline.getBindGroupLayout(2);

    const makeTexture = (label: string, rgba: readonly [number,number,number,number]): GPUTexture => {
      const texture = device.createTexture({
        label, size: { width: 1, height: 1 }, format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      ownedTextures.push(texture);
      device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, { width: 1, height: 1 });
      return texture;
    };
    const white = makeTexture('white material texture', [255,255,255,255]);
    const black = makeTexture('black emissive texture', [0,0,0,255]);
    const normalTexture = makeTexture('flat normal texture', [128,128,255,255]);
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const material = imported.materials[primitive.materialIndex ?? 0]!;
    const materialData = new Float32Array(40);
    materialData.set([...material.baseColorFactor], 0);
    materialData.set([material.emissiveFactor[0]!,material.emissiveFactor[1]!,material.emissiveFactor[2]!,1], 4);
    materialData.set([material.metallicFactor,material.roughnessFactor,material.doubleSided ? 1 : 0,1], 8);
    materialData.set([0,material.alphaCutoff,0,0], 12);
    materialData.set([1,0,0,0], 16);
    materialData.set([0,1,0,0], 20);
    materialData.set([1,0,0,0,0,1,0,0,1,0,0,0,0,1,0,0], 24);

    const sceneUniform = device.createBuffer({ label: 'animated scene uniform', size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shUniform = device.createBuffer({ label: 'disabled SH uniform', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const materialUniform = device.createBuffer({ label: 'imported material uniform', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const modelUniform = device.createBuffer({ label: 'static mesh instance model uniform', size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    ownedBuffers.push(sceneUniform,shUniform,materialUniform,modelUniform);
    const sceneData = new Float32Array(28);
    sceneData.set(viewProjection, 0);
    sceneData.set(camera, 16);
    sceneData.set([0,0,0,0], 20);
    sceneData.set([0,0,0,0], 24);
    device.queue.writeBuffer(sceneUniform, 0, gpuBytes(sceneData));
    device.queue.writeBuffer(shUniform, 0, new Uint8Array(new ArrayBuffer(160)));
    device.queue.writeBuffer(materialUniform, 0, gpuBytes(materialData));

    const modelData = new Float32Array(36);
    modelData.set(meshWorld, 0);
    modelData.set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1], 16);
    modelData.set([1,0,0,0], 32);
    device.queue.writeBuffer(modelUniform, 0, gpuBytes(modelData));
    const materialGroup = device.createBindGroup({ layout: materialLayout, entries: [
      { binding: 0, resource: { buffer: materialUniform } },
      { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
      { binding: 3, resource: white.createView() }, { binding: 4, resource: sampler },
      { binding: 5, resource: black.createView() }, { binding: 6, resource: sampler },
      { binding: 7, resource: normalTexture.createView() }, { binding: 8, resource: sampler },
      { binding: 9, resource: white.createView() }, { binding: 10, resource: sampler },
    ] });
    const modelGroup = device.createBindGroup({ layout: actualModelLayout, entries: [{ binding: 0, resource: { buffer: modelUniform } }] });

    const vertexBuffer = device.createBuffer({
      label: 'animated fixture imported vertices', size: packed.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = device.createBuffer({
      label: 'animated fixture imported indices', size: packed.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(vertexBuffer,indexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, gpuBytes(packed.vertices));
    device.queue.writeBuffer(indexBuffer, 0, gpuBytes(packed.indices));
    target = device.createTexture({
      label: 'animated multi-light control point', size: { width: extent, height: extent },
      format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    readback = device.createBuffer({
      label: 'animated control pixel readback', size: rowPitch * extent,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    async function renderFrame(label: string): Promise<[number,number,number]> {
      const frame = controller!.updateFrame();
      if (frame.mode !== 'punctual-direct' || !frame.lights) {
        throw new Error(`${label} controller fallback: ${frame.reason ?? 'missing light buffer'}`);
      }
      const matrices = Array.from({ length: (document.nodes as unknown[]).length }, (_, index) =>
        imported.scene.getNode(index)?.worldMatrix,
      );
      const cpuLights = adaptGltfPunctualLights(document, matrices);
      const selection = renderer.selectSceneBinding({
        sceneUniformBuffer: sceneUniform,
        diffuseShUniformBuffer: shUniform,
        lights: frame.lights,
      });
      if (selection.lightingMode !== 'punctual-direct') throw new Error(`${label} renderer mode ${selection.lightingMode}`);

      const encoder = device.createCommandEncoder({ label: `${label} animated light render` });
      const pass = encoder.beginRenderPass({ colorAttachments: [{
        view: target!.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store',
      }] });
      pass.setPipeline(selection.pipeline);
      pass.setBindGroup(0, selection.sceneBindGroup);
      pass.setBindGroup(1, materialGroup);
      pass.setBindGroup(2, modelGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.setIndexBuffer(indexBuffer, 'uint32');
      pass.drawIndexed(6, 1, 0, 0, 0);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target! }, { buffer: readback!, bytesPerRow: rowPitch, rowsPerImage: extent },
        { width: extent, height: extent },
      );
      device.queue.submit([encoder.finish()]);
      await readback!.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(readback!.getMappedRange().slice(0));
      readback!.unmap();
      const offset = 16 * rowPitch + 16 * 4;
      const gpu: [number,number,number] = [mapped[offset]! / 255, mapped[offset + 1]! / 255, mapped[offset + 2]! / 255];
      const cpuLinear = evaluateGltfPunctualPbrDirectSum(cpuLights,point,normal,viewDirection,{
        baseColor:[material.baseColorFactor[0]!,material.baseColorFactor[1]!,material.baseColorFactor[2]!],
        metallic:material.metallicFactor,
        roughness:material.roughnessFactor,
      });
      const cpu = cpuLinear.map((value) => Math.max(0,Math.min(1,value)));
      for (let channel = 0; channel < 3; channel += 1) assertNear(gpu[channel]!,cpu[channel]!,0.025,`${label} RGB[${channel}]`);
      return gpu;
    }

    const samples: Array<{ label: string; rgb: [number,number,number]; uploads: number }> = [];
    animation.update(0);
    const firstFrame = controller.updateFrame();
    if (firstFrame.mode !== 'punctual-direct' || firstFrame.uploaded) throw new Error('initial animation pose should reuse controller creation upload');
    samples.push({ label: 't=0', rgb: await renderFrame('t=0'), uploads: controller.uploadCount });

    animation.update(1);
    const movedFrame = controller.updateFrame();
    if (movedFrame.mode !== 'punctual-direct' || !movedFrame.uploaded) throw new Error('t=1 light pose should upload changed world transforms');
    samples.push({ label: 't=1 moved lights', rgb: await renderFrame('t=1'), uploads: controller.uploadCount });
    assertChanged(samples[0]!.rgb,samples[1]!.rgb,'animated light motion');

    animation.update(1);
    const repeated = controller.updateFrame();
    if (repeated.mode !== 'punctual-direct' || repeated.uploaded) throw new Error('unchanged t=1 pose must skip buffer upload');
    const repeatPixel = await renderFrame('t=1 unchanged');
    assertEqualRgb(samples[1]!.rgb,repeatPixel,'unchanged pose rerender');
    if (controller.uploadCount !== samples[1]!.uploads) throw new Error('unchanged pose increased uploadCount');

    const gated = controller.updateFrame({ directLightingEligible: false, fallbackReason: 'shadow mode gate' });
    if (gated.mode !== 'fallback' || gated.lights !== undefined) throw new Error('unsupported mode must hide the direct light buffer');
    const recovered = controller.updateFrame({ directLightingEligible: true });
    if (recovered.mode !== 'punctual-direct' || recovered.uploaded) throw new Error('return from direct-light gate should recover without a redundant upload');
    const recoveredPixel = await renderFrame('t=1 after direct-mode recovery');
    assertEqualRgb(samples[1]!.rgb,recoveredPixel,'recovered pose pixel');

    animation.update(0.5);
    const middleFrame = controller.updateFrame();
    if (middleFrame.mode !== 'punctual-direct' || !middleFrame.uploaded) throw new Error('t=0.5 should upload interpolated node transforms');
    samples.push({ label: 't=0.5', rgb: await renderFrame('t=0.5'), uploads: controller.uploadCount });
    if (uncaptured) throw new Error(`uncaptured GPU error: ${uncaptured}`);

    output.textContent = [
      'PASS · animated GLB → selected-scene controller → imported light GPU buffer → renderer PBR pipeline.',
      ...samples.map((sample) => `${sample.label}: RGB [${sample.rgb.map((value) => value.toFixed(4)).join(', ')}], uploads=${sample.uploads}`),
      `Unchanged t=1 frame kept uploadCount at ${samples[1]!.uploads}; fallback/recovery reused that same pose without another light upload.`,
      'GPU control pixels match the CPU oracle; static geometry only, no viewer integration or performance claim.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    for (const buffer of ownedBuffers) buffer.destroy();
    readback?.destroy();
    target?.destroy();
    for (const texture of ownedTextures) texture.destroy();
    await controller?.dispose();
    device.destroy();
  }
}
void run().catch((error) => {
  output.textContent = `FAIL · ${error instanceof Error ? error.stack ?? error.message : String(error)}`;
  output.style.color = '#ff9a9a';
});
