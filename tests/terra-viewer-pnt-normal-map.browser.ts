import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createGltfGpuSkinningPntInstance, skinPntAttributesCpu } from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { prepareViewerSkinnedPntNormalMapPrimitive } from '../src/terra/viewer/animation/viewer-skinning-pnt-normal-map-adapter.ts';
import { buildPntAnimatedNormalMapGlbSample } from './support/terra/fixtures/viewer-skinning-pnt-normal-map-animation-fixture.ts';
import { createViewerSkinnedPntNormalMapVertexBufferLayouts } from '../src/terra/viewer/animation/viewer-skinning-pnt-normal-map-plan.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';

const statusElement = document.querySelector<HTMLElement>('#status');
const detailsElement = document.querySelector<HTMLElement>('#details');
if (!statusElement || !detailsElement) throw new Error('Missing browser test status elements');

const WIDTH = 32;
const HEIGHT = 32;
const BYTES_PER_ROW = 256;
const OUTPUT_BYTES = BYTES_PER_ROW * HEIGHT;
const BUFFER = GPUBufferUsage;
const TEXTURE = GPUTextureUsage;

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function report(message: string): void {
  detailsElement!.textContent += message + '\n';
}
function makeBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: number): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, data.byteLength), usage, mappedAtCreation: true });
  try {
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* preserve setup error */ }
    try { buffer.destroy(); } catch { /* preserve setup error */ }
    throw error;
  }
}
function makeSolidTexture(device: GPUDevice, rgba: readonly [number, number, number, number]): {
  texture: GPUTexture; view: GPUTextureView; sampler: GPUSampler;
} {
  const texture = device.createTexture({
    label: 'PNT viewer fixture fallback texture',
    size: { width: 1, height: 1 },
    format: 'rgba8unorm',
    usage: TEXTURE.TEXTURE_BINDING | TEXTURE.COPY_DST,
  });
  device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4 }, { width: 1, height: 1 });
  return {
    texture,
    view: texture.createView(),
    sampler: device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' }),
  };
}
function writeMaterial(normalScale: number): Float32Array {
  const values = new Float32Array(40);
  values.set([1, 1, 1, 1], 0);
  values.set([0, 0, 0, 1], 4);
  values.set([0, 0.8, 0, normalScale], 8);
  values.set([0, 0.5, 1, 0], 12);
  values.set([1, 0, 0, 0], 16);
  values.set([0, 1, 0, 0], 20);
  values.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);
  return values;
}

async function run(): Promise<void> {
  statusElement!.textContent = 'Running production viewer PNT + normal-map GPU check…';
  const adapter = await navigator.gpu?.requestAdapter();
  assert(adapter !== null && adapter !== undefined, 'WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  let resolution: Awaited<ReturnType<ReturnType<typeof parseSkinnedSceneGLB>['resolveTextureImages']>> | undefined;
  let pnt: Awaited<ReturnType<typeof createGltfGpuSkinningPntInstance>> | undefined;
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let uploadedNormal: ReturnType<typeof uploadImageBitmap> | undefined;
  try {
    const parsed = parseSkinnedSceneGLB(buildPntAnimatedNormalMapGlbSample());
    const meshInstance = parsed.meshInstances[0]!;
    const sourcePrimitive = meshInstance.primitives[0]!;
    const prepared = prepareViewerSkinnedPntNormalMapPrimitive(sourcePrimitive, meshInstance.skin.joints.length);
    const pose = createViewerSkinPose(meshInstance.skin, meshInstance.node);
    const clip = parsed.animations[0];
    assert(clip !== undefined, 'Animated PNT GLB did not import a clip');
    resolution = await parsed.resolveTextureImages();
    assert(resolution.textures.length === 1, 'Expected exactly one embedded normal texture');
    uploadedNormal = uploadImageBitmap(device, resolution.textures[0]!.image, { colorSpace: 'linear' });

    const flatNormal = makeSolidTexture(device, [128, 128, 255, 255]);
    const white = makeSolidTexture(device, [255, 255, 255, 255]);
    textures.push(flatNormal.texture, white.texture);
    resolution.dispose();
    resolution = undefined;

    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112,
      diffuseShUniformBytes: 160,
      shadowUniformBytes: 64,
      materialUniformBytes: 160,
      modelUniformBytes: 144,
    });
    const sceneData = new Float32Array(28);
    sceneData[0] = 1; sceneData[5] = 1; sceneData[10] = 1; sceneData[15] = 1;
    sceneData.set([0.6, 0, 2, 0], 16);
    sceneData.set([2, 0, 1, 8], 20);
    sceneData.set([8, 8, 8, 0], 24);
    const sceneBuffer = makeBuffer(device, 'viewer PNT fixture scene uniforms', sceneData, BUFFER.UNIFORM);
    buffers.push(sceneBuffer);
    const shBuffer = makeBuffer(device, 'viewer PNT fixture disabled diffuse SH', new Float32Array(40), BUFFER.UNIFORM);
    buffers.push(shBuffer);
    const shadowBuffer = makeBuffer(device, 'viewer PNT fixture unused shadow uniform', new Float32Array(16), BUFFER.UNIFORM);
    buffers.push(shadowBuffer);
    const sceneGroup = device.createBindGroup({
      layout: layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: shBuffer } },
        { binding: 2, resource: { buffer: shadowBuffer } },
      ],
    });

    const materialData = writeMaterial(0.65);
    const materialBuffer = makeBuffer(device, 'viewer PNT fixture material uniforms', materialData, BUFFER.UNIFORM | BUFFER.COPY_DST);
    buffers.push(materialBuffer);
    const makeMaterialGroup = (normal: { view: GPUTextureView; sampler: GPUSampler }): GPUBindGroup =>
      device.createBindGroup({
        layout: layouts.material,
        entries: [
          { binding: 0, resource: { buffer: materialBuffer } },
          { binding: 1, resource: white.view }, { binding: 2, resource: white.sampler },
          { binding: 3, resource: white.view }, { binding: 4, resource: white.sampler },
          { binding: 5, resource: white.view }, { binding: 6, resource: white.sampler },
          { binding: 7, resource: normal.view }, { binding: 8, resource: normal.sampler },
          { binding: 9, resource: white.view }, { binding: 10, resource: white.sampler },
        ],
      });
    const flatMaterialGroup = makeMaterialGroup(flatNormal);
    const mappedMaterialGroup = makeMaterialGroup({ view: uploadedNormal.view, sampler: uploadedNormal.sampler });

    const modelData = new Float32Array(36);
    modelData[0] = 2; modelData[5] = 2; modelData[10] = 1; modelData[15] = 1;
    modelData[16] = 0.5; modelData[21] = 0.5; modelData[26] = 1; modelData[31] = 1;
    modelData[32] = 1;
    const modelBuffer = makeBuffer(device, 'viewer PNT fixture model uniforms', modelData, BUFFER.UNIFORM);
    buffers.push(modelBuffer);
    const modelGroup = device.createBindGroup({
      layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    const module = device.createShaderModule({ label: 'production Terra viewer PBR shader', code: terraViewerShader });
    const compilation = await module.getCompilationInfo();
    const compileErrors = compilation.messages.filter((message) => message.type === 'error');
    assert(compileErrors.length === 0, 'Production viewer WGSL compile failed: ' + compileErrors.map((error) => error.message).join('; '));
    const pipeline = await device.createRenderPipelineAsync({
      label: 'production viewer PNT normal-map fixture pipeline',
      layout: layouts.directPipeline,
      vertex: { module, entryPoint: 'vertexMain', buffers: createViewerSkinnedPntNormalMapVertexBufferLayouts() },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
    });

    const geometryData = createInterleavedGeometry(prepared.geometry);
    const vertexBuffer = makeBuffer(device, 'viewer PNT fixture source UV/color stream', geometryData.vertices, BUFFER.VERTEX);
    const indexBuffer = makeBuffer(device, 'viewer PNT fixture indices', geometryData.indices, BUFFER.INDEX);
    buffers.push(vertexBuffer, indexBuffer);
    pnt = await createGltfGpuSkinningPntInstance(device, prepared.pntSource, {
      drawArgs: { indexCount: geometryData.indices.length },
      maxGpuBufferBytes: 64 * 1024 * 1024,
      maxCpuSnapshotBytes: 16 * 1024 * 1024,
    });

    const outputTexture = device.createTexture({
      label: 'viewer PNT fixture color output',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: TEXTURE.RENDER_ATTACHMENT | TEXTURE.COPY_SRC,
    });
    textures.push(outputTexture);
    const readback = device.createBuffer({
      label: 'viewer PNT fixture setup-only pixel readback',
      size: OUTPUT_BYTES,
      usage: BUFFER.COPY_DST | BUFFER.MAP_READ,
    });
    const positionReadback = device.createBuffer({
      label: 'viewer PNT fixture setup-only position readback',
      size: 48,
      usage: BUFFER.COPY_DST | BUFFER.MAP_READ,
    });
    buffers.push(readback, positionReadback);

    const renderWithMaterial = async (
      materialGroup: GPUBindGroup,
      jointMatrices: Float32Array,
    ): Promise<{ readonly pixels: Uint8Array; readonly positions: Float32Array }> => {
      const encoder = device.createCommandEncoder({ label: 'viewer PNT one-frame encoder' });
      const frame = pnt!.beginFrame(jointMatrices);
      let submitted = false;
      try {
        frame.encode(encoder);
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: outputTexture.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          }],
        });
        frame.draw(pass, (drawPass, output) => {
          drawPass.setPipeline(pipeline);
          drawPass.setBindGroup(0, sceneGroup);
          drawPass.setBindGroup(1, materialGroup);
          drawPass.setBindGroup(2, modelGroup);
          drawPass.setVertexBuffer(0, output.positions);
          drawPass.setVertexBuffer(1, output.normals);
          drawPass.setVertexBuffer(2, vertexBuffer);
          drawPass.setVertexBuffer(3, output.tangents);
          drawPass.setIndexBuffer(indexBuffer, 'uint32');
        });
        pass.end();
        encoder.copyTextureToBuffer(
          { texture: outputTexture },
          { buffer: readback, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
          { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
        );
        encoder.copyBufferToBuffer(pnt!.drawBuffers.positions, 0, positionReadback, 0, 48);
        device.queue.submit([encoder.finish()]);
        submitted = true;
        frame.markSubmitted();
        await Promise.all([
          readback.mapAsync(GPUMapMode.READ),
          positionReadback.mapAsync(GPUMapMode.READ),
        ]);
        const pixels = new Uint8Array(readback.getMappedRange()).slice();
        const positions = new Float32Array(positionReadback.getMappedRange()).slice();
        readback.unmap();
        positionReadback.unmap();
        return { pixels, positions };
      } catch (error) {
        if (!submitted) frame.abort();
        throw error;
      }
    };

    const centroidX = (pixels: Uint8Array): number => {
      let weightedX = 0;
      let totalWeight = 0;
      for (let y = 0; y < HEIGHT; y += 1) {
        for (let x = 0; x < WIDTH; x += 1) {
          const offset = y * BYTES_PER_ROW + x * 4;
          const weight = Math.max(pixels[offset]!, pixels[offset + 1]!, pixels[offset + 2]!);
          if (weight > 8) {
            weightedX += x * weight;
            totalWeight += weight;
          }
        }
      }
      assert(totalWeight > 0, 'Animated PNT render produced no lit pixels');
      return weightedX / totalWeight;
    };
    const compareGpuPositions = (actual: Float32Array, expected: Float32Array, label: string): void => {
      for (let vertex = 0; vertex < 3; vertex += 1) {
        for (let component = 0; component < 3; component += 1) {
          const a = actual[vertex * 4 + component]!;
          const e = expected[vertex * 3 + component]!;
          assert(Number.isFinite(a) && Math.abs(a - e) < 2e-5,
            label + ' GPU position mismatch v' + vertex + '.' + component + ': ' + a + ' vs ' + e);
        }
      }
    };

    clip.update(0);
    const pose0 = pose.update().slice();
    const cpu0 = skinPntAttributesCpu(prepared.pntSource, pose0);
    const flatFrame = await renderWithMaterial(flatMaterialGroup, pose0);
    compareGpuPositions(flatFrame.positions, cpu0.positions, 't=0');
    const mappedFrame0 = await renderWithMaterial(mappedMaterialGroup, pose0);
    compareGpuPositions(mappedFrame0.positions, cpu0.positions, 'normal-map t=0');
    const centerOffset = 16 * BYTES_PER_ROW + 16 * 4;
    const flatPixel = Array.from(flatFrame.pixels.subarray(centerOffset, centerOffset + 4));
    const mappedPixel = Array.from(mappedFrame0.pixels.subarray(centerOffset, centerOffset + 4));
    const delta = Math.max(...flatPixel.slice(0, 3).map((value, index) => Math.abs(value - mappedPixel[index]!)));
    assert(delta >= 8, `Embedded +X normal map did not change production viewer shading enough: flat=${flatPixel}, mapped=${mappedPixel}, max RGB delta=${delta}`);

    clip.update(0.5);
    const poseHalf = pose.update().slice();
    const cpuHalf = skinPntAttributesCpu(prepared.pntSource, poseHalf);
    const mappedFrameHalf = await renderWithMaterial(mappedMaterialGroup, poseHalf);
    compareGpuPositions(mappedFrameHalf.positions, cpuHalf.positions, 'normal-map t=0.5');
    const firstCentroid = centroidX(mappedFrame0.pixels);
    const movedCentroid = centroidX(mappedFrameHalf.pixels);
    assert(movedCentroid - firstCentroid > 2,
      'Animated joint should move the lit normal-mapped pixels to the right: ' + firstCentroid + ' -> ' + movedCentroid);

    clip.update(1);
    const invalidPose = pose.update().slice();
    let rejected = false;
    try { pnt.beginFrame(invalidPose); }
    catch (error) { rejected = error instanceof Error && /negative joint transform parity/.test(error.message); }
    assert(rejected, 'Negative-parity animation endpoint must fail closed before any render encoder is submitted');
    report(`PASS: animated GLB posed at t=0/0.5 through viewer skin pose → PNT shared-encoder draw; GPU positions match CPU, lit pixel centroid moved ${firstCentroid.toFixed(2)}→${movedCentroid.toFixed(2)}. Embedded +X normal map changes center pixel flat=${flatPixel}, mapped=${mappedPixel} (RGB Δ=${delta}); negative-parity endpoint rejects before submit. Setup-only readbacks: 6 frame/position pairs.`);

    pnt.dispose();
    pnt = undefined;
    statusElement!.dataset.result = 'pass';
    statusElement!.textContent = 'PASS — viewer PNT normal map changes GPU shading';
  } catch (error) {
    statusElement!.dataset.result = 'fail';
    statusElement!.textContent = 'FAIL — see details';
    report(error instanceof Error ? error.stack ?? error.message : String(error));
  } finally {
    pnt?.dispose();
    resolution?.dispose();
    uploadedNormal?.destroy();
    for (const texture of textures) { try { texture.destroy(); } catch { /* device loss */ } }
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* device loss */ } }
    try { device.destroy(); } catch { /* device loss */ }
  }
}

void run().catch((error: unknown) => {
  statusElement!.dataset.result = 'fail';
  statusElement!.textContent = 'FAIL — see details';
  report(error instanceof Error ? error.stack ?? error.message : String(error));
});
