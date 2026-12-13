import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { viewerAttributeAwareLodSphere } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { createViewerAttributeAwareTangentLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-tangent-lod-fixture.ts';

const status = document.querySelector<HTMLElement>('#status');
const details = document.querySelector<HTMLElement>('#details');
if (!status || !details) throw new Error('Missing GPU fixture status nodes');
const WIDTH = 64;
const HEIGHT = 64;
const BYTES_PER_ROW = WIDTH * 4;
const BUFFER = GPUBufferUsage;
const TEX = GPUTextureUsage;

function assert(value: boolean, message: string): asserts value {
  if (!value) throw new Error(message);
}
function report(message: string): void { details!.textContent += message + '\n'; }
function makeBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: number): GPUBuffer {
  const buffer = device.createBuffer({
    label, size: Math.max(4, data.byteLength), usage,
    mappedAtCreation: true,
  });
  try {
    new Uint8Array(buffer.getMappedRange()).set(
      new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength),
    );
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* keep original error */ }
    try { buffer.destroy(); } catch { /* keep original error */ }
    throw error;
  }
}
function writeTexture(device: GPUDevice, rgba: readonly [number, number, number, number]): GPUTexture {
  const texture = device.createTexture({
    size: { width: 1, height: 1 }, format: 'rgba8unorm',
    usage: TEX.TEXTURE_BINDING | TEX.COPY_DST,
  });
  device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4 }, { width: 1, height: 1 });
  return texture;
}
function identity(): Float32Array {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}
function perspective(fovY: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovY * 0.5);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far / (near - far);
  m[11] = -1;
  m[14] = far * near / (near - far);
  return m;
}
function assertDelta(a: readonly number[], b: readonly number[], min: number, label: string): void {
  const delta = Math.max(...a.slice(0, 3).map((x, i) => Math.abs(x - b[i]!)));
  assert(delta >= min, label + ' expected RGB delta >= ' + min + ', got ' + delta +
    ' (' + a.join(',') + ' vs ' + b.join(',') + ')');
}

async function run(): Promise<void> {
  status!.textContent = 'Running imported GLB normal-map LOD GPU fixture…';
  const adapter = await navigator.gpu?.requestAdapter();
  assert(adapter !== null && adapter !== undefined, 'WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let imageResolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let uploadedNormal: ReturnType<typeof uploadImageBitmap> | undefined;
  try {
    const glb = createViewerAttributeAwareTangentLodFixtureGlb();
    const parsed = parseGLB(glb);
    assert(parsed.bin !== undefined, 'Fixture GLB must have a BIN chunk');
    const scene = parseStaticGLB(glb, {
      sceneHandling: 'external',
      textureHandling: 'external',
      textureTransformHandling: 'external',
    });
    const primitive = scene.primitives[0]!;
    const material = resolveGltfMaterialDescriptors(parsed.json, 1, {
      textureTransformHandling: 'external',
    }).materials[0]!;
    assert(material.textures.normal?.texCoord === 0, 'Imported material must bind normal map to UV0');
    const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
    const eligibility = assessViewerAttributeAwareLodEligibility({
      primitive, material, isStatic: true, hasAnimation: false, hasSkin: false,
      morphTargetCount: 0, sourceAttributesAreStable: true,
      requestedTargets: [70], instanceCount: 1,
    });
    assert(eligibility.eligible, 'Normal-map GLB unexpectedly ineligible: ' + eligibility.reasons.join(', '));
    const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [70] });
    assert(prepared.status === 'prepared' && prepared.levels.length >= 2,
      'Expected at least one reduced tangent-aware level');
    const sourceLevel = prepared.levels[0]!;
    const coarseLevelIndex = prepared.levels.length - 1;
    const coarseLevel = prepared.levels[coarseLevelIndex]!;
    assert(coarseLevel.triangleCount < sourceLevel.triangleCount,
      'Reduced draw must use fewer actual indexed triangles');
    const repacked = repackAttributeAwareLodSetForViewer(prepared);

    const model = new Float32Array(36);
    model.set(identity(), 0);
    model[0] = model[5] = model[10] = 0.7;
    model[14] = -18;
    model.set(identity(), 16);
    model[16] = model[21] = model[26] = 1 / 0.7;
    model.set([1, 0, 0, 0], 32);
    const selector = new PerInstancePositionLodSelector();
    const adaptedSet = adaptAttributeAwareLodSet(prepared);
    const sphere = viewerAttributeAwareLodSphere(input.positions);
    const camera = { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: HEIGHT, nearPlane: 0.1 };
    const sourceChoice = selector.select(adaptedSet, sphere, model, camera, { pixelTolerance: 0 });
    const reducedChoice = selector.select(adaptedSet, sphere, model, camera, { pixelTolerance: Number.MAX_SAFE_INTEGER });
    assert(sourceChoice.selection.levelIndex === 0, 'Zero-pixel tolerance must choose source indices');
    assert(reducedChoice.selection.levelIndex > 0, 'High tolerance must choose a prepared reduced index buffer');
    const selectedSource = prepared.levels[sourceChoice.selection.levelIndex]!;
    const selectedReduced = prepared.levels[reducedChoice.selection.levelIndex]!;
    const packedSource = repacked[sourceChoice.selection.levelIndex]!;
    const packedReduced = repacked[reducedChoice.selection.levelIndex]!;
    assert(packedSource.indexCount === selectedSource.indices.length &&
      packedReduced.indexCount === selectedReduced.indices.length,
    'Selected GPU draw counts must match selected LOD index arrays');

    const tangentSigns = new Set<number>();
    for (let vertex = 0; vertex < packedReduced.vertexCount; vertex += 1) {
      const offset = vertex * 16;
      const nx = packedReduced.vertices[offset + 3]!;
      const ny = packedReduced.vertices[offset + 4]!;
      const nz = packedReduced.vertices[offset + 5]!;
      const tx = packedReduced.vertices[offset + 8]!;
      const ty = packedReduced.vertices[offset + 9]!;
      const tz = packedReduced.vertices[offset + 10]!;
      const sign = packedReduced.vertices[offset + 11]!;
      tangentSigns.add(sign);
      assert(Math.abs(nx * tx + ny * ty + nz * tz) < 1e-5,
        'Reduced viewer-layout tangent must remain orthogonal to normal');
      assert(sign === 1 || sign === -1, 'Reduced viewer-layout handedness must remain ±1');
    }
    assert(tangentSigns.has(1) && tangentSigns.has(-1),
      'Reduced packed draw must retain both mirrored-chart handedness cohorts');

    imageResolution = await resolveGltfTextureImages(
      parsed.json as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
      { createImageBitmap: blob => createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }) },
    );
    assert(imageResolution.textures.length === 1, 'Expected embedded +X normal-map image');
    uploadedNormal = uploadImageBitmap(device, imageResolution.textures[0]!.image, {
      colorSpace: 'linear',
      sampler: { minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 },
    });
    imageResolution.dispose();
    imageResolution = undefined;

    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112, diffuseShUniformBytes: 160, shadowUniformBytes: 64,
      materialUniformBytes: 160, modelUniformBytes: 144,
    });
    const sceneData = new Float32Array(28);
    sceneData.set(perspective(Math.PI * 50 / 180, WIDTH / HEIGHT, 0.1, 100), 0);
    sceneData.set([0, 0, 2, 0], 16);
    sceneData.set([100, 0, -10, 1000], 20);
    sceneData.set([4000, 4000, 4000, 0], 24);
    const sh = makeBuffer(device, 'normal-map LOD disabled SH', new Float32Array(40), BUFFER.UNIFORM);
    const shadow = makeBuffer(device, 'normal-map LOD placeholder shadow', new Float32Array(16), BUFFER.UNIFORM);
    const sceneBuffer = makeBuffer(device, 'normal-map LOD scene uniforms', sceneData, BUFFER.UNIFORM);
    buffers.push(sh, shadow, sceneBuffer);
    const sceneGroup = device.createBindGroup({
      layout: layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: sh } },
        { binding: 2, resource: { buffer: shadow } },
      ],
    });
    const materialData = new Float32Array(40);
    materialData.set([1, 1, 1, 1], 0);
    materialData.set([0, 0, 0, 1], 4);
    materialData.set([0, 0.8, 0, material.textures.normal!.scale], 8);
    materialData.set([0, 0.5, 1, 0], 12);
    materialData.set([1, 0, 0, 0], 16);
    materialData.set([0, 1, 0, 0], 20);
    materialData.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);
    const materialBuffer = makeBuffer(device, 'normal-map LOD material uniforms', materialData, BUFFER.UNIFORM);
    buffers.push(materialBuffer);
    const white = writeTexture(device, [255, 255, 255, 255]);
    const neutral = writeTexture(device, [128, 128, 255, 255]);
    textures.push(white, neutral);
    const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
    const createMaterialGroup = (normalView: GPUTextureView, normalSampler: GPUSampler): GPUBindGroup =>
      device.createBindGroup({
        layout: layouts.material,
        entries: [
          { binding: 0, resource: { buffer: materialBuffer } },
          { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
          { binding: 3, resource: white.createView() }, { binding: 4, resource: sampler },
          { binding: 5, resource: white.createView() }, { binding: 6, resource: sampler },
          { binding: 7, resource: normalView }, { binding: 8, resource: normalSampler },
          { binding: 9, resource: white.createView() }, { binding: 10, resource: sampler },
        ],
      });
    const mappedGroup = createMaterialGroup(uploadedNormal.view, uploadedNormal.sampler);
    const flatGroup = createMaterialGroup(neutral.createView(), sampler);
    const modelBuffer = makeBuffer(device, 'normal-map LOD model uniforms', model, BUFFER.UNIFORM);
    buffers.push(modelBuffer);
    const modelGroup = device.createBindGroup({
      layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    const module = device.createShaderModule({ label: 'production viewer normal-map LOD shader', code: terraViewerShader });
    const shaderErrors = (await module.getCompilationInfo()).messages.filter(message => message.type === 'error');
    assert(shaderErrors.length === 0,
      'Production viewer shader compilation failed: ' + shaderErrors.map(message => message.message).join('; '));
    const pipeline = await device.createRenderPipelineAsync({
      label: 'production viewer static normal-map LOD pipeline',
      layout: layouts.directPipeline,
      vertex: {
        module, entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 64,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' },
            { shaderLocation: 3, offset: 32, format: 'float32x4' },
            { shaderLocation: 4, offset: 48, format: 'float32x4' },
          ],
        }],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
    });

    const sourceGeometry = createInterleavedGeometry(primitive);
    const sourceVertexBuffer = makeBuffer(device, 'actual GLB source packed geometry', sourceGeometry.vertices, BUFFER.VERTEX);
    const sourceIndexBuffer = makeBuffer(device, 'actual GLB source uint32 indices', sourceGeometry.indices, BUFFER.INDEX);
    const reducedVertexBuffer = makeBuffer(device, 'selected LOD viewer-layout vertices', packedReduced.vertices, BUFFER.VERTEX);
    const reducedIndexBuffer = makeBuffer(device, 'selected LOD uint32 indices', packedReduced.indices, BUFFER.INDEX);
    buffers.push(sourceVertexBuffer, sourceIndexBuffer, reducedVertexBuffer, reducedIndexBuffer);

    const output = device.createTexture({
      label: 'normal-map LOD framebuffer', size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm', usage: TEX.RENDER_ATTACHMENT | TEX.COPY_SRC,
    });
    textures.push(output);
    const readback = device.createBuffer({
      label: 'normal-map LOD setup-only readback', size: BYTES_PER_ROW * HEIGHT,
      usage: BUFFER.COPY_DST | BUFFER.MAP_READ,
    });
    buffers.push(readback);
    const render = async (
      vertexBuffer: GPUBuffer,
      indexBuffer: GPUBuffer,
      indexCount: number,
      materialGroup: GPUBindGroup,
    ): Promise<Uint8Array> => {
      const encoder = device.createCommandEncoder({ label: 'normal-map source/reduced encoder' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear', storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, materialGroup);
      pass.setBindGroup(2, modelGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.setIndexBuffer(indexBuffer, 'uint32');
      pass.drawIndexed(indexCount);
      pass.end();
      encoder.copyTextureToBuffer({ texture: output }, { buffer: readback, bytesPerRow: BYTES_PER_ROW }, {
        width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1,
      });
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const pixels = new Uint8Array(readback.getMappedRange()).slice();
      readback.unmap();
      return pixels;
    };

    const sourceMapped = await render(sourceVertexBuffer, sourceIndexBuffer, sourceGeometry.indices.length, mappedGroup);
    const sourceFlat = await render(sourceVertexBuffer, sourceIndexBuffer, sourceGeometry.indices.length, flatGroup);
    const reducedMapped = await render(reducedVertexBuffer, reducedIndexBuffer, packedReduced.indexCount, mappedGroup);
    const reducedFlat = await render(reducedVertexBuffer, reducedIndexBuffer, packedReduced.indexCount, flatGroup);
    const sample = (image: Uint8Array, x: number, y: number): number[] => {
      const offset = (y * WIDTH + x) * 4;
      return Array.from(image.subarray(offset, offset + 4));
    };
    const sourceLeftMap = sample(sourceMapped, 23, 33);
    const sourceRightMap = sample(sourceMapped, 39, 33);
    const sourceLeftFlat = sample(sourceFlat, 23, 33);
    const sourceRightFlat = sample(sourceFlat, 39, 33);
    const reducedLeftMap = sample(reducedMapped, 23, 33);
    const reducedRightMap = sample(reducedMapped, 39, 33);
    const reducedLeftFlat = sample(reducedFlat, 23, 33);
    const reducedRightFlat = sample(reducedFlat, 39, 33);
    assert(sourceLeftMap[0]! > sourceRightMap[0]!,
      'Source GPU draw should respond to opposite mirrored tangent frames: left/right red=' +
      sourceLeftMap[0] + '/' + sourceRightMap[0]);
    assert(reducedLeftMap[0]! > reducedRightMap[0]!,
      'Reduced GPU draw should preserve mirrored tangent handedness response: left/right red=' +
      reducedLeftMap[0] + '/' + reducedRightMap[0]);
    assertDelta(sourceLeftMap, sourceLeftFlat, 4, 'Source left normal-map direction');
    assertDelta(reducedLeftMap, reducedLeftFlat, 4, 'Reduced left normal-map direction');
    assert(packedSource.indexCount === sourceGeometry.indices.length,
      'L0 must draw the actual source index array');
    assert(packedReduced.indexCount === coarseLevel.indices.length,
      'Reduced draw must use the selected prepared index array');

    report('PASS: imported tangent/UV0 GLB → eligibility → real LOD selection → viewer 64-byte repack → production viewer normal-map shader; ' +
      'indices source/reduced=' + sourceGeometry.indices.length + '/' + packedReduced.indexCount +
      ' (' + sourceLevel.triangleCount + '/' + coarseLevel.triangleCount + ' triangles). ' +
      'Embedded +X normal map changes source and reduced pixels; mirrored-chart GPU samples preserve opposite tangent-frame response. ' +
      'Numerical fixture only: no visual-quality, viewer integration, or performance claim.');
    status!.dataset.result = 'pass';
    status!.textContent = 'PASS — source and reduced normal-map draws used actual selected indices';
  } catch (error) {
    status!.dataset.result = 'fail';
    status!.textContent = 'FAIL — see details';
    report(error instanceof Error ? error.stack ?? error.message : String(error));
  } finally {
    imageResolution?.dispose();
    uploadedNormal?.destroy();
    for (const texture of textures) { try { texture.destroy(); } catch { /* device lost */ } }
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* device lost */ } }
    try { device.destroy(); } catch { /* device lost */ }
  }
}
void run().catch((error) => {
  status!.dataset.result = 'fail'; status!.textContent = 'FAIL — see details';
  report(error instanceof Error ? error.stack ?? error.message : String(error));
});
