import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createGltfIndirectSkinningDeformer } from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { createViewerSkinnedPrimitiveState, createViewerSkinnedVertexBufferLayouts } from '../src/terra/viewer/animation/viewer-skinning-vertex-layout.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';

const WIDTH = 32;
const HEIGHT = 32;
const BYTES_PER_ROW = 256;
const COLOR = [0.2, 0.6, 0.9, 1] as const;
const TANGENT = [0.91, 0.12, 0.04, 1] as const;

function identity4(target: Float32Array, offset: number): void {
  target.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], offset);
}

function mappedBuffer(device: GPUDevice, label: string, bytes: Uint8Array, usage: GPUBufferUsageFlags): GPUBuffer {
  const size = Math.max(4, Math.ceil(bytes.byteLength / 4) * 4);
  const buffer = device.createBuffer({ label, size, usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(bytes);
  buffer.unmap();
  return buffer;
}

function packedBytes(values: Float32Array): Uint8Array {
  const copy = new Uint8Array(new ArrayBuffer(values.byteLength));
  copy.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return copy;
}

function shaderThatOutputsPackedColor(): string {
  const fragmentStart = terraViewerShader.lastIndexOf('@fragment');
  if (fragmentStart < 0) throw new Error('Production viewer WGSL has no fragment entry point');
  return terraViewerShader.slice(0, fragmentStart) + `
@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  return input.color;
}
`;
}

function makeSyntheticPrimitive(
  meshIndex: number,
  primitiveIndex: number,
  positions: Float32Array,
  normals: Float32Array,
  indices: Uint32Array,
): StaticPrimitive {
  const vertexCount = positions.length / 3;
  const colorValues = new Float64Array(vertexCount * 4);
  const tangentValues = new Float64Array(vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    colorValues.set(COLOR, vertex * 4);
    tangentValues.set(TANGENT, vertex * 4);
  }
  return {
    meshIndex,
    primitiveIndex,
    mode: 4,
    positions,
    normals,
    indices,
    attributes: {
      POSITION: { values: Float64Array.from(positions), count: vertexCount, componentsPerElement: 3, componentType: 5126, normalized: false },
      NORMAL: { values: Float64Array.from(normals), count: vertexCount, componentsPerElement: 3, componentType: 5126, normalized: false },
      TANGENT: { values: tangentValues, count: vertexCount, componentsPerElement: 4, componentType: 5126, normalized: false },
      COLOR_0: { values: colorValues, count: vertexCount, componentsPerElement: 4, componentType: 5126, normalized: false },
    },
  };
}

function checkPixel(bytes: Uint8Array, x: number, y: number): void {
  // Caller selects an interior pixel away from the quad diagonal.
  const offset = y * BYTES_PER_ROW + x * 4;
  const actual = [bytes[offset]!, bytes[offset + 1]!, bytes[offset + 2]!, bytes[offset + 3]!];
  const expected = COLOR.map((value) => Math.round(value * 255));
  expected[3] = 255;
  for (let channel = 0; channel < 4; channel += 1) {
    if (Math.abs(actual[channel]! - expected[channel]!) > 2) {
      throw new Error(
        `pixel channel ${channel}: expected packed COLOR_0 ${expected.join(',')}, got ${actual.join(',')}; a tangent/color vertex-location mismatch is likely`,
      );
    }
  }
  if (Math.abs(actual[0]! - Math.round(TANGENT[0] * 255)) < 8) {
    throw new Error('readback is closer to the deliberately distinct tangent red than to COLOR_0 red');
  }
}

/**
 * GPU regression for the viewer's skinned raster input contract:
 * generated GLB -> real indirect skin output streams, real createInterleavedGeometry
 * packing, production skinned vertex layouts, production viewer vertex shader,
 * color output readback. COLOR_0 and TANGENT are fixture-only injected attributes:
 * the current skinned importer subset rejects those source semantics, so this
 * checks their rendering layout contract rather than importer support.
 */
export async function runViewerSkinningVertexLayoutBrowserTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();

  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let deformer: Awaited<ReturnType<typeof createGltfIndirectSkinningDeformer>> | undefined;

  try {
    const imported = parseSkinnedSceneGLB(createViewerSkinningGlbFixture());
    const instance = imported.meshInstances[0];
    const source = imported.primitives[0];
    if (!instance || !source) throw new Error('Generated skinned GLB has no mesh instance or primitive');
    const pose = createViewerSkinPose(instance.skin, instance.node, {
      maxMatrixBytes: device.limits.maxStorageBufferBindingSize,
    });
    deformer = await createGltfIndirectSkinningDeformer(device, {
      positions: source.positions,
      normals: source.normals,
      jointIndices0: source.jointIndices0,
      weights0: source.weights0,
      indices: source.indices,
      jointCount: pose.jointCount,
    });
    deformer.updatePose(pose.update());

    const synthetic = makeSyntheticPrimitive(
      source.meshIndex,
      source.primitiveIndex,
      source.positions,
      source.normals,
      source.indices,
    );
    const geometry = createInterleavedGeometry(synthetic);
    const geometryBuffer = mappedBuffer(
      device,
      'fixture interleaved tangent and COLOR_0 vertex data',
      packedBytes(geometry.vertices),
      GPUBufferUsage.VERTEX,
    );
    buffers.push(geometryBuffer);

    const scene = new Float32Array(28);
    scene.set([0.8, 0, 0, 0, 0, 0.8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
    const diffuse = new Float32Array(40);
    const shadow = new Float32Array(24);
    const model = new Float32Array(36);
    identity4(model, 0);
    identity4(model, 16);
    model.set([1, 0, 0, 0], 32);
    const material = new Float32Array(40);
    material.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);

    const sceneBuffer = mappedBuffer(device, 'fixture scene uniforms', packedBytes(scene), GPUBufferUsage.UNIFORM);
    const diffuseBuffer = mappedBuffer(device, 'fixture diffuse uniforms', packedBytes(diffuse), GPUBufferUsage.UNIFORM);
    const shadowBuffer = mappedBuffer(device, 'fixture shadow uniforms', packedBytes(shadow), GPUBufferUsage.UNIFORM);
    const modelBuffer = mappedBuffer(device, 'fixture model uniforms', packedBytes(model), GPUBufferUsage.UNIFORM);
    const materialBuffer = mappedBuffer(device, 'fixture material uniforms', packedBytes(material), GPUBufferUsage.UNIFORM);
    buffers.push(sceneBuffer, diffuseBuffer, shadowBuffer, modelBuffer, materialBuffer);

    const layouts = createViewerPbrPipelineLayouts(device, {
      sceneUniformBytes: 112,
      diffuseShUniformBytes: 160,
      shadowUniformBytes: 96,
      materialUniformBytes: 160,
      modelUniformBytes: 144,
    });
    const sceneBindGroup = device.createBindGroup({
      layout: layouts.scene,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: diffuseBuffer } },
        { binding: 2, resource: { buffer: shadowBuffer } },
      ],
    });
    const fixtureTexture = device.createTexture({
      label: 'fixture unused material texture',
      size: { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    textures.push(fixtureTexture);
    device.queue.writeTexture(
      { texture: fixtureTexture },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    const fixtureSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const view = fixtureTexture.createView();
    const materialEntries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: materialBuffer } }];
    for (let binding = 1; binding <= 10; binding += 1) {
      materialEntries.push({
        binding,
        resource: binding % 2 === 1 ? view : fixtureSampler,
      });
    }
    const materialBindGroup = device.createBindGroup({ layout: layouts.material, entries: materialEntries });
    const modelBindGroup = device.createBindGroup({
      layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    const module = device.createShaderModule({
      label: 'production viewer skinned vertex shader COLOR_0 regression',
      code: shaderThatOutputsPackedColor(),
    });
    const compilation = await module.getCompilationInfo();
    const diagnostics = compilation.messages.filter((message) => message.type === 'error');
    if (diagnostics.length > 0) {
      throw new Error('Viewer skinned shader compilation failed: ' +
        diagnostics.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '));
    }
    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    try {
      pipeline = device.createRenderPipeline({
        label: 'viewer skinned vertex layout COLOR_0 regression',
        layout: layouts.directPipeline,
        vertex: {
          module,
          entryPoint: 'vertexMain',
          buffers: createViewerSkinnedVertexBufferLayouts(),
        },
        fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
        primitive: createViewerSkinnedPrimitiveState(false),
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      });
    } catch (error) {
      await device.popErrorScope();
      throw error;
    }
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error('Skinned vertex layout pipeline rejected: ' + validationError.message);
    if (!pipeline) throw new Error('Skinned vertex layout pipeline was not created');

    const target = device.createTexture({
      label: 'viewer skinned vertex layout output',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depth = device.createTexture({
      label: 'viewer skinned vertex layout depth',
      size: { width: WIDTH, height: HEIGHT },
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    textures.push(target, depth);
    const readback = device.createBuffer({
      label: 'viewer skinned vertex layout readback',
      size: BYTES_PER_ROW * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(readback);

    const encoder = device.createCommandEncoder({ label: 'skinned COLOR_0 and tangent vertex layout readback' });
    deformer.encodeFrame(encoder);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, sceneBindGroup);
    pass.setBindGroup(1, materialBindGroup);
    pass.setBindGroup(2, modelBindGroup);
    pass.setVertexBuffer(0, deformer.positionsBuffer);
    pass.setVertexBuffer(1, deformer.normalsBuffer);
    pass.setVertexBuffer(2, geometryBuffer);
    pass.setIndexBuffer(deformer.indexBuffer, deformer.indexFormat);
    pass.drawIndexedIndirect(deformer.drawIndirectBuffer, 0);
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
      checkPixel(new Uint8Array(readback.getMappedRange().slice(0)), 20, 14);
    } finally {
      readback.unmap();
    }

    const validationReadback = device.createBuffer({
      label: 'reflected-joint skin validation status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const argsReadback = device.createBuffer({
      label: 'reflected-joint skin indirect args readback',
      size: 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(validationReadback, argsReadback);

    // A valid joint-space reflection reverses both quad triangles while the
    // mesh node itself remains unmirrored. Per the production skin raster
    // policy this must still render; back-face culling would drop the quad.
    const reflectedJoint = new Float32Array([
      -1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);
    deformer.updatePose(new Float32Array([
      ...reflectedJoint,
      ...reflectedJoint,
    ]));
    const reflectedEncoder = device.createCommandEncoder({ label: 'negative joint scale winding readback' });
    deformer.encodeFrame(reflectedEncoder);
    const reflectedPass = reflectedEncoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    reflectedPass.setPipeline(pipeline);
    reflectedPass.setBindGroup(0, sceneBindGroup);
    reflectedPass.setBindGroup(1, materialBindGroup);
    reflectedPass.setBindGroup(2, modelBindGroup);
    reflectedPass.setVertexBuffer(0, deformer.positionsBuffer);
    reflectedPass.setVertexBuffer(1, deformer.normalsBuffer);
    reflectedPass.setVertexBuffer(2, geometryBuffer);
    reflectedPass.setIndexBuffer(deformer.indexBuffer, deformer.indexFormat);
    reflectedPass.drawIndexedIndirect(deformer.drawIndirectBuffer, 0);
    reflectedPass.end();
    reflectedEncoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 },
    );
    deformer.copyValidationStatus(reflectedEncoder, validationReadback);
    reflectedEncoder.copyBufferToBuffer(deformer.drawIndirectBuffer, 0, argsReadback, 0, 20);
    device.queue.submit([reflectedEncoder.finish()]);
    await Promise.all([
      readback.mapAsync(GPUMapMode.READ),
      validationReadback.mapAsync(GPUMapMode.READ),
      argsReadback.mapAsync(GPUMapMode.READ),
    ]);
    try {
      const status = new Uint32Array(validationReadback.getMappedRange().slice(0))[0]!;
      const args = new Uint32Array(argsReadback.getMappedRange().slice(0));
      if (status !== 0) throw new Error(`reflected-joint pose unexpectedly failed validation: ${status}`);
      const expectedArgs = [6, 1, 0, 0, 0];
      if (expectedArgs.some((value, index) => args[index] !== value)) {
        throw new Error(`reflected-joint pose did not retain indexed draw arguments: ${Array.from(args).join(',')}`);
      }
      checkPixel(new Uint8Array(readback.getMappedRange().slice(0)), 10, 14);
    } finally {
      readback.unmap();
      validationReadback.unmap();
      argsReadback.unmap();
    }

    return 'PASS: generated skinned GLB rendered fixture-only COLOR_0 via the production packer/layout/shader; a valid negative-determinant joint pose retained [6,1,0,0,0] indirect args and rasterized with the production no-cull skin policy.';

  } finally {
    deformer?.dispose();
    for (const buffer of buffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    for (const texture of textures) texture.destroy();
    device.destroy();
  }
}
