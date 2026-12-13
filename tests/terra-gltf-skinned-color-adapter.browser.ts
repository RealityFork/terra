import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { adaptSkinnedPrimitiveForViewerGeometry } from '../src/terra/gltf/animation/gltf-skinned-viewer-geometry.ts';
import { createGltfIndirectSkinningDeformer } from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerPbrPipelineLayouts } from '../src/terra/viewer/viewer-pipeline-layouts.ts';
import { createViewerSkinnedPrimitiveState, createViewerSkinnedVertexBufferLayouts } from '../src/terra/viewer/animation/viewer-skinning-vertex-layout.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';

const WIDTH = 32;
const HEIGHT = 32;
const BYTES_PER_ROW = 256;
const COLOR = [0.2, 0.6, 0.9, 1] as const;

type JsonRecord = Record<string, unknown>;

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

export function createViewerSkinningColorGlbFixture(): Uint8Array {
  const baseGlb = createViewerSkinningGlbFixture();
  const parsed = parseGLB(baseGlb);
  if (!parsed.bin) throw new Error('Skinned GLB fixture has no BIN chunk');
  const json = structuredClone(parsed.json) as JsonRecord;
  const buffers = json.buffers as JsonRecord[];
  const views = json.bufferViews as JsonRecord[];
  const accessors = json.accessors as JsonRecord[];
  const meshes = json.meshes as JsonRecord[];
  const oldLength = buffers[0]?.byteLength;
  if (typeof oldLength !== 'number' || !Number.isSafeInteger(oldLength) || oldLength > parsed.bin.byteLength) {
    throw new Error('Skinned GLB fixture has an invalid buffers[0].byteLength');
  }

  const colorBytes = new Uint8Array(4 * 4 * 4);
  const colorView = new DataView(colorBytes.buffer);
  for (let vertex = 0; vertex < 4; vertex += 1) {
    COLOR.forEach((component, index) => colorView.setFloat32(vertex * 16 + index * 4, component, true));
  }
  const colorOffset = align4(oldLength);
  const binLength = colorOffset + colorBytes.byteLength;
  const bin = new Uint8Array(align4(binLength));
  bin.set(parsed.bin.subarray(0, oldLength));
  bin.set(colorBytes, colorOffset);
  buffers[0] = { ...buffers[0], byteLength: binLength };
  views.push({ buffer: 0, byteOffset: colorOffset, byteLength: colorBytes.byteLength });
  const colorAccessorIndex = accessors.length;
  accessors.push({
    bufferView: views.length - 1,
    componentType: 5126,
    count: 4,
    type: 'VEC4',
  });
  const firstMesh = meshes[0] as JsonRecord;
  const firstPrimitive = (firstMesh.primitives as JsonRecord[])[0] as JsonRecord;
  firstPrimitive.attributes = {
    ...(firstPrimitive.attributes as JsonRecord),
    COLOR_0: colorAccessorIndex,
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonChunkLength = align4(jsonBytes.byteLength);
  const totalLength = 12 + 8 + jsonChunkLength + 8 + bin.byteLength;
  const output = new Uint8Array(totalLength);
  const header = new DataView(output.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonChunkLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonChunkLength);
  output.set(jsonBytes, 20);
  const binHeader = 20 + jsonChunkLength;
  header.setUint32(binHeader, bin.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}

function mappedBuffer(device: GPUDevice, label: string, bytes: Uint8Array, usage: GPUBufferUsageFlags): GPUBuffer {
  const size = Math.max(4, align4(bytes.byteLength));
  const buffer = device.createBuffer({ label, size, usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(bytes);
  buffer.unmap();
  return buffer;
}

function byteView(values: Float32Array): Uint8Array {
  return new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
}

function shaderWithColorOutput(): string {
  const fragmentStart = terraViewerShader.lastIndexOf('@fragment');
  if (fragmentStart < 0) throw new Error('Production viewer WGSL has no fragment entry point');
  return terraViewerShader.slice(0, fragmentStart) + `
@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  return input.color;
}
`;
}

function checkColor(bytes: Uint8Array, x: number, y: number): void {
  const offset = y * BYTES_PER_ROW + x * 4;
  const actual = [bytes[offset]!, bytes[offset + 1]!, bytes[offset + 2]!, bytes[offset + 3]!];
  const expected = COLOR.map((component) => Math.round(component * 255));
  for (let channel = 0; channel < 4; channel += 1) {
    if (Math.abs(actual[channel]! - expected[channel]!) > 2) {
      throw new Error(`COLOR_0 readback mismatch at pixel (${x},${y}): expected [${expected}], got [${actual}]`);
    }
  }
}

export async function runGltfSkinnedColorAdapterBrowserTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let deformer: Awaited<ReturnType<typeof createGltfIndirectSkinningDeformer>> | undefined;

  try {
    const glb = createViewerSkinningColorGlbFixture();
    const imported = parseSkinnedSceneGLB(glb);
    const instance = imported.meshInstances[0];
    const source = imported.primitives[0];
    if (!instance || !source || source.colors0 === null || source.tangents !== null) {
      throw new Error('Generated GLB did not import one COLOR_0 skinned primitive without TANGENT');
    }
    const staticPrimitive = adaptSkinnedPrimitiveForViewerGeometry(source);
    const geometry = createInterleavedGeometry(staticPrimitive);
    const snapshot = [...source.colors0];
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

    const geometryBuffer = mappedBuffer(
      device, 'adapter COLOR_0 packed viewer vertex stream', byteView(geometry.vertices), GPUBufferUsage.VERTEX,
    );
    buffers.push(geometryBuffer);

    const scene = new Float32Array(28);
    scene.set([0.8, 0, 0, 0, 0, 0.8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
    const diffuse = new Float32Array(40);
    const shadow = new Float32Array(24);
    const model = new Float32Array(36);
    model.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
    model.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 16);
    model.set([1, 0, 0, 0], 32);
    const material = new Float32Array(40);
    material.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);
    const sceneBuffer = mappedBuffer(device, 'scene uniforms', byteView(scene), GPUBufferUsage.UNIFORM);
    const diffuseBuffer = mappedBuffer(device, 'diffuse uniforms', byteView(diffuse), GPUBufferUsage.UNIFORM);
    const shadowBuffer = mappedBuffer(device, 'shadow uniforms', byteView(shadow), GPUBufferUsage.UNIFORM);
    const modelBuffer = mappedBuffer(device, 'model uniforms', byteView(model), GPUBufferUsage.UNIFORM);
    const materialBuffer = mappedBuffer(device, 'material uniforms', byteView(material), GPUBufferUsage.UNIFORM);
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
    const placeholder = device.createTexture({
      label: 'unused skin material texture slots',
      size: { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    textures.push(placeholder);
    device.queue.writeTexture({ texture: placeholder }, new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
    const view = placeholder.createView();
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const materialEntries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: materialBuffer } }];
    for (let binding = 1; binding <= 10; binding += 1) {
      materialEntries.push({ binding, resource: binding % 2 === 1 ? view : sampler });
    }
    const materialBindGroup = device.createBindGroup({ layout: layouts.material, entries: materialEntries });
    const modelBindGroup = device.createBindGroup({
      layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    const shader = device.createShaderModule({ code: shaderWithColorOutput(), label: 'production viewer vertex shader COLOR_0 adapter fixture' });
    const compileInfo = await shader.getCompilationInfo();
    const compileErrors = compileInfo.messages.filter((message) => message.type === 'error');
    if (compileErrors.length) {
      throw new Error('Viewer shader compilation failed: ' +
        compileErrors.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '));
    }
    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    try {
      pipeline = device.createRenderPipeline({
        layout: layouts.directPipeline,
        vertex: { module: shader, entryPoint: 'vertexMain', buffers: createViewerSkinnedVertexBufferLayouts() },
        fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
        primitive: createViewerSkinnedPrimitiveState(false),
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      });
    } catch (error) {
      await device.popErrorScope();
      throw error;
    }
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error('Skinned color pipeline validation failed: ' + validationError.message);
    if (!pipeline) throw new Error('Skinned color pipeline was not created');

    const target = device.createTexture({
      label: 'skinned COLOR_0 adapter readback target',
      size: { width: WIDTH, height: HEIGHT },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depth = device.createTexture({
      label: 'skinned COLOR_0 adapter depth',
      size: { width: WIDTH, height: HEIGHT },
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    textures.push(target, depth);
    const readback = device.createBuffer({
      label: 'COLOR_0 adapter pixel readback',
      size: BYTES_PER_ROW * HEIGHT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(readback);
    const encoder = device.createCommandEncoder({ label: 'skinned GLB adapter COLOR_0 readback' });
    deformer.encodeFrame(encoder);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store',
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
    encoder.copyTextureToBuffer({ texture: target }, {
      buffer: readback, bytesPerRow: BYTES_PER_ROW, rowsPerImage: HEIGHT,
    }, { width: WIDTH, height: HEIGHT, depthOrArrayLayers: 1 });
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
      const pixels = new Uint8Array(readback.getMappedRange().slice(0));
      checkColor(pixels, 20, 14);
    } finally {
      readback.unmap();
    }
    if (source.colors0.some((value, index) => value !== snapshot[index])) {
      throw new Error('COLOR_0 source data changed during adaptation/render');
    }
    return 'PASS: imported skinned GLB COLOR_0 reached the production 64-byte packer and production viewer skinned vertex/layout path; GPU pixel matched expected RGBA. TANGENT stayed gated.';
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
