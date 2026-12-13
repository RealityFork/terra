import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfGpuMorphSkinPntInstance } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import {
  GltfMorphSkinPntGpuPicker,
  type GltfMorphSkinPntGpuPickItem,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gpu-picking.ts';
import type { GltfGpuMorphPntPassSetup } from '../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');
const report = (message: string) => { result!.textContent = message; };
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function main(): Promise<void> {
  if (!navigator.gpu) { report('SKIP: WebGPU is unavailable.'); return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { report('SKIP: no WebGPU adapter.'); return; }
  const device = await adapter.requestDevice();
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  const instance = await createGltfGpuMorphSkinPntInstance(device, prepared);
  const picker = await GltfMorphSkinPntGpuPicker.create({
    device,
    getCurrentStamp: () => currentStamp,
  });
  let uniform: GPUBuffer | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let currentStamp = { sceneGeneration: 1, frameId: 7 };
  try {
    controller.selectClip(0);
    const pose = controller.sample(0.5);
    const shader = device.createShaderModule({ code: `
      struct PickData { viewProjection: mat4x4<f32>, model: mat4x4<f32>, objectId: vec4<u32> };
      @group(0) @binding(0) var<uniform> data: PickData;
      struct VertexOut { @builtin(position) position: vec4<f32> };
      @vertex fn vs(@location(0) position: vec4<f32>) -> VertexOut {
        var out: VertexOut;
        out.position = data.viewProjection * data.model * vec4<f32>(position.xyz, 1.0);
        return out;
      }
      @fragment fn fs() -> @location(0) u32 { return data.objectId.x; }
    ` });
    const pipeline = device.createRenderPipeline({
      label: 'generated GLB one-pixel integer picking pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'r32uint' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    uniform = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uniform } }],
    });
    const sourceIndices = new Uint8Array(
      prepared.morph.indices.buffer,
      prepared.morph.indices.byteOffset,
      prepared.morph.indices.byteLength,
    );
    indexBuffer = device.createBuffer({
      label: 'generated GLB picking indices',
      size: Math.max(4, Math.ceil(sourceIndices.byteLength / 4) * 4),
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint8Array(indexBuffer.getMappedRange()).set(sourceIndices);
    indexBuffer.unmap();

    const item: GltfMorphSkinPntGpuPickItem = {
      key: '0/0/0',
      objectId: 0x51a7,
      alphaMode: 'OPAQUE',
      instance,
      pose,
      modelMatrix: new Float32Array([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
      ]),
      setupPickDrawState(pass: GltfGpuMorphPntPassSetup, buffers, context) {
        const packed = new ArrayBuffer(144);
        new Float32Array(packed, 0, 32).set(context.viewProjection, 0);
        new Float32Array(packed, 64, 16).set(context.modelMatrix, 0);
        new DataView(packed).setUint32(128, context.objectId, true);
        device.queue.writeBuffer(uniform!, 0, packed);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.setVertexBuffer(0, buffers.positions);
        pass.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
      },
    };
    const common = {
      viewProjection: new Float32Array([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
      ]),
      viewportWidth: 64,
      viewportHeight: 64,
      items: [item],
    };

    const hit = await picker.pick({ ...common, stamp: { ...currentStamp }, pixelX: 32, pixelY: 32 });
    assert(hit.status === 'hit' && hit.objectId === item.objectId,
      'center one-pixel request must return the generated GLB ID, got ' + JSON.stringify(hit));

    const miss = await picker.pick({ ...common, stamp: { ...currentStamp }, pixelX: 0, pixelY: 0 });
    assert(miss.status === 'miss', 'background one-pixel request must miss, got ' + JSON.stringify(miss));

    const pending = picker.pick({ ...common, stamp: { ...currentStamp }, pixelX: 32, pixelY: 32 });
    currentStamp = { ...currentStamp, frameId: currentStamp.frameId + 1 };
    picker.invalidatePending();
    const stale = await pending;
    assert(stale.status === 'stale', 'frame change during map must discard stale pick, got ' + JSON.stringify(stale));
    report('PASS: generated animated GLB PNT indirect draw produced integer ID on request, depth rejected the background, and frame invalidation discarded a stale result. Each request copied one R32Uint pixel only; no per-frame readback and no viewer integration.');
  } finally {
    picker.dispose();
    controller.dispose();
    instance.dispose();
    uniform?.destroy();
    indexBuffer?.destroy();
    device.destroy();
  }
}

void main().catch((error: unknown) => report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error))));
