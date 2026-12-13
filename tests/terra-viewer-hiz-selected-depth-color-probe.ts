import type { ViewerHiZLodSceneIndirectDrawGroup } from '../src/terra/viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import type { ViewerLodCompactBucket } from '../src/terra/viewer/geometry/viewer-hiz-lod-instance-compactor.ts';

/** Offscreen correctness probe for the existing owner GPU fixture; not the public PBR shader. */
export function createSelectedDepthColorProbe(device: GPUDevice, clip: Float32Array, worlds: readonly Float32Array[]) {
  const width = 64, height = 64;
  const buffers: GPUBuffer[] = [];
  const allocate = (size: number, usage: GPUBufferUsageFlags) => {
    const buffer = device.createBuffer({ size, usage }); buffers.push(buffer); return buffer;
  };
  const texture = device.createTexture({ size: [width, height], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  // Public color currently uses depth24plus while Hi-Z prepass uses depth32float.
  const depth = device.createTexture({ size: [width, height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const readback = allocate(width * height * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
  ] });
  const shader = device.createShaderModule({ code: `
struct Scene { clip: mat4x4<f32>, color: vec4<f32>, };
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> models: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
struct Out { @invariant @builtin(position) position: vec4<f32>, };
@vertex fn vertexMain(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> Out {
  var result: Out;
  let worldPosition = models[indices[i]] * vec4<f32>(position, 1.0);
  result.position = scene.clip * worldPosition;
  return result;
}
@fragment fn fragmentMain() -> @location(0) vec4<f32> { return scene.color; }
` });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const makePipeline = (frontFace: GPUFrontFace) => device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module: shader, entryPoint: 'vertexMain', buffers: [{ arrayStride: 12, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
    ] }] },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', frontFace, cullMode: 'back' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const pipelines = { ccw: makePipeline('ccw'), cw: makePipeline('cw') };
  const colors = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 1]];
  const scenes = worlds.map((world, index) => {
    const scene = allocate(80, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const values = new Float32Array(20); values.set(clip); values.set(colors[index]!, 16);
    device.queue.writeBuffer(scene, 0, values);
    const model = allocate(64, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const modelBytes = new Float32Array(16); modelBytes.set(world);
    device.queue.writeBuffer(model, 0, modelBytes);
    const map = allocate(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(map, 0, new Uint32Array([0]));
    return { scene, model, map };
  });
  return {
    record(encoder: GPUCommandEncoder, groups: readonly ViewerHiZLodSceneIndirectDrawGroup[],
      buckets?: readonly (ViewerLodCompactBucket & { readonly groupIndex: number })[]) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: texture.createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      const draw = (groupIndex: number, levelIndex: number, winding: 'ccw' | 'cw',
        commands: GPUBuffer, commandOffset: number, map: GPUBuffer, mapOffset: number, mapSize: number) => {
        const group = groups[groupIndex]!, level = group.levels[levelIndex]!, scene = scenes[groupIndex]!;
        const binding = device.createBindGroup({ layout, entries: [
          { binding: 0, resource: { buffer: scene.scene } }, { binding: 1, resource: { buffer: scene.model } },
          { binding: 2, resource: { buffer: map, offset: mapOffset, size: mapSize } },
        ] });
        pass.setPipeline(pipelines[winding]); pass.setBindGroup(0, binding);
        pass.setVertexBuffer(0, level.vertexBuffer); pass.setIndexBuffer(level.indexBuffer, level.indexFormat);
        pass.drawIndexedIndirect(commands, commandOffset);
      };
      if (buckets) {
        for (const bucket of buckets) draw(bucket.groupIndex, bucket.levelIndex, bucket.winding,
          bucket.commandsBuffer, bucket.commandByteOffset, bucket.mapBuffer, bucket.mapByteOffset, bucket.mapByteLength);
      } else {
        groups.forEach((group, groupIndex) => group.levels.forEach((_, levelIndex) =>
          draw(groupIndex, levelIndex, groupIndex === 1 ? 'cw' : 'ccw',
            group.commandsBuffer, group.getByteOffset(0, levelIndex), scenes[groupIndex]!.map, 0, 4)));
      }
      pass.end();
      encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow: width * 4, rowsPerImage: height }, [width, height]);
    },
    async read() {
      await readback.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(readback.getMappedRange().slice(0));
      readback.unmap(); return bytes;
    },
    dispose() { for (const buffer of buffers) buffer.destroy(); texture.destroy(); depth.destroy(); },
  };
}
