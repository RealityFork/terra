import { createGltfMorphSkinPntSceneController, type GltfMorphSkinPntScenePose } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfGpuMorphSkinPntInstance, skinMorphPntAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');
const report = (message: string) => { result!.textContent = message; };
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
async function readBuffer(device: GPUDevice, source: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const readback = device.createBuffer({
    size: Math.ceil(size / 4) * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return readback.getMappedRange().slice(0);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}
async function readCenterPixel(device: GPUDevice, texture: GPUTexture, width: number): Promise<Uint8Array> {
  const rowBytes = 256;
  const readback = device.createBuffer({
    size: rowBytes * width,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow: rowBytes, rowsPerImage: width },
      { width, height: width },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(readback.getMappedRange());
    const offset = (Math.floor(width / 2) * rowBytes) + Math.floor(width / 2) * 4;
    return bytes.slice(offset, offset + 4);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}
function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string): number {
  assert(actual.length === expected.length, label + ' length mismatch');
  let max = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const delta = Math.abs(actual[i]! - expected[i]!);
    max = Math.max(max, delta);
    assert(Number.isFinite(delta) && delta < 4e-4, label + '[' + i + '] delta ' + delta);
  }
  return max;
}
function unpackVec4Xyz(data: Float32Array, vertexCount: number): Float32Array {
  const output = new Float32Array(vertexCount * 3);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    output.set(data.subarray(vertex * 4, vertex * 4 + 3), vertex * 3);
  }
  return output;
}
function createFloatBuffer(device: GPUDevice, label: string, values: Float32Array): GPUBuffer {
  const size = Math.max(4, Math.ceil(values.byteLength / 4) * 4);
  const buffer = device.createBuffer({
    label,
    size,
    usage: GPUBufferUsage.VERTEX,
    mappedAtCreation: true,
  });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  buffer.unmap();
  return buffer;
}
async function main(): Promise<void> {
  if (!navigator.gpu) { report('SKIP: WebGPU unavailable.'); return; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { report('SKIP: no WebGPU adapter.'); return; }
  const device = await adapter.requestDevice();
  let first: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>> | undefined;
  let second: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>> | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let uvBuffer: GPUBuffer | undefined;
  let normalTexture: GPUTexture | undefined;
  let target: GPUTexture | undefined;
  let imageResolution: Awaited<ReturnType<ReturnType<typeof parseSkinnedSceneGLB>['resolveTextureImages']>> | undefined;
  let controller: ReturnType<typeof createGltfMorphSkinPntSceneController> | undefined;
  try {
    const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true, overflowMorph: true });
    const imported = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
    assert(imported.meshInstances.length === 1, 'generated scene must have one selected skinned mesh instance');
    const sourcePrimitive = imported.meshInstances[0]!.primitives[0]!;
    assert(sourcePrimitive.texcoords0 !== null && sourcePrimitive.tangents !== null, 'generated GLB must import TEXCOORD_0 and base TANGENT');
    assert(sourcePrimitive.material.textures.normal?.texCoord === 0, 'generated material must reference a UV0 normal map');

    imageResolution = await imported.resolveTextureImages();
    const normalInfo = imageResolution.textures[0];
    assert(normalInfo && normalInfo.image.width === 1 && normalInfo.image.height === 1, 'generated GLB normal image must decode to 1x1');
    normalTexture = device.createTexture({
      label: 'generated GLB tangent-space +X normal map',
      size: [normalInfo.image.width, normalInfo.image.height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.copyExternalImageToTexture(
      { source: normalInfo.image },
      { texture: normalTexture },
      [normalInfo.image.width, normalInfo.image.height],
    );
    const normalSampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest' });
    const normalView = normalTexture.createView();

    const prepared = prepareGltfGpuMorphSkinPntGlb(
      glb,
      { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
    );
    assert(prepared.morph.targetCount === 2 && prepared.morph.indexCount === 3, 'generated adapter selection must retain two targets and triangle indices');
    controller = createGltfMorphSkinPntSceneController(glb, prepared);
    first = await createGltfGpuMorphSkinPntInstance(device, prepared);
    second = await createGltfGpuMorphSkinPntInstance(device, prepared);
    uvBuffer = createFloatBuffer(device, 'generated GLB UV0 stream', sourcePrimitive.texcoords0);

    const shader = device.createShaderModule({ code: `
      struct VertexOut {
        @builtin(position) clipPosition: vec4<f32>,
        @location(0) normal: vec3<f32>,
        @location(1) tangent: vec3<f32>,
        @location(2) handedness: f32,
        @location(3) uv: vec2<f32>,
      };
      @group(0) @binding(0) var normalMap: texture_2d<f32>;
      @group(0) @binding(1) var normalSampler: sampler;
      @vertex fn vs(
        @location(0) position: vec4<f32>,
        @location(1) normal: vec4<f32>,
        @location(2) uv: vec2<f32>,
        @location(3) tangent: vec4<f32>,
      ) -> VertexOut {
        var output: VertexOut;
        output.clipPosition = vec4<f32>(position.xyz, 1.0);
        output.normal = normal.xyz;
        output.tangent = tangent.xyz;
        output.handedness = tangent.w;
        output.uv = uv;
        return output;
      }
      @fragment fn fs(input: VertexOut) -> @location(0) vec4<f32> {
        let n = normalize(input.normal);
        let t = normalize(input.tangent - n * dot(n, input.tangent));
        let b = normalize(cross(n, t)) * input.handedness;
        let tangentNormal = textureSample(normalMap, normalSampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);
        let mapped = normalize(t * tangentNormal.x + b * tangentNormal.y + n * tangentNormal.z);
        return vec4<f32>(mapped * 0.5 + vec3<f32>(0.5), 1.0);
      }
    ` });
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 8, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x2' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 3, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const normalBindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: normalView },
        { binding: 1, resource: normalSampler },
      ],
    });

    const indexSize = prepared.morph.indices.byteLength;
    indexBuffer = device.createBuffer({
      label: 'generated morph-skin GLB indices',
      size: Math.max(4, Math.ceil(indexSize / 4) * 4),
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint8Array(indexBuffer.getMappedRange()).set(
      new Uint8Array(prepared.morph.indices.buffer, prepared.morph.indices.byteOffset, indexSize),
    );
    indexBuffer.unmap();
    target = device.createTexture({
      label: 'shared PNT normal-map fixture target',
      size: [32, 32, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const view = target.createView();

    const expectedAt = (pose: GltfMorphSkinPntScenePose) => ({
      weights: new Float32Array(pose.weights),
      jointMatrices: new Float32Array(pose.jointMatrices),
    });
    const renderSharedPose = (
      weights: Float32Array,
      jointMatrices: Float32Array,
      mutateInputsAfterBegin = false,
    ): { readonly weights: Float32Array; readonly jointMatrices: Float32Array } => {
      const weightSnapshot = new Float32Array(weights);
      const poseSnapshot = new Float32Array(jointMatrices);
      const frameA = first!.beginFrame(weights, jointMatrices);
      const frameB = second!.beginFrame(weights, jointMatrices);
      assert.throws(() => first!.beginFrame(weights, jointMatrices), /not reentrant/);
      if (mutateInputsAfterBegin) { weights.fill(77); jointMatrices.fill(0); }
      const encoder = device.createCommandEncoder({ label: 'two animated morph-skin instances in one shared encoder' });
      frameA.encode(encoder);
      frameB.encode(encoder);
      const pass = encoder.beginRenderPass({ colorAttachments: [{
        view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }] });
      const draw = (frame: typeof frameA) => {
        frame.draw(pass, (state, buffers) => {
          state.setPipeline(pipeline);
          state.setBindGroup(0, normalBindGroup);
          state.setVertexBuffer(0, buffers.positions);
          state.setVertexBuffer(1, buffers.normals);
          state.setVertexBuffer(2, uvBuffer!);
          state.setVertexBuffer(3, buffers.tangents);
          state.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
        });
      };
      draw(frameA);
      draw(frameB);
      pass.end();
      device.queue.submit([encoder.finish()]);
      frameA.commit();
      frameB.commit();
      return { weights: weightSnapshot, jointMatrices: poseSnapshot };
    };

    const pose0 = controller.selectClip(0);
    const initial = renderSharedPose(new Float32Array(pose0.weights), new Float32Array(pose0.jointMatrices));
    const centerPixel = await readCenterPixel(device, target, 32);
    assert(centerPixel[0]! > 210 && centerPixel[1]! < 180 && centerPixel[2]! < 180,
      'decoded +X normal map should shade the center toward red; got RGBA ' + [...centerPixel].join(','));

    let maxDelta = 0;
    const compareInstances = async (weights: ArrayLike<number>, jointMatrices: ArrayLike<number>, label: string): Promise<void> => {
      const expected = skinMorphPntAttributesCpu(prepared, weights, jointMatrices);
      for (const [instance, suffix] of [[first!, 'A'], [second!, 'B']] as const) {
        const positionsPacked = new Float32Array(await readBuffer(device, instance.drawBuffers.positions, prepared.morph.vertexCount * 16));
        const normalsPacked = new Float32Array(await readBuffer(device, instance.drawBuffers.normals, prepared.morph.vertexCount * 16));
        const tangents = new Float32Array(await readBuffer(device, instance.drawBuffers.tangents, prepared.morph.vertexCount * 16));
        maxDelta = Math.max(
          maxDelta,
          compare(unpackVec4Xyz(positionsPacked, prepared.morph.vertexCount), expected.positions, label + ' ' + suffix + ' positions'),
          compare(unpackVec4Xyz(normalsPacked, prepared.morph.vertexCount), expected.normals, label + ' ' + suffix + ' normals'),
          compare(tangents, expected.tangents, label + ' ' + suffix + ' tangents'),
        );
        const args = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
        assert(args[0] === 3 && args[1] === 1, label + ' ' + suffix + ' valid frame must write indirect instanceCount=1');
      }
    };

    await compareInstances(initial.weights, initial.jointMatrices, 't=0');
    const poseHalf = controller.sample(0.5);
    const half = expectedAt(poseHalf);
    const halfSnapshot = renderSharedPose(half.weights, half.jointMatrices, true);
    await compareInstances(halfSnapshot.weights, halfSnapshot.jointMatrices, 't=0.5');
    const poseOne = controller.sample(1);
    const full = expectedAt(poseOne);
    const fullSnapshot = renderSharedPose(full.weights, full.jointMatrices);
    await compareInstances(fullSnapshot.weights, fullSnapshot.jointMatrices, 't=1');
    assert(maxDelta < 4e-4, 'animated normal-map GLB P/N/T parity exceeded tolerance');

    // Invalid morph arithmetic suppresses both indirect draws, followed by a valid recovery frame.
    const invalidWeights = new Float32Array([2, 0]);
    renderSharedPose(invalidWeights, new Float32Array(fullSnapshot.jointMatrices));
    for (const instance of [first!, second!]) {
      const args = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
      assert(args[0] === 3 && args[1] === 0, 'invalid morph status must suppress the complete indirect draw');
    }
    const recovery = renderSharedPose(new Float32Array(fullSnapshot.weights), new Float32Array(fullSnapshot.jointMatrices));
    await compareInstances(recovery.weights, recovery.jointMatrices, 'recovery t=1');
    report('PASS: animated normal-map GLB (P/N/T + UV0) rendered with one shared encoder per frame; embedded +X normal texture affected the center pixel; t=0.5 and t=1 outputs matched CPU (max delta ' +
      maxDelta.toExponential(3) + '). Invalid morph suppressed both draws; recovery passed. Setup-only readback.');
  } finally {
    controller?.dispose();
    imageResolution?.dispose();
    first?.dispose();
    second?.dispose();
    indexBuffer?.destroy();
    uvBuffer?.destroy();
    normalTexture?.destroy();
    target?.destroy();
    device.destroy();
  }
}
void main().catch((error: unknown) => report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error))));
