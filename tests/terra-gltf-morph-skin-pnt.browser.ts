import {
  prepareGltfGpuMorphSkinPntGlb,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  createGltfGpuMorphSkinPntInstance,
  skinMorphPntAttributesCpu,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { buildMorphSkinPntGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-fixture.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');

function report(message: string): void {
  result!.textContent = message;
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function matrixZ(degrees: 90 | -90, tx = 0, ty = 0): number[] {
  const positive = degrees === 90;
  return [
    0, positive ? 1 : -1, 0, 0,
    positive ? -1 : 1, 0, 0, 0,
    0, 0, 1, 0,
    tx, ty, 0, 1,
  ];
}

async function readBuffer(
  device: GPUDevice,
  source: GPUBuffer,
  size: number,
): Promise<ArrayBuffer> {
  const readback = device.createBuffer({
    label: 'setup-only morph-skin readback',
    size: Math.ceil(size / 4) * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder({ label: 'setup-only morph-skin readback' });
  encoder.copyBufferToBuffer(source, 0, readback, 0, size);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const copy = readback.getMappedRange().slice(0);
  readback.unmap();
  readback.destroy();
  return copy;
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 3e-4): number {
  assert(actual.length === expected.length, label + ' length mismatch ' + actual.length + ' vs ' + expected.length);
  let maximum = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const difference = Math.abs(actual[index]! - expected[index]!);
    if (difference > maximum) maximum = difference;
    assert(Number.isFinite(difference) && difference <= epsilon, label + '[' + index + '] delta ' + difference);
  }
  return maximum;
}

async function main(): Promise<void> {
  if (!navigator.gpu) {
    report('SKIP: WebGPU is unavailable.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    report('SKIP: no WebGPU adapter is available.');
    return;
  }
  const device = await adapter.requestDevice();
  let instance: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>> | undefined;
  let tangentFailureInstance: Awaited<ReturnType<typeof createGltfGpuMorphSkinPntInstance>> | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let target: GPUTexture | undefined;
  try {
    const glb = buildMorphSkinPntGlb({ twoJointBlend: true, overflowMorph: true });
    const prepared = prepareGltfGpuMorphSkinPntGlb(
      glb,
      { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
    );
    instance = await createGltfGpuMorphSkinPntInstance(device, prepared);
    assert(instance.vertexCount === 3 && instance.targetCount === 2, 'unexpected prepared vertex/target count');

    const vertex = device.createShaderModule({ code: `
      struct Out { @builtin(position) position: vec4<f32>, @location(0) normal: vec3<f32> };
      @vertex fn vs(
        @location(0) position: vec4<f32>,
        @location(1) normal: vec4<f32>,
        @location(2) tangent: vec4<f32>,
      ) -> Out {
        var out: Out;
        out.position = vec4<f32>(position.xyz, 1.0);
        out.normal = normalize(normal.xyz + tangent.xyz * 0.0001);
        return out;
      }
      @fragment fn fs(input: Out) -> @location(0) vec4<f32> {
        return vec4<f32>(input.normal * 0.5 + vec3<f32>(0.5), 1.0);
      }
    ` });
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: vertex,
        entryPoint: 'vs',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module: vertex, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
    });
    const indexBytes = prepared.morph.indices.byteLength;
    indexBuffer = device.createBuffer({
      label: 'morph-skin GLB indices',
      size: Math.max(4, Math.ceil(indexBytes / 4) * 4),
      usage: GPUBufferUsage.INDEX,
      mappedAtCreation: true,
    });
    new Uint8Array(indexBuffer.getMappedRange()).set(
      new Uint8Array(prepared.morph.indices.buffer, prepared.morph.indices.byteOffset, indexBytes),
    );
    indexBuffer.unmap();
    target = device.createTexture({
      size: [32, 32, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const view = target.createView();
    const draw = (buffers: typeof instance.drawBuffers) => {
      const pass: GPURenderPassDescriptor = {
        colorAttachments: [{
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      };
      instance!.submitFrame(
        activeWeights,
        activePose,
        pass,
        (setup, outputs) => {
          setup.setPipeline(pipeline);
          setup.setVertexBuffer(0, outputs.positions);
          setup.setVertexBuffer(1, outputs.normals);
          setup.setVertexBuffer(2, outputs.tangents);
          setup.setIndexBuffer(indexBuffer!, prepared.morph.indexFormat);
          setup.setViewport(0, 0, 32, 32, 0, 1);
          setup.setScissorRect(0, 0, 32, 32);
        },
      );
    };
    let activeWeights = new Float32Array([0.5, 0.75]);
    let activePose = new Float32Array([...matrixZ(90, 2, 0), ...matrixZ(-90)]);

    const poses = [
      { weights: [0, 0.75], pose: new Float32Array([...matrixZ(90, 2, 0), ...matrixZ(-90)]) },
      { weights: [0, 1], pose: new Float32Array([...matrixZ(90, 0, 1), ...matrixZ(-90, 0, -1)]) },
    ];
    let maxDelta = 0;
    for (const sample of poses) {
      activeWeights = new Float32Array(sample.weights);
      activePose = new Float32Array(sample.pose);
      draw(instance.drawBuffers);
      // Mutating caller-owned inputs after submitFrame must not change this queued frame.
      activeWeights.fill(99);
      activePose.fill(0);
      const expected = skinMorphPntAttributesCpu(prepared, sample.weights, sample.pose);
      const positionsBytes = await readBuffer(device, instance.drawBuffers.positions, 3 * 16);
      const normalsBytes = await readBuffer(device, instance.drawBuffers.normals, 3 * 16);
      const tangentsBytes = await readBuffer(device, instance.drawBuffers.tangents, 3 * 16);
      const indirectBytes = await readBuffer(device, instance.indirectArgsBuffer, 20);
      const packed = (buffer: ArrayBuffer) => new Float32Array(buffer);
      const actualPositions4 = packed(positionsBytes);
      const actualNormals4 = packed(normalsBytes);
      const actualTangents4 = packed(tangentsBytes);
      const actualPositions = new Float32Array(9);
      const actualNormals = new Float32Array(9);
      for (let i = 0; i < 3; i += 1) {
        actualPositions.set(actualPositions4.subarray(i * 4, i * 4 + 3), i * 3);
        actualNormals.set(actualNormals4.subarray(i * 4, i * 4 + 3), i * 3);
      }
      maxDelta = Math.max(
        maxDelta,
        compare(actualPositions, expected.positions, 'GPU positions'),
        compare(actualNormals, expected.normals, 'GPU normals'),
        compare(actualTangents4, expected.tangents, 'GPU tangents'),
      );
      const indirect = new Uint32Array(indirectBytes);
      assert(indirect[0] === 3 && indirect[1] === 1, 'valid frame must produce one indexed instance');
    }
    const pixelBuffer = device.createBuffer({
      size: 32 * 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const pixelEncoder = device.createCommandEncoder();
    pixelEncoder.copyTextureToBuffer(
      { texture: target },
      { buffer: pixelBuffer, bytesPerRow: 256, rowsPerImage: 32 },
      [32, 32, 1],
    );
    device.queue.submit([pixelEncoder.finish()]);
    await pixelBuffer.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(pixelBuffer.getMappedRange());
    let coveredPixels = 0;
    for (let pixel = 0; pixel < 32 * 32; pixel += 1) {
      const at = Math.floor(pixel / 32) * 256 + (pixel % 32) * 4;
      if (pixels[at]! > 48 || pixels[at + 1]! > 48 || pixels[at + 2]! > 48) coveredPixels += 1;
    }
    assert(coveredPixels > 0, 'valid morphed and skinned triangle should shade pixels');
    pixelBuffer.unmap();
    pixelBuffer.destroy();

    // Overflow in one morphed vertex must suppress the complete draw in this frame.
    activeWeights = new Float32Array([2, 0]);
    activePose = poses[1]!.pose;
    draw(instance.drawBuffers);
    const failedArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(failedArgs[0] === 3 && failedArgs[1] === 0, 'bad morph output must suppress the whole indexed draw');

    // A valid pose after the failed one must rewrite the indirect arguments and render again.
    activeWeights = new Float32Array([0, 0]);
    draw(instance.drawBuffers);
    const recoveredArgs = new Uint32Array(await readBuffer(device, instance.indirectArgsBuffer, 20));
    assert(recoveredArgs[0] === 3 && recoveredArgs[1] === 1, 'valid recovery frame must re-enable the draw');

    // A separate GLB makes only the tangent orthogonalization stage invalid:
    // morphed normal becomes parallel to the base tangent, so PN succeeds but the
    // tangent status must still suppress the shared indirect draw.
    const tangentPrepared = prepareGltfGpuMorphSkinPntGlb(
      buildMorphSkinPntGlb({ tangentFailureMorph: true }),
      { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
    );
    tangentFailureInstance = await createGltfGpuMorphSkinPntInstance(device, tangentPrepared);
    const tangentPass: GPURenderPassDescriptor = {
      colorAttachments: [{
        view,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    };
    tangentFailureInstance.submitFrame(
      [1, 0],
      new Float32Array(matrixZ(90)),
      tangentPass,
      (setup, outputs) => {
        setup.setPipeline(pipeline);
        setup.setVertexBuffer(0, outputs.positions);
        setup.setVertexBuffer(1, outputs.normals);
        setup.setVertexBuffer(2, outputs.tangents);
        setup.setIndexBuffer(indexBuffer!, tangentPrepared.morph.indexFormat);
        setup.setViewport(0, 0, 32, 32, 0, 1);
        setup.setScissorRect(0, 0, 32, 32);
      },
    );
    const tangentFailureArgs = new Uint32Array(await readBuffer(device, tangentFailureInstance.indirectArgsBuffer, 20));
    assert(tangentFailureArgs[0] === 3 && tangentFailureArgs[1] === 0, 'tangent-stage failure must suppress the draw');

    // Invalid weights fail before encoding/submission.
    
    let rejected = false;
    try {
      instance.submitFrame([Number.NaN, 0], poses[1]!.pose, {
        colorAttachments: [{
          view,
          loadOp: 'clear',
          storeOp: 'store',
        }],
      }, () => {});
    } catch { rejected = true; }
    assert(rejected, 'non-finite morph weight should be rejected');
    report('PASS: actual GLB → morph → skin P/N/T → indirect render. Two weight/pose frames matched CPU; max delta ' +
      maxDelta.toExponential(3) + '. Setup-only readback verified outputs and pixels; overflow suppressed the draw and recovery re-enabled it. ' +
      'Invalid weights rejected before submit; no viewer integration.');
  } finally {
    tangentFailureInstance?.dispose();
    instance?.dispose();
    indexBuffer?.destroy();
    target?.destroy();
    device.destroy();
  }
}

void main().catch((error: unknown) => {
  report('FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error)));
});
