import { computeSsaoReference, type SsaoInput, type SsaoOptions } from '../../../src/terra/postprocess/ssao.ts';
import { terraSsaoComputeShader } from '../../../src/terra/postprocess/ssao-shader.ts';

const canvasElement = document.querySelector<HTMLCanvasElement>('#ssao-canvas');
const resultElement = document.querySelector<HTMLPreElement>('#ssao-result');
if (!canvasElement || !resultElement) throw new Error('SSAO fixture page is missing its canvas or result element.');
const canvas: HTMLCanvasElement = canvasElement;
const result: HTMLPreElement = resultElement;

const WIDTH = 32;
const HEIGHT = 24;
const PIXELS = WIDTH * HEIGHT;
const projection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -1 / 9, 0,
  0, 0, -1 / 9, 1,
]);
const inverseProjection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -9, 0,
  0, 0, -1, 1,
]);
const normalXYZ = new Float32Array(PIXELS * 3);
const tiltedNormalXYZ = new Float32Array(PIXELS * 3);
const zeroNormalXYZ = new Float32Array(PIXELS * 3);
for (let pixel = 0; pixel < PIXELS; pixel += 1) {
  normalXYZ.set([0, 0, 1], pixel * 3);
  tiltedNormalXYZ.set([0.35, 0, Math.sqrt(1 - 0.35 * 0.35)], pixel * 3);
}
const flatDepth = new Float32Array(PIXELS).fill(4 / 9); // View-space z = -5.
const emptyDepth = new Float32Array(PIXELS).fill(1);
const occluderDepth = flatDepth.slice();
occluderDepth[12 * WIDTH + 21] = 3.3 / 9; // A one-pixel foreground patch at view z=-4.3.

function makeInput(
  depth: Float32Array,
  selectedProjection: Float32Array = projection,
  selectedInverseProjection: Float32Array = inverseProjection,
  normals: Float32Array = normalXYZ,
): SsaoInput {
  return { width: WIDTH, height: HEIGHT, depth, normals, projection: selectedProjection, inverseProjection: selectedInverseProjection };
}

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const gpuResources: GPUBuffer[] = [];
  let disposed = false;
  device.addEventListener('uncapturederror', (event) => {
    const gpuEvent = event as GPUUncapturedErrorEvent;
    result.textContent += '\nFAIL uncaptured GPU error: ' + gpuEvent.error.message;
  });
  void device.lost.then((info) => {
    if (!disposed) result.textContent += `\nFAIL device lost (${info.reason}): ${info.message}`;
  });

  try {
    const depthBuffer = device.createBuffer({
      label: 'SSAO fixture depth input',
      size: PIXELS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const normal4 = new Float32Array(PIXELS * 4);
    for (let pixel = 0; pixel < PIXELS; pixel += 1) normal4.set([0, 0, 1, 0], pixel * 4);
    const normalBuffer = device.createBuffer({
      label: 'SSAO fixture view normals',
      size: normal4.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const aoBuffer = device.createBuffer({
      label: 'SSAO fixture output',
      size: PIXELS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readbackBuffer = device.createBuffer({
      label: 'SSAO fixture output readback',
      size: PIXELS * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const uniformBuffer = device.createBuffer({
      label: 'SSAO matrices and parameters',
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    gpuResources.push(depthBuffer, normalBuffer, aoBuffer, readbackBuffer, uniformBuffer);
    device.queue.writeBuffer(normalBuffer, 0, normal4);

    const bindGroupLayout = device.createBindGroupLayout({
      label: 'SSAO compute inputs and output',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: 144 } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: PIXELS * 4 } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: normal4.byteLength } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage', minBindingSize: PIXELS * 4 } },
      ],
    });
    const module = device.createShaderModule({ label: 'Terra SSAO compute prototype', code: terraSsaoComputeShader });
    const compilationPromise = module.getCompilationInfo();
    device.pushErrorScope('validation');
    const pipeline = device.createComputePipeline({
      label: 'Terra SSAO 8-tap compute',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
      compute: { module, entryPoint: 'main' },
    });
    const pipelineValidationPromise = device.popErrorScope();
    const [compilation, pipelineError] = await Promise.all([compilationPromise, pipelineValidationPromise]);
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) throw new Error(shaderErrors.map((message) => message.message).join('\n'));
    if (pipelineError) throw new Error('SSAO pipeline validation failed: ' + pipelineError.message);
    const bindGroup = device.createBindGroup({
      label: 'SSAO fixture buffers',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: depthBuffer } },
        { binding: 2, resource: { buffer: normalBuffer } },
        { binding: 3, resource: { buffer: aoBuffer } },
      ],
    });

    const cases: readonly { name: string; depth: Float32Array; normals?: Float32Array; options: SsaoOptions }[] = [
      { name: 'empty/background', depth: emptyDepth, normals: zeroNormalXYZ, options: { radius: 0.75, bias: 0.02 } },
      { name: 'flat surface', depth: flatDepth, options: { radius: 0.75, bias: 0.02 } },
      { name: 'near occluder', depth: occluderDepth, options: { radius: 0.75, bias: 0.02 } },
      { name: 'smaller radius', depth: occluderDepth, options: { radius: 0.2, bias: 0.02 } },
      { name: 'larger bias', depth: occluderDepth, options: { radius: 0.75, bias: 0.2 } },
      { name: 'angled normal', depth: occluderDepth, normals: tiltedNormalXYZ, options: { radius: 0.75, bias: 0.02 } },
    ];
    let displayAo: Float32Array | undefined;
    let centerOccluded = 1;
    let centerSmallRadius = 1;
    let centerLargeBias = 1;
    const center = 12 * WIDTH + 15;
    const lines: string[] = [];
    for (const testCase of cases) {
      const caseNormals = testCase.normals ?? normalXYZ;
      const input = makeInput(testCase.depth, projection, inverseProjection, caseNormals);
      const cpu = computeSsaoReference(input, testCase.options);
      const normal4 = new Float32Array(PIXELS * 4);
      for (let pixel = 0; pixel < PIXELS; pixel += 1) {
        normal4.set([caseNormals[pixel * 3]!, caseNormals[pixel * 3 + 1]!, caseNormals[pixel * 3 + 2]!, 0], pixel * 4);
      }
      const uniform = new Float32Array(36);
      uniform.set(projection, 0);
      uniform.set(inverseProjection, 16);
      uniform.set([WIDTH, HEIGHT, testCase.options.radius, testCase.options.bias], 32);
      device.queue.writeBuffer(normalBuffer, 0, normal4);
      device.queue.writeBuffer(depthBuffer, 0, testCase.depth.buffer as ArrayBuffer, testCase.depth.byteOffset, testCase.depth.byteLength);
      device.queue.writeBuffer(uniformBuffer, 0, uniform);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: 'SSAO fixture dispatch/readback' });
      const pass = encoder.beginComputePass({ label: testCase.name });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
      pass.end();
      encoder.copyBufferToBuffer(aoBuffer, 0, readbackBuffer, 0, PIXELS * 4);
      device.queue.submit([encoder.finish()]);
      const dispatchValidation = await device.popErrorScope();
      if (dispatchValidation) throw new Error(testCase.name + ' dispatch validation failed: ' + dispatchValidation.message);
      await readbackBuffer.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readbackBuffer.getMappedRange()).slice();
      readbackBuffer.unmap();
      let maxDelta = 0;
      for (let pixel = 0; pixel < PIXELS; pixel += 1) {
        const delta = Math.abs(gpu[pixel]! - cpu[pixel]!);
        maxDelta = Math.max(maxDelta, delta);
        if (!Number.isFinite(gpu[pixel]!) || gpu[pixel]! < 0 || gpu[pixel]! > 1 ||
            delta > 2e-5) {
          throw new Error(`${testCase.name} GPU/CPU mismatch at ${pixel}: GPU=${gpu[pixel]}, CPU=${cpu[pixel]}, delta=${delta}`);
        }
      }
      if (testCase.name === 'near occluder') { centerOccluded = gpu[center]!; displayAo = gpu; }
      if (testCase.name === 'smaller radius') centerSmallRadius = gpu[center]!;
      if (testCase.name === 'larger bias') centerLargeBias = gpu[center]!;
      lines.push(`PASS ${testCase.name}: center AO=${gpu[center]!.toFixed(3)}, max CPU/GPU delta=${maxDelta.toExponential(1)}`);
    }

    // Standard finite-far right-handed perspective projection, view direction -Z, depth range 0..1.
    const near = 1;
    const far = 20;
    const focal = 1 / Math.tan(Math.PI / 6);
    const aspect = WIDTH / HEIGHT;
    const a = far / (near - far);
    const b = (near * far) / (near - far);
    const perspectiveProjection = new Float32Array([
      focal / aspect, 0, 0, 0,
      0, focal, 0, 0,
      0, 0, a, -1,
      0, 0, b, 0,
    ]);
    const perspectiveInverse = new Float32Array([
      aspect / focal, 0, 0, 0,
      0, 1 / focal, 0, 0,
      0, 0, 0, 1 / b,
      0, 0, -1, a / b,
    ]);
    // Independently construct ZO depth from clip z/w for known view-space z.
    const depthFromViewZ = (viewZ: number): number => far / (far - near) * (1 - near / -viewZ);
    const perspectiveFlat = new Float32Array(PIXELS).fill(depthFromViewZ(-5));
    const perspectiveEmpty = new Float32Array(PIXELS).fill(1);
    const perspectiveOccluder = perspectiveFlat.slice();
    for (let y = 9; y <= 15; y += 1) {
      for (let x = 17; x <= 22; x += 1) perspectiveOccluder[y * WIDTH + x] = depthFromViewZ(-4.3);
    }
    const perspectiveCases = [
      { name: 'perspective empty/background', depth: perspectiveEmpty, normals: zeroNormalXYZ, options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective flat z=-5', depth: perspectiveFlat, normals: normalXYZ, options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective near occluder z=-4.3', depth: perspectiveOccluder, normals: normalXYZ, options: { radius: 0.75, bias: 0.02 } },
      { name: 'perspective smaller radius', depth: perspectiveOccluder, normals: normalXYZ, options: { radius: 0.2, bias: 0.02 } },
      { name: 'perspective larger bias', depth: perspectiveOccluder, normals: normalXYZ, options: { radius: 0.75, bias: 0.2 } },
      { name: 'perspective angled normal', depth: perspectiveOccluder, normals: tiltedNormalXYZ, options: { radius: 0.75, bias: 0.02 } },
    ] as const;
    const perspectiveCenter = 12 * WIDTH + 16;
    let perspectiveOccluded = 1;
    let perspectiveSmallRadius = 1;
    let perspectiveLargeBias = 1;
    let perspectiveEmptyAo = 0;
    for (const testCase of perspectiveCases) {
      const input = makeInput(testCase.depth, perspectiveProjection, perspectiveInverse, testCase.normals);
      const cpu = computeSsaoReference(input, testCase.options);
      const packedNormals = new Float32Array(PIXELS * 4);
      for (let pixel = 0; pixel < PIXELS; pixel += 1) {
        packedNormals.set([
          testCase.normals[pixel * 3]!,
          testCase.normals[pixel * 3 + 1]!,
          testCase.normals[pixel * 3 + 2]!,
          0,
        ], pixel * 4);
      }
      const uniform = new Float32Array(36);
      uniform.set(perspectiveProjection, 0);
      uniform.set(perspectiveInverse, 16);
      uniform.set([WIDTH, HEIGHT, testCase.options.radius, testCase.options.bias], 32);
      device.queue.writeBuffer(normalBuffer, 0, packedNormals);
      device.queue.writeBuffer(depthBuffer, 0, testCase.depth.buffer as ArrayBuffer, testCase.depth.byteOffset, testCase.depth.byteLength);
      device.queue.writeBuffer(uniformBuffer, 0, uniform);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: testCase.name + ' dispatch/readback' });
      const pass = encoder.beginComputePass({ label: testCase.name });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(WIDTH / 8), Math.ceil(HEIGHT / 8));
      pass.end();
      encoder.copyBufferToBuffer(aoBuffer, 0, readbackBuffer, 0, PIXELS * 4);
      device.queue.submit([encoder.finish()]);
      const validationError = await device.popErrorScope();
      if (validationError) throw new Error(testCase.name + ' validation failed: ' + validationError.message);
      await readbackBuffer.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readbackBuffer.getMappedRange()).slice();
      readbackBuffer.unmap();
      let maxDelta = 0;
      for (let pixel = 0; pixel < PIXELS; pixel += 1) {
        const delta = Math.abs(gpu[pixel]! - cpu[pixel]!);
        maxDelta = Math.max(maxDelta, delta);
        if (!Number.isFinite(gpu[pixel]!) || gpu[pixel]! < 0 || gpu[pixel]! > 1 || delta > 2e-5) {
          throw new Error(`${testCase.name} GPU/CPU mismatch at ${pixel}: GPU=${gpu[pixel]}, CPU=${cpu[pixel]}, delta=${delta}`);
        }
      }
      if (testCase.name === 'perspective empty/background') perspectiveEmptyAo = gpu[perspectiveCenter]!;
      if (testCase.name === 'perspective near occluder z=-4.3') perspectiveOccluded = gpu[perspectiveCenter]!;
      if (testCase.name === 'perspective smaller radius') perspectiveSmallRadius = gpu[perspectiveCenter]!;
      if (testCase.name === 'perspective larger bias') perspectiveLargeBias = gpu[perspectiveCenter]!;
      if (testCase.name === 'perspective flat z=-5' && Math.abs(gpu[perspectiveCenter]! - 1) > 1e-5) {
        throw new Error('Perspective flat plane unexpectedly darkened.');
      }
      lines.push(`PASS ${testCase.name}: center AO=${gpu[perspectiveCenter]!.toFixed(3)}, max CPU/GPU delta=${maxDelta.toExponential(1)}`);
    }
    assert(perspectiveEmptyAo === 1, 'Perspective background should remain unoccluded.');
    assert(perspectiveOccluded < 0.99, 'Perspective foreground patch did not reduce AO.');
    assert(perspectiveSmallRadius > perspectiveOccluded, 'Reducing perspective radius did not reduce occlusion.');
    assert(perspectiveLargeBias > perspectiveOccluded, 'Increasing perspective bias did not reduce occlusion.');
    assert(Math.abs(centerOccluded - 1) > 0.01, 'The nearby foreground patch did not reduce AO at the receiver.');
    assert(centerSmallRadius > centerOccluded, 'Reducing radius did not reduce occlusion.');
    assert(centerLargeBias > centerOccluded, 'Increasing bias did not reduce occlusion.');
    assert(displayAo !== undefined, 'No GPU AO output was retained.');
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Could not acquire 2D canvas context for AO preview.');
    const image = context.createImageData(WIDTH, HEIGHT);
    for (let pixel = 0; pixel < PIXELS; pixel += 1) {
      const value = Math.round(displayAo[pixel]! * 255);
      image.data.set([value, value, value, 255], pixel * 4);
    }
    context.putImageData(image, 0, 0);
    lines.unshift('PASS WebGPU readback matches deterministic CPU reference; Z uses WebGPU [0,1].');
    lines.push('PASS radius and bias change the measured receiver AO; background and screen-edge taps are ignored.');
    result.textContent = lines.join('\n');
  } finally {
    for (const resource of gpuResources) resource.destroy();
    disposed = true;
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  result.textContent = 'FAIL ' + (error instanceof Error ? error.stack ?? error.message : String(error));
});
