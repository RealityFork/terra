import {
  createTerraEnvironmentGenerationWorker,
  normalizeTerraEnvironmentYawRadians,
  type TerraEnvironmentGenerationResult,
} from '../../../src/terra/lighting/environment/environment-generation-worker.ts';
import { createTerraSpecularIblGpuResources, type TerraSpecularIblGpuResources } from '../../../src/terra/lighting/environment/specular-ibl-gpu.ts';
import { evaluateSpecularSplitSum } from '../../../src/terra/lighting/environment/specular-ibl.ts';
import { evaluateDiffuseIrradianceSH, projectDiffuseEnvironmentSH } from '../../../src/terra/lighting/environment/diffuse-ibl.ts';
import { decodeTerraRgbe } from '../../../src/terra/lighting/environment/rgbe.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../../../src/terra/lighting/environment/radiance-color.ts';
import { rotateTerraSpecularReflectionForEnvironmentYaw, withTerraSpecularIbl } from '../../../src/terra/lighting/environment/specular-ibl-shader.ts';
import { terraViewerShader } from '../../../src/terra/viewer/materials/viewer-shader.ts';

function fail(message: string): never {
  throw new Error(message);
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) fail(message);
}

function assertClose(actual: number, expected: number, tolerance: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    fail(label + ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
  }
}

function encodeTinyRadianceHdr(): Uint8Array {
  const width = 8;
  const height = 4;
  const header = new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n',
  );
  const rows: number[] = [];
  for (let y = 0; y < height; y += 1) {
    const pixels: Array<[number, number, number, number]> = [];
    for (let x = 0; x < width; x += 1) {
      // +X samples columns 3–4 as green=1; +Z samples columns 5–6 as green=2.
      // Other longitudes retain a small green floor. Radiance green converts to
      // negative linear-sRGB red, which lets the composed shader's final clamp
      // and the unclamped fixture probe be checked independently.
      if (x === 3 || x === 4) pixels.push([0, 128, 0, 129]);
      else if (x === 5 || x === 6) pixels.push([0, 128, 0, 130]);
      else pixels.push([0, 16, 0, 129]);
    }
    rows.push(2, 2, 0, width);
    for (let channel = 0; channel < 4; channel += 1) {
      rows.push(width);
      for (const pixel of pixels) rows.push(pixel[channel]!);
    }
  }
  return new Uint8Array([...header, ...rows]);
}

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function createFullscreenVertices(): Float32Array {
  const normal = 1 / Math.sqrt(2);
  return new Float32Array([
    // position xyz, normal xyz, uv, tangent xyzw, color rgba (viewer 64-byte layout)
    -1, -1, 0, normal, 0, normal, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1,
     3, -1, 0, normal, 0, normal, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1,
    -1,  3, 0, normal, 0, normal, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1,
  ]);
}

function makePipeline(
  device: GPUDevice,
  shaderSource: string,
  sceneLayout: GPUBindGroupLayout,
  materialLayout: GPUBindGroupLayout,
  modelLayout: GPUBindGroupLayout,
  emptyLayout: GPUBindGroupLayout,
): GPURenderPipeline {
  const module = device.createShaderModule({ label: 'environment generation E2E composed viewer WGSL', code: shaderSource });
  const pipeline = device.createRenderPipeline({
    label: 'environment generation E2E composed viewer pipeline',
    layout: device.createPipelineLayout({
      bindGroupLayouts: [sceneLayout, materialLayout, modelLayout, emptyLayout],
    }),
    vertex: {
      module,
      entryPoint: 'vertexMain',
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
    fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
  });
  return pipeline;
}

function createTexture(
  device: GPUDevice,
  color: readonly [number, number, number, number],
  owned: GPUTexture[],
): { readonly view: GPUTextureView; readonly sampler: GPUSampler } {
  const texture = device.createTexture({
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  owned.push(texture);
  device.queue.writeTexture(
    { texture },
    new Uint8Array(color.map((value) => Math.round(value * 255))),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  return {
    view: texture.createView(),
    sampler: device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' }),
  };
}

async function readPixel(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  groups: readonly GPUBindGroup[],
  vertexBuffer: GPUBuffer,
  target: GPUTexture,
  controls: GPUBuffer,
  yaw: number,
  owned: GPUBuffer[],
  specularEnabled = true,
): Promise<[number, number, number, number]> {
  const controlValues = new Float32Array([specularEnabled ? 1 : 0, yaw, 1, 0]);
  device.queue.writeBuffer(controls, 0, controlValues.buffer as ArrayBuffer);
  const readback = device.createBuffer({
    label: 'environment generation E2E rgba16float readback',
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  owned.push(readback);
  const encoder = device.createCommandEncoder({ label: 'environment generation E2E render/readback' });
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: target.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
  });
  pass.setPipeline(pipeline);
  for (let group = 0; group < groups.length; group += 1) pass.setBindGroup(group, groups[group]!);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(readback.getMappedRange());
  const result: [number, number, number, number] = [
    halfToFloat(words[0]!),
    halfToFloat(words[1]!),
    halfToFloat(words[2]!),
    halfToFloat(words[3]!),
  ];
  readback.unmap();
  return result;
}

function validateMetadata(result: TerraEnvironmentGenerationResult): void {
  assert(result.type === 'result', 'Worker response must be a result.');
  assert(result.generation === result.requestId, 'Request id and generation must match this one-inflight fixture.');
  assert(result.width === 8 && result.height === 4, 'Worker dimensions must match encoded HDR.');
  assert(result.yawRadians === normalizeTerraEnvironmentYawRadians(Math.PI / 2), 'Worker result must expose the shared canonical yaw.');
  assert(result.sourceColorSpace === 'Radiance-standard-RGB', 'Source color space tag must identify Radiance RGB.');
  assert(result.specularColorSpace === 'Radiance-standard-RGB', 'Specular cube must remain raw Radiance RGB.');
  assert(result.diffuseColorSpace === 'linear-sRGB', 'SH coefficients must be linear-sRGB.');
  assert(
    result.colorTransformId === 'radiance-standard-rgb-to-linear-srgb-preserve-xyz-no-adaptation-v1',
    'Worker transform metadata must match the composed shader transform.',
  );
  assert(result.diffuseCoefficients.length === 27, 'Expected nine RGB SH coefficients.');
  assert(
    result.diffuseCoefficients.some((value) => value < -1e-5),
    'Saturated Radiance green must retain a signed negative linear-sRGB SH coefficient.',
  );
  for (const value of result.diffuseCoefficients) assert(Number.isFinite(value), 'SH coefficients must be finite.');
  assert(result.specular.prefilter.levels.length === 2, 'The fixture profile must produce two cube mips.');
  assert(result.specular.prefilter.levels.every((level) => level.faces.length === 6), 'Cube must contain all six faces per mip.');
}

async function run(): Promise<void> {
  const status = document.querySelector<HTMLPreElement>('#result');
  if (!status) throw new Error('Missing #result.');
  const lines: string[] = ['Running encoded HDR → module Worker → GPU upload → viewer WGSL probe…'];
  status.textContent = lines.join('\n');
  const workers = createTerraEnvironmentGenerationWorker();
  const textures: GPUTexture[] = [];
  const buffers: GPUBuffer[] = [];
  const miscResources: Array<{ destroy(): void }> = [];
  let uploaded: TerraSpecularIblGpuResources | undefined;
  let device: GPUDevice | undefined;
  let expectedDeviceDestroy = false;
  const gpuErrors: string[] = [];
  try {
    assert(navigator.gpu, 'WebGPU is unavailable.');
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'No WebGPU adapter is available.');
    device = await adapter.requestDevice();
    device.addEventListener('uncapturederror', (event) => {
      gpuErrors.push((event as GPUUncapturedErrorEvent).error.message);
    });
    void device.lost.then((info) => {
      if (!expectedDeviceDestroy) gpuErrors.push('Device lost: ' + info.message);
    });
    const hdrBytes = encodeTinyRadianceHdr();
    const hdrCopy = hdrBytes.slice();
    const result = await workers.prepare({
      hdr: hdrBytes,
      yawRadians: Math.PI / 2,
      prefilter: { faceSize: 3, sampleCount: 8, mipCount: 2 },
      lut: { width: 8, height: 8, sampleCount: 32 },
    });
    assertDeepBytesEqual(hdrBytes, hdrCopy, 'Worker must not detach or alter caller HDR bytes.');
    validateMetadata(result);
    const decodedOracle = decodeTerraRgbe(hdrBytes);
    const radianceShOracle = projectDiffuseEnvironmentSH(decodedOracle.pixels, decodedOracle.width, decodedOracle.height, {
      yawRadians: result.yawRadians,
    });
    const linearSrgbShOracle = convertRadianceStandardRgbToLinearSrgb(radianceShOracle.coefficients);
    for (let index = 0; index < linearSrgbShOracle.length; index += 1) {
      assertClose(result.diffuseCoefficients[index]!, linearSrgbShOracle[index]!, 2e-5, 'Worker SH CPU oracle coefficient ' + index);
    }
    lines.push('PASS encoded Radiance HDR decoded in the real module Worker; generation metadata and signed linear-sRGB SH match independent CPU projection.');

    const rawPlusX = result.specular.prefilter.levels[0]!.faces[0]!;
    const rawPlusZ = result.specular.prefilter.levels[0]!.faces[4]!;
    const center = (1 * 3 + 1) * 3;
    const plusX = [rawPlusX[center]!, rawPlusX[center + 1]!, rawPlusX[center + 2]!] as const;
    const plusZ = [rawPlusZ[center]!, rawPlusZ[center + 1]!, rawPlusZ[center + 2]!] as const;
    assertClose(plusX[1], 1.00390625, 1e-5, 'Raw Radiance +X green RGBE value');
    assertClose(plusZ[1], 2.0078125, 1e-5, 'Raw Radiance +Z green RGBE value');
    // RGBE colrval adds half a quantization step even to a zero mantissa.
    assertClose(plusX[0], 0.00390625, 0.001, 'Raw Radiance +X red RGBE zero-mantissa floor');
    assertClose(plusX[2], 0.00390625, 0.001, 'Raw Radiance +X blue RGBE zero-mantissa floor');
    assertClose(plusZ[0], 0.0078125, 0.001, 'Raw Radiance +Z red RGBE zero-mantissa floor');
    assertClose(plusZ[2], 0.0078125, 0.001, 'Raw Radiance +Z blue RGBE zero-mantissa floor');
    lines.push('PASS worker prefilter preserves distinct raw Radiance +X/+Z values; yaw belongs to shader lookup.');

    device.pushErrorScope('validation');
    uploaded = await createTerraSpecularIblGpuResources(device, result.specular);
    const actualYaw0 = rotateTerraSpecularReflectionForEnvironmentYaw([1, 0, 0], 0);
    const actualYaw = rotateTerraSpecularReflectionForEnvironmentYaw([1, 0, 0], result.yawRadians);
    assert(actualYaw0[0] > 0.999 && Math.abs(actualYaw0[2]) < 1e-6, 'Zero-yaw reflection should sample +X.');
    assert(actualYaw[2] > 0.999 && Math.abs(actualYaw[0]) < 1e-6, 'Quarter-turn reflection should sample +Z.');
    lines.push('PASS uploader accepted the tagged worker specular payload; shader yaw maps reflection +X to +Z.');

    const sceneLayout = device.createBindGroupLayout({
      label: 'E2E viewer scene, SH, and specular layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: 'cube' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
      ],
    });
    const materialEntries: GPUBindGroupLayoutEntry[] = [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    ];
    for (let binding = 1; binding <= 10; binding += 1) {
      materialEntries.push(binding % 2 === 1
        ? { binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } }
        : { binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } });
    }
    const materialLayout = device.createBindGroupLayout({ label: 'E2E viewer material layout', entries: materialEntries });
    const modelLayout = device.createBindGroupLayout({
      label: 'E2E viewer model layout',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } }],
    });
    const emptyLayout = device.createBindGroupLayout({ label: 'E2E viewer empty group 3', entries: [] });
    const originalShader = withTerraSpecularIbl(terraViewerShader);
    const finalClampMarker = '  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));';
    assert(originalShader.split(finalClampMarker).length === 2, 'Composed shader must keep exactly one final display-range clamp.');
    const signedProbeShader = originalShader.replace(finalClampMarker, '  let linearColor = linearRadiance + emissiveLinear;');
    assert(signedProbeShader !== originalShader, 'Signed probe must remove only the final output clamp.');
    device.pushErrorScope('validation');
    const pipeline = makePipeline(device, originalShader, sceneLayout, materialLayout, modelLayout, emptyLayout);
    const signedProbePipeline = makePipeline(device, signedProbeShader, sceneLayout, materialLayout, modelLayout, emptyLayout);
    const shaderErrors = await device.popErrorScope();
    if (shaderErrors) fail('Viewer WGSL/pipeline validation failed: ' + shaderErrors.message);

    const sceneValues = new Float32Array(28);
    sceneValues[0] = sceneValues[5] = sceneValues[10] = sceneValues[15] = 1;
    sceneValues[16] = 0;
    sceneValues[17] = 0;
    sceneValues[18] = 3;
    sceneValues[19] = 1;
    sceneValues[20] = 0;
    sceneValues[21] = 0;
    sceneValues[22] = 0;
    sceneValues[23] = 0;
    const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(sceneBuffer);
    device.queue.writeBuffer(sceneBuffer, 0, sceneValues);
    const shValues = new Float32Array(40);
    for (let coefficient = 0; coefficient < 9; coefficient += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        shValues[coefficient * 4 + channel] = result.diffuseCoefficients[coefficient * 3 + channel]!;
      }
    }
    shValues[36] = 0;
    const shBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(shBuffer);
    device.queue.writeBuffer(shBuffer, 0, shValues);
    const shEnabledValues = shValues.slice();
    shEnabledValues[36] = 1;
    const shEnabledBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(shEnabledBuffer);
    device.queue.writeBuffer(shEnabledBuffer, 0, shEnabledValues);
    const controlsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(controlsBuffer);
    const sceneGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: shBuffer } },
        { binding: 3, resource: uploaded.cubeView },
        { binding: 4, resource: uploaded.cubeSampler },
        { binding: 5, resource: uploaded.brdfView },
        { binding: 6, resource: uploaded.brdfSampler },
        { binding: 7, resource: { buffer: controlsBuffer } },
      ],
    });
    const shEnabledGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: shEnabledBuffer } },
        { binding: 3, resource: uploaded.cubeView },
        { binding: 4, resource: uploaded.cubeSampler },
        { binding: 5, resource: uploaded.brdfView },
        { binding: 6, resource: uploaded.brdfSampler },
        { binding: 7, resource: { buffer: controlsBuffer } },
      ],
    });
    const white = createTexture(device, [1, 1, 1, 1], textures);
    const normal = createTexture(device, [0.5, 0.5, 1, 1], textures);
    const materialValues = new Float32Array([
      1, 1, 1, 1,
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0.5, 0, 0,
      1, 0, 0, 0,
      0, 1, 0, 0,
      1, 0, 0, 0,
      0, 1, 0, 0,
      1, 0, 0, 0,
      0, 1, 0, 0,
    ]);
    const materialBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(materialBuffer);
    device.queue.writeBuffer(materialBuffer, 0, materialValues);
    const materialGroup = device.createBindGroup({
      layout: materialLayout,
      entries: [
        { binding: 0, resource: { buffer: materialBuffer } },
        { binding: 1, resource: white.view }, { binding: 2, resource: white.sampler },
        { binding: 3, resource: white.view }, { binding: 4, resource: white.sampler },
        { binding: 5, resource: white.view }, { binding: 6, resource: white.sampler },
        { binding: 7, resource: normal.view }, { binding: 8, resource: normal.sampler },
        { binding: 9, resource: white.view }, { binding: 10, resource: white.sampler },
      ],
    });
    const modelValues = new Float32Array(36);
    modelValues[0] = modelValues[5] = modelValues[10] = modelValues[15] = 1;
    modelValues[16] = modelValues[21] = modelValues[26] = modelValues[31] = 1;
    modelValues[32] = 1;
    const modelBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(modelBuffer);
    device.queue.writeBuffer(modelBuffer, 0, modelValues);
    const modelGroup = device.createBindGroup({ layout: modelLayout, entries: [{ binding: 0, resource: { buffer: modelBuffer } }] });
    const emptyGroup = device.createBindGroup({ layout: emptyLayout, entries: [] });
    const vertexValues = createFullscreenVertices();
    const vertexBuffer = device.createBuffer({
      label: 'E2E viewer-layout triangle',
      size: vertexValues.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(vertexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, vertexValues.buffer as ArrayBuffer);
    const target = device.createTexture({
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(target);
    const groups = [sceneGroup, materialGroup, modelGroup, emptyGroup];
    const productionYaw0 = await readPixel(device, pipeline, groups, vertexBuffer, target, controlsBuffer, 0, buffers);
    const productionYaw = await readPixel(device, pipeline, groups, vertexBuffer, target, controlsBuffer, result.yawRadians, buffers);
    const signedYaw0 = await readPixel(device, signedProbePipeline, groups, vertexBuffer, target, controlsBuffer, 0, buffers);
    const signedYaw = await readPixel(device, signedProbePipeline, groups, vertexBuffer, target, controlsBuffer, result.yawRadians, buffers);
    const diffuseOnlyGroups = [shEnabledGroup, materialGroup, modelGroup, emptyGroup];
    const diffuseOnlyYaw = await readPixel(
      device, pipeline, diffuseOnlyGroups, vertexBuffer, target, controlsBuffer,
      result.yawRadians, buffers, false,
    );

    const noV = 1 / Math.sqrt(2);
    const f0 = [0.04, 0.04, 0.04] as const;
    const dfgFactor = evaluateSpecularSplitSum(result.specular.lut, noV, 0, f0)[1]!;
    const expectedYaw0 = convertRadianceStandardRgbToLinearSrgb(plusX);
    const expectedYaw = convertRadianceStandardRgbToLinearSrgb(plusZ);
    for (let channel = 0; channel < 3; channel += 1) {
      const linearExpectedYaw0 = expectedYaw0[channel]! * dfgFactor;
      const linearExpectedYaw = expectedYaw[channel]! * dfgFactor;
      assertClose(signedYaw0[channel]!, linearExpectedYaw0, 0.02, 'Signed viewer shader yaw0 channel ' + channel);
      assertClose(signedYaw[channel]!, linearExpectedYaw, 0.025, 'Signed viewer shader yawed channel ' + channel);
      assertClose(productionYaw0[channel]!, Math.max(0, linearExpectedYaw0), 0.02, 'Production final clamp yaw0 channel ' + channel);
      assertClose(productionYaw[channel]!, Math.max(0, linearExpectedYaw), 0.025, 'Production final clamp yawed channel ' + channel);
    }
    assert(signedYaw[0] < -1e-4, 'Composed shader readback must preserve negative linear-sRGB red before final display clamp.');
    assert(signedYaw[1] > signedYaw0[1] * 1.5, 'Generation yaw must change the sampled environment from +X to +Z.');
    assert(productionYaw[0] === 0, 'The unchanged production shader must apply final nonnegative output clamp.');
    const diffuseEnvironment = {
      coefficients: Float64Array.from(result.diffuseCoefficients),
      sourceWidth: result.width,
      sourceHeight: result.height,
      yawRadians: result.yawRadians,
    };
    const irradiance = evaluateDiffuseIrradianceSH(diffuseEnvironment, [noV, 0, noV]);
    const viewFresnel = 0.04 + 0.96 * Math.pow(1 - noV, 5);
    for (let channel = 0; channel < 3; channel += 1) {
      const expectedDiffuse = Math.max(0, irradiance[channel]!) * (1 - viewFresnel) / Math.PI;
      assertClose(diffuseOnlyYaw[channel]!, expectedDiffuse, 0.015, 'Worker SH GPU readback channel ' + channel);
    }
    if (gpuErrors.length) fail('WebGPU diagnostics: ' + gpuErrors.join('; '));
    const outerValidation = await device.popErrorScope();
    if (outerValidation) fail('WebGPU validation failed: ' + outerValidation.message);

    lines.push('PASS unified worker metadata, raw Radiance cube, signed linear-sRGB SH, and transform id.');
    lines.push('PASS real GPU uploader plus composed viewer shader: yaw0 samples +X, generated quarter-turn yaw samples +Z.');
    lines.push('PASS signed pre-display specular probe and unchanged production output clamp match the independent CPU color/DFG expectation.');
    lines.push('PASS worker-produced yawed linear-sRGB SH is packed and evaluated by the viewer shader against a CPU irradiance oracle.');
    lines.push('No viewer integration, imported GLB geometry, SSAO, shadows, tone mapping, or performance claim.');
    status.textContent = lines.join('\n');
  } finally {
    workers.dispose();
    if (uploaded) uploaded.dispose();
    for (const texture of textures) {
      try { texture.destroy(); } catch { /* Best-effort cleanup after validation failure. */ }
    }
    for (const resource of miscResources) {
      try { resource.destroy(); } catch { /* Continue cleanup after partial setup. */ }
    }
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* Continue cleanup after partial setup. */ }
    }
    if (device) {
      expectedDeviceDestroy = true;
      try { device.destroy(); } catch { /* Device may already be lost. */ }
    }
  }
}

function assertDeepBytesEqual(actual: Uint8Array, expected: Uint8Array, label: string): void {
  assert(actual.byteLength === expected.byteLength, label);
  for (let index = 0; index < actual.byteLength; index += 1) {
    if (actual[index] !== expected[index]) fail(label + ' at byte ' + index);
  }
}

void run().catch((error) => {
  const status = document.querySelector<HTMLPreElement>('#result');
  if (status) status.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
});
