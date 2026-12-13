import { createTerraGltfSheenDirectionalAlbedoLut } from '../src/terra/gltf/materials/gltf-sheen-directional-albedo-lut.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const TEXTURE_BINDING = 0x04;
const TEXTURE_COPY_DST = 0x02;
const TOLERANCE = 2e-6;

const shaderCode = `
struct QueryBuffer { values: array<vec2<f32>>, };
struct ScalarBuffer { values: array<f32>, };

@group(0) @binding(0) var lutTexture: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> noVAxis: ScalarBuffer;
@group(0) @binding(2) var<storage, read> roughnessAxis: ScalarBuffer;
@group(0) @binding(3) var<storage, read> queries: QueryBuffer;
@group(0) @binding(4) var<storage, read_write> results: ScalarBuffer;

fn bracket(axis: ptr<storage, ScalarBuffer, read>, count: u32, coordinate: f32) -> vec3<f32> {
  if (coordinate <= (*axis).values[0]) { return vec3<f32>(0.0, 0.0, 0.0); }
  let last = count - 1u;
  if (coordinate >= (*axis).values[last]) {
    let index = f32(last);
    return vec3<f32>(index, index, 0.0);
  }
  var lower = 0u;
  var upper = last;
  loop {
    if (upper - lower <= 1u) { break; }
    let middle = (lower + upper) / 2u;
    if (coordinate < (*axis).values[middle]) { upper = middle; }
    else { lower = middle; }
  }
  let left = (*axis).values[lower];
  let right = (*axis).values[upper];
  let amount = (coordinate - left) / (right - left);
  return vec3<f32>(f32(lower), f32(upper), amount);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let queryCount = arrayLength(&queries.values);
  if (gid.x >= queryCount) { return; }
  let coordinate = queries.values[gid.x];
  let x = bracket(&noVAxis, arrayLength(&noVAxis.values), coordinate.x);
  let y = bracket(&roughnessAxis, arrayLength(&roughnessAxis.values), coordinate.y);
  let x0 = i32(x.x);
  let x1 = i32(x.y);
  let y0 = i32(y.x);
  let y1 = i32(y.y);
  let q00 = textureLoad(lutTexture, vec2<i32>(x0, y0), 0).x;
  let q10 = textureLoad(lutTexture, vec2<i32>(x1, y0), 0).x;
  let q01 = textureLoad(lutTexture, vec2<i32>(x0, y1), 0).x;
  let q11 = textureLoad(lutTexture, vec2<i32>(x1, y1), 0).x;
  let top = q00 + (q10 - q00) * x.z;
  let bottom = q01 + (q11 - q01) * x.z;
  results.values[gid.x] = clamp(top + (bottom - top) * y.z, 0.0, 1.0);
}
`;

function fail(message: string): never { throw new Error(message); }

function addQuery(queries: number[], x: number, y: number): void {
  queries.push(x, y);
}

function makeQueries(noV: Float32Array, roughness: Float32Array): Float32Array {
  const queries: number[] = [];
  for (let y = 0; y < roughness.length; y += 1) {
    for (let x = 0; x < noV.length; x += 1) {
      addQuery(queries, noV[x]!, roughness[y]!);
    }
  }
  for (let y = 0; y + 1 < roughness.length; y += 1) {
    const midY = (roughness[y]! + roughness[y + 1]!) * 0.5;
    for (let x = 0; x + 1 < noV.length; x += 1) {
      addQuery(queries, (noV[x]! + noV[x + 1]!) * 0.5, midY);
    }
  }
  for (let index = 0; index < roughness.length - 1; index += 1) {
    const mid = (roughness[index]! + roughness[index + 1]!) * 0.5;
    addQuery(queries, 0, mid);
    addQuery(queries, 1, mid);
  }
  for (let index = 0; index < noV.length - 1; index += 1) {
    const mid = (noV[index]! + noV[index + 1]!) * 0.5;
    addQuery(queries, mid, 0);
    addQuery(queries, mid, 1);
  }
  return new Float32Array(queries);
}

function validateLimits(device: GPUDevice, width: number, height: number, queryCount: number): void {
  const limits = device.limits;
  const tableBytes = width * height * 4;
  if (limits.maxStorageBuffersPerShaderStage < 4 || limits.maxSampledTexturesPerShaderStage < 1) {
    fail('Device limits do not allow the LUT parity bind group');
  }
  const queryBytes = queryCount * 8;
  const resultBytes = queryCount * 4;
  if (width > limits.maxTextureDimension2D || height > limits.maxTextureDimension2D) {
    fail('LUT dimensions exceed device maxTextureDimension2D');
  }
  for (const [label, bytes] of [
    ['LUT axes', Math.max(width * 4, height * 4)],
    ['queries', queryBytes],
    ['results', resultBytes],
  ] as const) {
    if (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize) {
      fail(label + ' exceeds device storage/buffer limits');
    }
  }
  if (tableBytes > limits.maxBufferSize) fail('LUT upload byte count exceeds device maxBufferSize');
  const workgroups = Math.ceil(queryCount / 64);
  if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
    fail('Query count exceeds device maxComputeWorkgroupsPerDimension');
  }
}

export async function runTerraGltfSheenLutGpuFixture(): Promise<string> {
  if (!navigator.gpu) fail('WebGPU is unavailable in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) fail('No WebGPU adapter is available');
  const lut = createTerraGltfSheenDirectionalAlbedoLut();
  const noV = lut.copyNoVCoordinates();
  const roughness = lut.copyRoughnessCoordinates();
  const queries = makeQueries(noV, roughness);
  const queryCount = queries.length / 2;
  const device = await adapter.requestDevice();
  let table: GPUTexture | undefined;
  let noVBuffer: GPUBuffer | undefined;
  let roughnessBuffer: GPUBuffer | undefined;
  let queryBuffer: GPUBuffer | undefined;
  let resultBuffer: GPUBuffer | undefined;
  let readback: GPUBuffer | undefined;
  try {
    validateLimits(device, lut.noVSampleCount, lut.roughnessSampleCount, queryCount);
    device.pushErrorScope('validation');
    table = device.createTexture({
      label: 'glTF sheen directional-albedo R32Float table',
      size: [lut.noVSampleCount, lut.roughnessSampleCount, 1],
      format: 'r32float',
      usage: TEXTURE_BINDING | TEXTURE_COPY_DST,
    });

    const bytesPerRow = Math.ceil((lut.noVSampleCount * 4) / 256) * 256;
    const padded = new Uint8Array(bytesPerRow * lut.roughnessSampleCount);
    const source = new Uint8Array(lut.copyR32FloatData().buffer);
    for (let row = 0; row < lut.roughnessSampleCount; row += 1) {
      padded.set(source.subarray(row * lut.noVSampleCount * 4, (row + 1) * lut.noVSampleCount * 4), row * bytesPerRow);
    }
    device.queue.writeTexture(
      { texture: table },
      padded,
      { bytesPerRow, rowsPerImage: lut.roughnessSampleCount },
      { width: lut.noVSampleCount, height: lut.roughnessSampleCount, depthOrArrayLayers: 1 },
    );
    const uploadValidationError = await device.popErrorScope();
    if (uploadValidationError) fail('R32Float texture upload validation failed: ' + uploadValidationError.message);

    const axisUsage = STORAGE | COPY_DST;
    noVBuffer = device.createBuffer({ label: 'sheen LUT NdotV axis', size: noV.byteLength, usage: axisUsage });
    roughnessBuffer = device.createBuffer({ label: 'sheen LUT roughness axis', size: roughness.byteLength, usage: axisUsage });
    queryBuffer = device.createBuffer({
      label: 'sheen LUT coordinate queries',
      size: queries.byteLength,
      usage: STORAGE | COPY_DST,
    });
    resultBuffer = device.createBuffer({
      label: 'sheen LUT GPU results',
      size: queryCount * 4,
      usage: STORAGE | COPY_SRC,
    });
    readback = device.createBuffer({
      label: 'sheen LUT result readback',
      size: queryCount * 4,
      usage: COPY_DST | MAP_READ,
    });
    device.queue.writeBuffer(noVBuffer, 0, noV);
    device.queue.writeBuffer(roughnessBuffer, 0, roughness);
    device.queue.writeBuffer(queryBuffer, 0, queries);

    const module = device.createShaderModule({ label: 'sheen LUT parity WGSL', code: shaderCode });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(message => message.type === 'error');
    if (errors.length) fail('WGSL compilation failed: ' + errors.map(error => error.message).join('; '));
    const pipeline = await device.createComputePipelineAsync({
      label: 'sheen LUT parity pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
      label: 'sheen LUT parity resources',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: table.createView() },
        { binding: 1, resource: { buffer: noVBuffer } },
        { binding: 2, resource: { buffer: roughnessBuffer } },
        { binding: 3, resource: { buffer: queryBuffer } },
        { binding: 4, resource: { buffer: resultBuffer } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: 'sheen LUT parity dispatch' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(queryCount / 64));
    pass.end();
    encoder.copyBufferToBuffer(resultBuffer, 0, readback, 0, queryCount * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const gpu = new Float32Array(readback.getMappedRange().slice(0));
    const expected = new Float32Array(queryCount);
    for (let index = 0; index < queryCount; index += 1) {
      expected[index] = lut.sample(queries[index * 2]!, queries[index * 2 + 1]!);
    }

    let maximumError = 0;
    let maximumIndex = -1;
    for (let index = 0; index < queryCount; index += 1) {
      const actual = gpu[index]!;
      const reference = expected[index]!;
      if (!Number.isFinite(actual) || !Number.isFinite(reference)) {
        fail('Non-finite GPU/CPU value at query ' + index + ': gpu=' + actual + ', cpu=' + reference);
      }
      const error = Math.abs(actual - reference);
      if (error > maximumError) {
        maximumError = error;
        maximumIndex = index;
      }
      if (error > TOLERANCE) {
        fail('GPU/CPU interpolation mismatch at query ' + index + ': gpu=' + gpu[index] +
          ', cpu=' + expected[index] + ', delta=' + error);
      }
    }
    const adapterInfo = typeof adapter.requestAdapterInfo === 'function'
      ? await adapter.requestAdapterInfo()
      : adapter.info;
    return 'PASS: R32Float LUT upload + WGSL textureLoad/bilinear parity, ' + queryCount +
      ' queries (' + lut.sampleCount + ' exact nodes, ' +
      ((lut.noVSampleCount - 1) * (lut.roughnessSampleCount - 1)) + ' cell centers plus edges); ' +
      'max delta=' + maximumError.toExponential(3) + ' at query ' + maximumIndex +
      '; adapter=' + (adapterInfo.description || adapterInfo.vendor || 'N/A') +
      '; LUT values are the CPU quadrature reference, not a validated sheen quality guarantee.';
  } finally {
    if (readback?.mapState === 'mapped') readback.unmap();
    try { readback?.destroy(); } catch { /* cleanup after device loss */ }
    try { resultBuffer?.destroy(); } catch { /* cleanup after device loss */ }
    try { queryBuffer?.destroy(); } catch { /* cleanup after device loss */ }
    try { roughnessBuffer?.destroy(); } catch { /* cleanup after device loss */ }
    try { noVBuffer?.destroy(); } catch { /* cleanup after device loss */ }
    try { table?.destroy(); } catch { /* cleanup after device loss */ }
    try { device.destroy(); } catch { /* cleanup after device loss */ }
  }
}
