import { evaluateSpecularSplitSum, integrateSpecularBrdfLut } from "../../../src/terra/lighting/environment/specular-ibl.ts";

const status = document.querySelector<HTMLPreElement>("#result");
if (!status) throw new Error("Specular reflection fixture is missing #result.");
const report: string[] = [];
const resources: Array<{ destroy(): void }> = [];
let device: GPUDevice | undefined;
let expectedDeviceDestroy = false;

function writeStatus(): void { status!.textContent = report.join("\n"); }
function align(value: number, multiple: number): number { return Math.ceil(value / multiple) * multiple; }

function floatToHalf(value: number): number {
  if (!Number.isFinite(value) || Math.abs(value) > 65504) throw new RangeError("Fixture LUT value is outside finite rgba16float.");
  const bits = new Uint32Array(new Float32Array([value]).buffer)[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exponent = ((bits >>> 23) & 0xff) - 127 + 15;
  const mantissa = bits & 0x7fffff;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    return sign | ((((mantissa | 0x800000) >>> (1 - exponent)) + 0x1000) >>> 13);
  }
  let roundedMantissa = (mantissa + 0x1000) >>> 13;
  if (roundedMantissa === 0x400) {
    roundedMantissa = 0;
    exponent += 1;
  }
  if (exponent >= 31) throw new RangeError("Fixture LUT value overflows rgba16float.");
  return sign | (exponent << 10) | roundedMantissa;
}
function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

interface Sample {
  readonly label: string;
  readonly normal: readonly [number, number, number];
  readonly view: readonly [number, number, number];
  readonly face: number;
  readonly roughness: number;
  readonly f0: readonly [number, number, number];
}
const rootHalf = Math.SQRT1_2;
const samples: readonly Sample[] = [
  { label: "+Z reflection", normal: [0, 0, 1], view: [0, 0, 1], face: 4, roughness: 0, f0: [0.04, 0.04, 0.04] },
  { label: "-X reflection", normal: [-rootHalf, 0, rootHalf], view: [0, 0, 1], face: 1, roughness: 0.2, f0: [0.8, 0.4, 0.2] },
  { label: "+X reflection", normal: [rootHalf, 0, rootHalf], view: [0, 0, 1], face: 0, roughness: 0.4, f0: [0.04, 0.04, 0.04] },
  { label: "+Y reflection", normal: [0, rootHalf, rootHalf], view: [0, 0, 1], face: 2, roughness: 0.6, f0: [0.9, 0.7, 0.3] },
  { label: "-Y reflection", normal: [0, -rootHalf, rootHalf], view: [0, 0, 1], face: 3, roughness: 0.8, f0: [0.04, 0.04, 0.04] },
  { label: "-Z reflection", normal: [0, rootHalf, -rootHalf], view: [0, 1, 0], face: 5, roughness: 1, f0: [1, 0.5, 0.1] },
];

function normalized(v: readonly number[]): [number, number, number] {
  const length = Math.hypot(v[0]!, v[1]!, v[2]!);
  if (!(length > 0) || !Number.isFinite(length)) throw new RangeError("Fixture direction must be finite and non-zero.");
  return [v[0]! / length, v[1]! / length, v[2]! / length];
}
function predictedReflection(sample: Sample): [number, number, number] {
  const n = normalized(sample.normal);
  const v = normalized(sample.view);
  const noV = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
  return normalized([
    2 * noV * n[0] - v[0],
    2 * noV * n[1] - v[1],
    2 * noV * n[2] - v[2],
  ]);
}
function faceForAxis(direction: readonly number[]): number {
  const x = direction[0]!, y = direction[1]!, z = direction[2]!;
  if (Math.abs(x) >= Math.abs(y) && Math.abs(x) >= Math.abs(z)) return x >= 0 ? 0 : 1;
  if (Math.abs(y) >= Math.abs(z)) return y >= 0 ? 2 : 3;
  return z >= 0 ? 4 : 5;
}

const faceMipExponent: readonly (readonly (readonly [number, number, number])[])[] = [
  [[0, 1, 2], [2, 0, 1], [1, 2, 0], [3, 1, 0], [1, 0, 3], [0, 3, 1]],
  [[1, 2, 3], [3, 1, 2], [2, 3, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]],
  [[2, 3, 4], [4, 2, 3], [3, 4, 2], [1, 3, 2], [3, 2, 1], [2, 1, 3]],
];
const faceMipColor = faceMipExponent.map((mip) => mip.map((rgb) => rgb.map((power) => Math.pow(2, power)) as [number, number, number]));

function createCube(device: GPUDevice): GPUTexture {
  const texture = device.createTexture({
    label: "asymmetric six-face specular reflection environment",
    size: { width: 4, height: 4, depthOrArrayLayers: 6 },
    mipLevelCount: 3,
    format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  resources.push(texture);
  for (let mip = 0; mip < 3; mip += 1) {
    const size = Math.max(1, 4 >> mip);
    const rowBytes = align(size * 8, 256);
    const halfRowStride = rowBytes / 2;
    for (let face = 0; face < 6; face += 1) {
      const bytes = new Uint8Array(rowBytes * size);
      const packed = new Uint16Array(bytes.buffer);
      const rgb = faceMipExponent[mip]![face]!;
      const halfRgb = rgb.map((power) => ((power + 15) << 10));
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const offset = y * halfRowStride + x * 4;
          packed[offset] = halfRgb[0]!;
          packed[offset + 1] = halfRgb[1]!;
          packed[offset + 2] = halfRgb[2]!;
          packed[offset + 3] = 0x3c00;
        }
      }
      device.queue.writeTexture(
        { texture, origin: { x: 0, y: 0, z: face }, mipLevel: mip },
        bytes,
        { offset: 0, bytesPerRow: rowBytes, rowsPerImage: size },
        { width: size, height: size, depthOrArrayLayers: 1 },
      );
    }
  }
  return texture;
}

function createBrdfTexture(device: GPUDevice): { texture: GPUTexture; lut: ReturnType<typeof integrateSpecularBrdfLut> } {
  const lut = integrateSpecularBrdfLut({ width: 32, height: 32, sampleCount: 256 });
  const texture = device.createTexture({
    label: "linear split-sum DFG LUT",
    size: { width: lut.width, height: lut.height },
    format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  resources.push(texture);
  const rowBytes = align(lut.width * 8, 256);
  const bytes = new Uint8Array(rowBytes * lut.height);
  const packed = new Uint16Array(bytes.buffer);
  const rowStride = rowBytes / 2;
  for (let y = 0; y < lut.height; y += 1) {
    for (let x = 0; x < lut.width; x += 1) {
      const source = (y * lut.width + x) * 2;
      const target = y * rowStride + x * 4;
      packed[target] = floatToHalf(lut.ab[source]!);
      packed[target + 1] = floatToHalf(lut.ab[source + 1]!);
      packed[target + 2] = 0;
      packed[target + 3] = 0x3c00;
    }
  }
  device.queue.writeTexture(
    { texture },
    bytes,
    { offset: 0, bytesPerRow: rowBytes, rowsPerImage: lut.height },
    { width: lut.width, height: lut.height, depthOrArrayLayers: 1 },
  );
  return { texture, lut };
}

function shaderCode(): string {
  return [
    "struct VertexOut { @builtin(position) position: vec4<f32>, }",
    "struct ReflectionSample { normal: vec4<f32>, view: vec4<f32>, parameters: vec4<f32>, f0: vec4<f32>, }",
    "@group(0) @binding(0) var environmentMap: texture_cube<f32>;",
    "@group(0) @binding(1) var environmentSampler: sampler;",
    "@group(0) @binding(2) var brdfMap: texture_2d<f32>;",
    "@group(0) @binding(3) var brdfSampler: sampler;",
    "@group(0) @binding(4) var<storage, read> samples: array<ReflectionSample>;",
    "@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {",
    "  let positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));",
    "  var output: VertexOut; output.position = vec4<f32>(positions[index], 0.0, 1.0); return output;",
    "}",
    "fn shade(normalInput: vec3<f32>, viewInput: vec3<f32>, roughness: f32, f0: vec3<f32>) -> vec3<f32> {",
    "  let normal = normalize(normalInput);",
    "  let view = normalize(viewInput);",
    "  let noV = clamp(dot(normal, view), 0.0, 1.0);",
    "  let reflection = normalize(reflect(-view, normal));",
    "  let maxMip = f32(textureNumLevels(environmentMap) - 1u);",
    "  let env = textureSampleLevel(environmentMap, environmentSampler, reflection, roughness * maxMip).rgb;",
    "  let lutSize = vec2<f32>(textureDimensions(brdfMap, 0));",
    "  let dfgUv = vec2<f32>(",
    "    clamp(noV, 0.5 / lutSize.x, 1.0 - 0.5 / lutSize.x),",
    "    (clamp(roughness, 0.0, 1.0) * (lutSize.y - 1.0) + 0.5) / lutSize.y,",
    "  );",
    "  let dfg = textureSampleLevel(brdfMap, brdfSampler, dfgUv, 0.0).rg;",
    "  return env * (f0 * dfg.x + vec3<f32>(dfg.y));",
    "}",
    "@fragment fn fragmentMain(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {",
    "  let index = min(u32(pixel.x), arrayLength(&samples) - 1u);",
    "  let sample = samples[index];",
    "  return vec4<f32>(shade(sample.normal.xyz, sample.view.xyz, sample.parameters.x, sample.f0.rgb), 1.0);",
    "}",
  ].join("\n");
}

function createSampleBuffer(device: GPUDevice): GPUBuffer {
  const data = new Float32Array(samples.length * 16);
  samples.forEach((sample, index) => {
    const base = index * 16;
    data.set([sample.normal[0], sample.normal[1], sample.normal[2], 0], base);
    data.set([sample.view[0], sample.view[1], sample.view[2], 0], base + 4);
    data.set([sample.roughness, 0, 0, 0], base + 8);
    data.set([sample.f0[0], sample.f0[1], sample.f0[2], 0], base + 12);
  });
  const buffer = device.createBuffer({
    label: "reflection cases: normal, view, roughness and linear F0",
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  resources.push(buffer);
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

async function readOutput(buffer: GPUBuffer): Promise<Float32Array> {
  await buffer.mapAsync(GPUMapMode.READ);
  const bits = new Uint16Array(buffer.getMappedRange().slice(0, samples.length * 8));
  const values = new Float32Array(samples.length * 4);
  for (let i = 0; i < values.length; i += 1) values[i] = halfToFloat(bits[i]!);
  buffer.unmap();
  return values;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error("WebGPU is unavailable.");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter is available.");
  device = await adapter.requestDevice();
  const gpu = device;
  gpu.addEventListener("uncapturederror", (event) => {
    report.push("FAIL uncaptured GPU error: " + (event as GPUUncapturedErrorEvent).error.message);
    writeStatus();
  });
  void gpu.lost.then((info) => {
    if (!expectedDeviceDestroy) {
      report.push("FAIL device lost: " + info.message);
      writeStatus();
    }
  });

  for (const sample of samples) {
    const predicted = predictedReflection(sample);
    if (faceForAxis(predicted) !== sample.face || Math.max(...predicted.map((value, axis) =>
      Math.abs(value - [sample.face === 0 ? 1 : sample.face === 1 ? -1 : 0,
        sample.face === 2 ? 1 : sample.face === 3 ? -1 : 0,
        sample.face === 4 ? 1 : sample.face === 5 ? -1 : 0][axis]!))) > 1e-5) {
      throw new Error("CPU fixture reflection setup is inconsistent for " + sample.label + ": " + predicted);
    }
  }

  gpu.pushErrorScope("validation");
  const cube = createCube(gpu);
  const { texture: brdfTexture, lut } = createBrdfTexture(gpu);
  const sampleBuffer = createSampleBuffer(gpu);
  const envSampler = gpu.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear" });
  const brdfSampler = gpu.createSampler({ minFilter: "linear", magFilter: "linear" });
  const module = gpu.createShaderModule({ label: "split-sum reflection direction numeric fixture", code: shaderCode() });
  const pipeline = gpu.createRenderPipeline({
    label: "specular reflection sign and cube-face test",
    layout: "auto",
    vertex: { module, entryPoint: "vertexMain" },
    fragment: { module, entryPoint: "fragmentMain", targets: [{ format: "rgba16float" }] },
    primitive: { topology: "triangle-list" },
  });
  const group = gpu.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: cube.createView({ dimension: "cube" }) },
      { binding: 1, resource: envSampler },
      { binding: 2, resource: brdfTexture.createView() },
      { binding: 3, resource: brdfSampler },
      { binding: 4, resource: { buffer: sampleBuffer } },
    ],
  });
  const target = gpu.createTexture({
    label: "six reflection directions rgba16float readback target",
    size: { width: samples.length, height: 1 },
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  resources.push(target);
  const readback = gpu.createBuffer({
    label: "six reflection directions readback buffer",
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  resources.push(readback);

  const encoder = gpu.createCommandEncoder({ label: "render split-sum reflection direction cases" });
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: target.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
    { width: samples.length, height: 1, depthOrArrayLayers: 1 },
  );
  gpu.queue.submit([encoder.finish()]);
  const validationError = await gpu.popErrorScope();
  if (validationError) throw new Error("WebGPU validation error: " + validationError.message);
  await gpu.queue.onSubmittedWorkDone();

  const actual = await readOutput(readback);
  let maxAbsoluteError = 0;
  let maxRelativeError = 0;
  const diagnostics: string[] = [];
  for (let index = 0; index < samples.length; index += 1) {
    const sample = samples[index]!;
    const normal = normalized(sample.normal);
    const view = normalized(sample.view);
    const noV = Math.max(0, Math.min(1, normal[0] * view[0] + normal[1] * view[1] + normal[2] * view[2]));
    const response = evaluateSpecularSplitSum(lut, noV, sample.roughness, sample.f0);
    const lod = sample.roughness * 2;
    const loMip = Math.floor(lod);
    const hiMip = Math.min(2, loMip + 1);
    const blend = lod - loMip;
    for (let channel = 0; channel < 3; channel += 1) {
      const envLo = faceMipColor[loMip]![sample.face]![channel]!;
      const envHi = faceMipColor[hiMip]![sample.face]![channel]!;
      const expected = (envLo * (1 - blend) + envHi * blend) * response[channel]!;
      const value = actual[index * 4 + channel]!;
      const absolute = Math.abs(value - expected);
      const relative = absolute / Math.max(Math.abs(expected), 0.1);
      maxAbsoluteError = Math.max(maxAbsoluteError, absolute);
      maxRelativeError = Math.max(maxRelativeError, relative);
      diagnostics.push(
        sample.label + " RGB" + channel + ": GPU=" + value.toFixed(5) +
        " CPU=" + expected.toFixed(5) + " abs=" + absolute.toFixed(5) +
        " rel=" + (relative * 100).toFixed(3) + "%",
      );
      if (!Number.isFinite(value) || absolute > 0.04 || relative > 0.02) {
        throw new Error("Reflection GPU/CPU mismatch for " + sample.label + " RGB" + channel +
          ": GPU=" + value + " CPU=" + expected + " abs=" + absolute + " rel=" + relative);
      }
    }
    if (Math.abs(actual[index * 4 + 3]! - 1) > 0.002) {
      throw new Error("Reflection fixture alpha mismatch for " + sample.label);
    }
  }
  report.push("PASS: six asymmetric cube faces selected from varied normal/view vectors.");
  report.push("CPU expected directions independently map to +X, -X, +Y, -Y, +Z, -Z; a reflection-sign reversal samples different face colors.");
  report.push("CPU split-sum oracle uses integrated DFG A/B; roughness selects and blends prefiltered environment mips.");
  report.push("max absolute error=" + maxAbsoluteError.toFixed(5) + ", max relative error=" + (maxRelativeError * 100).toFixed(3) + "%.");
  report.push(...diagnostics);
  writeStatus();
  for (const resource of resources) resource.destroy();
  resources.length = 0;
  expectedDeviceDestroy = true;
  gpu.destroy();
}

void run().catch((error) => {
  report.push("FAIL: " + (error instanceof Error ? error.message : String(error)));
  writeStatus();
  for (const resource of resources) {
    try { resource.destroy(); } catch { /* Continue cleanup after an individual failure. */ }
  }
  resources.length = 0;
  if (device) {
    expectedDeviceDestroy = true;
    try { device.destroy(); } catch { /* Device may already be lost. */ }
  }
});
