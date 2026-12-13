import {
  createTerraSpecularIblGpuResources,
  estimateTerraSpecularIblGpuCandidatePeakBytes,
  type TerraSpecularIblGpuResources,
} from "../../../src/terra/lighting/environment/specular-ibl-gpu.ts";
import { estimateTerraSpecularIblSampleWork } from "../../../src/terra/lighting/environment/specular-ibl-shader.ts";
import type { SpecularIblPrecomputeResult } from "../../../src/terra/lighting/environment/specular-ibl-worker.ts";
import type { BrdfLut, SpecularPrefilter } from "../../../src/terra/lighting/environment/specular-ibl.ts";

const status = document.querySelector<HTMLPreElement>("#result");
if (!status) throw new Error("Specular GPU uploader fixture is missing #result.");
const report: string[] = [];
const transient: Array<{ destroy(): void }> = [];
const candidates: TerraSpecularIblGpuResources[] = [];
let device: GPUDevice | undefined;
let expectedDeviceDestroy = false;
function writeStatus(): void { status!.textContent = report.join("\n"); }

function baseSource(face: number, x: number, y: number): [number, number, number] {
  const values: [number, number, number] = [
    1 + face * 16 + y * 4 + x,
    (face + 1) / 8 + y / 32 + x / 64,
    (x + 1) / 2 + (y + 1) / 8 + face / 16,
  ];
  if (face === 0 && x === 0 && y === 0) values[0] = 1 + 2 ** -11;
  if (face === 1 && x === 1 && y === 2) values[0] = 1 + 3 * 2 ** -11;
  if (face === 2 && x === 2 && y === 0) values[0] = 2 ** -25;
  if (face === 3 && x === 0 && y === 2) values[0] = 2 ** -24;
  return values;
}
function baseExpected(face: number, x: number, y: number): [number, number, number] {
  const values = baseSource(face, x, y);
  if (face === 0 && x === 0 && y === 0) values[0] = 1;
  if (face === 1 && x === 1 && y === 2) values[0] = 1 + 2 ** -9;
  if (face === 2 && x === 2 && y === 0) values[0] = 0;
  return values;
}
function mipOneRgb(face: number): [number, number, number] {
  return [512 + face * 16, 64 + face * 4, 8 + face];
}
function makePrecomputed(): SpecularIblPrecomputeResult {
  const makeFaces = (size: number, mip: number): Float32Array[] =>
    Array.from({ length: 6 }, (_, faceIndex) => {
      const face = new Float32Array(size * size * 3);
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const rgb = mip === 0 ? baseSource(faceIndex, x, y) : mipOneRgb(faceIndex);
          face.set(rgb, (y * size + x) * 3);
        }
      }
      return face;
    });
  // LUT ties are centered around 0.5 so both legal DFG coefficients remain <= 1.001.
  const lutValues = new Float32Array([
    0.5 + 2 ** -12, 0.5 + 3 * 2 ** -12,
    2 ** -25, 2 ** -24,
    0.25, 0.5,
    0.75, 1,
  ]);
  const prefilter: SpecularPrefilter = {
    faceSize: 3,
    sampleCount: 1,
    texelCount: 6 * 3 * 3 + 6,
    byteLength: (6 * 3 * 3 + 6) * 3 * Float32Array.BYTES_PER_ELEMENT,
    levels: [
      { size: 3, roughness: 0, faces: makeFaces(3, 0) },
      { size: 1, roughness: 1, faces: makeFaces(1, 1) },
    ],
  };
  const lut: BrdfLut = {
    width: 2,
    height: 2,
    ab: lutValues,
    sampleCount: 1,
    byteLength: lutValues.byteLength,
  };
  return {
    prefilter,
    lut,
    sampleWorkUnits: estimateTerraSpecularIblSampleWork({
      faceSize: 3,
      mipCount: 2,
      prefilterSamples: 1,
      brdfWidth: 2,
      brdfHeight: 2,
      brdfSamples: 1,
    }),
    cpuArrayBytes: 2 * 3 * Float32Array.BYTES_PER_ELEMENT +
      prefilter.byteLength + lut.byteLength,
  };
}

interface Sample {
  /** x, y, array layer, mip; used for direct textureLoad probes. */
  readonly coords: readonly [number, number, number, number];
  /** Cubemap direction, mip, UV, and kind (0 cube, 1 LUT, 2 array texel). */
  readonly values: readonly [number, number, number, number, number, number, number, number];
  readonly expected: readonly [number, number, number, number];
  readonly label: string;
}
const axisDirections: readonly (readonly [number, number, number])[] = [
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
];
const lutSource = [
  [0.5 + 2 ** -12, 0.5 + 3 * 2 ** -12],
  [2 ** -25, 2 ** -24],
  [0.25, 0.5],
  [0.75, 1],
] as const;
const lutExpected = [
  [0.5, 0.5009765625],
  [0, 2 ** -24],
  [0.25, 0.5],
  [0.75, 1],
] as const;

function makeSamples(): Sample[] {
  const samples: Sample[] = [];
  for (let face = 0; face < 6; face += 1) {
    for (let y = 0; y < 3; y += 1) {
      for (let x = 0; x < 3; x += 1) {
        const rgb = baseExpected(face, x, y);
        samples.push({
          coords: [x, y, face, 0],
          values: [0, 0, 0, 0, 0, 0, 2, 0],
          expected: [rgb[0], rgb[1], rgb[2], 1],
          label: "array face " + face + " texel (" + x + "," + y + ") mip 0",
        });
      }
    }
    const mipRgb = mipOneRgb(face);
    samples.push({
      coords: [0, 0, face, 1],
      values: [0, 0, 0, 0, 0, 0, 2, 0],
      expected: [mipRgb[0], mipRgb[1], mipRgb[2], 1],
      label: "array face " + face + " texel (0,0) mip 1",
    });
  }
  for (let mip = 0; mip < 2; mip += 1) {
    for (let face = 0; face < axisDirections.length; face += 1) {
      const direction = axisDirections[face]!;
      const rgb = mip === 0 ? baseExpected(face, 1, 1) : mipOneRgb(face);
      samples.push({
        coords: [0, 0, 0, 0],
        values: [direction[0], direction[1], direction[2], mip, 0, 0, 0, 0],
        expected: [rgb[0], rgb[1], rgb[2], 1],
        label: "cube view face " + face + " mip " + mip,
      });
    }
  }
  for (let index = 0; index < lutSource.length; index += 1) {
    const x = index % 2, y = Math.floor(index / 2);
    const ab = lutExpected[index]!;
    samples.push({
      coords: [x, y, 0, 0],
      values: [0, 0, 1, 0, (x + 0.5) / 2, (y + 0.5) / 2, 1, 0],
      expected: [ab[0], ab[1], 0, 1],
      label: "DFG texel (" + x + "," + y + ")",
    });
  }
  return samples;
}

function makeShader(): string {
  return [
    "struct Sample { coords: vec4<i32>, values0: vec4<f32>, values1: vec4<f32>, }",
    "@group(0) @binding(0) var environmentArray: texture_2d_array<f32>;",
    "@group(0) @binding(1) var environmentCube: texture_cube<f32>;",
    "@group(0) @binding(2) var environmentSampler: sampler;",
    "@group(0) @binding(3) var dfgLut: texture_2d<f32>;",
    "@group(0) @binding(4) var dfgSampler: sampler;",
    "@group(0) @binding(5) var<storage, read> samples: array<Sample>;",
    "struct VertexOut { @builtin(position) position: vec4<f32>, }",
    "@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {",
    "  let p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));",
    "  var o: VertexOut; o.position = vec4<f32>(p[index], 0.0, 1.0); return o;",
    "}",
    "@fragment fn fragmentMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {",
    "  let sample = samples[u32(position.y)];",
    "  if (sample.values1.z > 1.5) {",
    "    return textureLoad(environmentArray, sample.coords.xy, sample.coords.z, sample.coords.w);",
    "  }",
    "  if (sample.values1.z > 0.5) {",
    "    return textureSampleLevel(dfgLut, dfgSampler, sample.values1.xy, 0.0);",
    "  }",
    "  return textureSampleLevel(environmentCube, environmentSampler, sample.values0.xyz, sample.values0.w);",
    "}",
  ].join("\n");
}

function makeSampleBuffer(gpu: GPUDevice, samples: readonly Sample[]): GPUBuffer {
  const data = new ArrayBuffer(samples.length * 48);
  const floats = new Float32Array(data);
  const ints = new Int32Array(data);
  samples.forEach((sample, index) => {
    const base = index * 12;
    ints.set(sample.coords, base);
    floats.set(sample.values.slice(0, 4), base + 4);
    floats.set(sample.values.slice(4, 8), base + 8);
  });
  const buffer = gpu.createBuffer({
    label: "specular uploader face/row/mip probe coordinates",
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  transient.push(buffer);
  gpu.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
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

  const input = makePrecomputed();
  const oldPair = await createTerraSpecularIblGpuResources(gpu, input);
  candidates.push(oldPair);
  const expectedPeak = estimateTerraSpecularIblGpuCandidatePeakBytes(input, {
    existingTextureBytes: oldPair.footprint.totalTextureBytes,
  });
  const candidate = await createTerraSpecularIblGpuResources(gpu, input, {
    existingTextureBytes: oldPair.footprint.totalTextureBytes,
  });
  candidates.push(candidate);
  if (candidate.candidatePeakBytes !== expectedPeak || oldPair.disposed) {
    throw new Error("Candidate memory accounting or retained-old-resource check failed.");
  }

  const samples = makeSamples();
  const sampleBuffer = makeSampleBuffer(gpu, samples);
  gpu.pushErrorScope("validation");
  const module = gpu.createShaderModule({ label: "specular GPU uploader readback shader", code: makeShader() });
  const pipeline = gpu.createRenderPipeline({
    label: "specular GPU uploader readback pipeline",
    layout: "auto",
    vertex: { module, entryPoint: "vertexMain" },
    fragment: { module, entryPoint: "fragmentMain", targets: [{ format: "rgba16float" }] },
    primitive: { topology: "triangle-list" },
  });
  const arrayView = candidate.cubeTexture.createView({
    label: "readback test 2d-array view spanning both cube mips",
    dimension: "2d-array",
    baseMipLevel: 0,
    mipLevelCount: 2,
    baseArrayLayer: 0,
    arrayLayerCount: 6,
  });
  const bindGroup = gpu.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: arrayView },
      { binding: 1, resource: candidate.cubeView },
      { binding: 2, resource: candidate.cubeSampler },
      { binding: 3, resource: candidate.brdfView },
      { binding: 4, resource: candidate.brdfSampler },
      { binding: 5, resource: { buffer: sampleBuffer } },
    ],
  });
  const target = gpu.createTexture({
    label: "specular GPU uploader readback target",
    size: { width: 1, height: samples.length },
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  transient.push(target);
  const readback = gpu.createBuffer({
    label: "specular GPU uploader readback buffer",
    size: samples.length * 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  transient.push(readback);
  const encoder = gpu.createCommandEncoder({ label: "sample uploaded specular textures" });
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: target.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: readback, bytesPerRow: 256, rowsPerImage: samples.length },
    { width: 1, height: samples.length, depthOrArrayLayers: 1 },
  );
  gpu.queue.submit([encoder.finish()]);
  const validationError = await gpu.popErrorScope();
  if (validationError) throw new Error("Readback validation error: " + validationError.message);
  await gpu.queue.onSubmittedWorkDone();
  await readback.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(readback.getMappedRange());
  let maxAbsoluteError = 0;
  const lines: string[] = [];
  for (let index = 0; index < samples.length; index += 1) {
    const sample = samples[index]!;
    const actualBits = [
      words[index * 128]!, words[index * 128 + 1]!,
      words[index * 128 + 2]!, words[index * 128 + 3]!,
    ];
    const actual = actualBits.map(halfToFloat);
    for (let channel = 0; channel < 4; channel += 1) {
      const error = Math.abs(actual[channel]! - sample.expected[channel]!);
      maxAbsoluteError = Math.max(maxAbsoluteError, error);
      if (!Number.isFinite(actual[channel]) || error > 1e-6) {
        throw new Error(sample.label + " channel " + channel + ": GPU=" + actual[channel] +
          " (0x" + actualBits[channel]!.toString(16) + "), expected=" + sample.expected[channel] +
          " (abs error " + error + ").");
      }
    }
    lines.push("PASS " + sample.label);
  }
  readback.unmap();
  oldPair.dispose();
  if (!oldPair.disposed || candidate.disposed) throw new Error("Successful candidate/old-pair lifetime check failed.");
  lines.push("PASS old texture pair stayed alive through candidate upload and was disposed after successful readback.");
  lines.push("PASS candidate peak bytes=" + candidate.candidatePeakBytes + " includes old+candidate texture storage.");
  lines.push("PASS round-to-nearest-even ties/subnormals, all face layers/rows, both distinct mips, all LUT texels, and alpha.");
  lines.push("max absolute channel error=" + maxAbsoluteError.toExponential(3) + ".");
  report.push(...lines);
  writeStatus();
  for (const resource of transient) resource.destroy();
  transient.length = 0;
  for (const resource of candidates) resource.dispose();
  candidates.length = 0;
  expectedDeviceDestroy = true;
  gpu.destroy();
}

void run().catch((error) => {
  report.push("FAIL " + (error instanceof Error ? error.stack || error.message : String(error)));
  writeStatus();
  for (const resource of transient) {
    try { resource.destroy(); } catch { /* Continue cleanup after partial setup. */ }
  }
  transient.length = 0;
  for (const resource of candidates) {
    try { resource.dispose(); } catch { /* Continue cleanup after partial setup. */ }
  }
  candidates.length = 0;
  if (device) {
    expectedDeviceDestroy = true;
    try { device.destroy(); } catch { /* Device may already be lost. */ }
  }
});
