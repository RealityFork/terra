import { convertRadianceStandardRgbToLinearSrgb } from "../../../src/terra/lighting/environment/radiance-color.ts";
import { terraViewerShader } from "../../../src/terra/viewer/materials/viewer-shader.ts";
import { withTerraSpecularIbl } from "../../../src/terra/lighting/environment/specular-ibl-shader.ts";

const status = document.querySelector<HTMLPreElement>("#result");
if (!status) throw new Error("Specular yaw fixture is missing #result.");
const report: string[] = [];
const resources: Array<{ destroy(): void }> = [];
let device: GPUDevice | undefined;
let expectedDeviceDestroy = false;
function writeStatus(): void { status!.textContent = report.join("\n"); }

function floatToHalf(value: number): number {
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
  if (exponent >= 31) throw new RangeError("Fixture radiance exceeds rgba16float.");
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
function normalized(v: readonly number[]): [number, number, number] {
  const length = Math.hypot(v[0]!, v[1]!, v[2]!);
  if (!(length > 0) || !Number.isFinite(length)) throw new RangeError("Fixture direction is invalid.");
  return [v[0]! / length, v[1]! / length, v[2]! / length];
}
function rotateY(v: readonly number[], yaw: number): [number, number, number] {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [c * v[0]! + s * v[2]!, v[1]!, -s * v[0]! + c * v[2]!];
}
function reflection(normalInput: readonly number[], viewInput: readonly number[]): [number, number, number] {
  const n = normalized(normalInput), v = normalized(viewInput);
  const noV = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
  return normalized([2 * noV * n[0] - v[0], 2 * noV * n[1] - v[1], 2 * noV * n[2] - v[2]]);
}
function faceForAxis(v: readonly number[]): number {
  const x = v[0]!, y = v[1]!, z = v[2]!;
  if (Math.abs(x) >= Math.abs(y) && Math.abs(x) >= Math.abs(z)) return x >= 0 ? 0 : 1;
  if (Math.abs(y) >= Math.abs(z)) return y >= 0 ? 2 : 3;
  return z >= 0 ? 4 : 5;
}

const h = Math.SQRT1_2;
interface YawCase {
  readonly label: string;
  readonly normal: readonly [number, number, number];
  readonly view: readonly [number, number, number];
  readonly yaw: number;
  readonly expectedOriginalFace: number | null;
  readonly expectedWorldFace: number | null;
  readonly expectedBlack?: boolean;
}
const cases: readonly YawCase[] = [
  { label: "zero yaw, world +X", normal: [h, 0, h], view: [0, 0, 1], yaw: 0, expectedOriginalFace: 0, expectedWorldFace: 0 },
  { label: "+90 yaw, rotated +X light is world -Z", normal: [0, h, -h], view: [0, 1, 0], yaw: Math.PI / 2, expectedOriginalFace: 0, expectedWorldFace: 5 },
  { label: "-90 yaw, rotated +X light is world +Z", normal: [0, h, h], view: [0, 1, 0], yaw: -Math.PI / 2, expectedOriginalFace: 0, expectedWorldFace: 4 },
  { label: "+90 yaw, world +Z maps to source -X", normal: [0, 0, 1], view: [0, 0, 1], yaw: Math.PI / 2, expectedOriginalFace: 1, expectedWorldFace: 4 },
  { label: "-90 yaw, world -Z maps to source -X", normal: [0, h, -h], view: [0, 1, 0], yaw: -Math.PI / 2, expectedOriginalFace: 1, expectedWorldFace: 5 },
  { label: "tangent NoV=0 retains LUT endpoint response", normal: [0, 0, 1], view: [1, 0, 0], yaw: 0, expectedOriginalFace: 1, expectedWorldFace: 1 },
  { label: "backside NoV<0 returns zero", normal: [0, 0, 1], view: [0, 0, -1], yaw: 0, expectedOriginalFace: null, expectedWorldFace: null, expectedBlack: true },
];
const faceColors: readonly (readonly [number, number, number])[] = [
  [8, 1, 0.5], [1, 8, 0.5], [0.5, 1, 8], [4, 0.5, 1], [1, 0.5, 4], [8, 4, 0.5],
];

function extractProductionSpecularWgsl(): string {
  const composed = withTerraSpecularIbl(terraViewerShader);
  const startMarker = "struct TerraSpecularIblControls";
  const endMarker = "struct VertexInput";
  const start = composed.indexOf(startMarker);
  const end = composed.indexOf(endMarker, start);
  if (start < 0 || end < 0) throw new Error("Could not isolate specular WGSL declarations from the composed viewer shader.");
  return composed.slice(start, end);
}

function makeTestShader(): string {
  return [
    extractProductionSpecularWgsl(),
    "struct YawCase { normal: vec4<f32>, view: vec4<f32>, yaw: vec4<f32>, }",
    "@group(1) @binding(0) var<storage, read> yawCases: array<YawCase>;",
    "struct YawVertexOut { @builtin(position) position: vec4<f32>, }",
    "@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> YawVertexOut {",
    "  let positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));",
    "  var output: YawVertexOut; output.position = vec4<f32>(positions[index], 0.0, 1.0); return output;",
    "}",
    "@fragment fn fragmentMain(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {",
    "  let sample = yawCases[u32(pixel.y)];",
    "  return vec4<f32>(terraEvaluateSpecularIbl(sample.normal.xyz, sample.view.xyz, 0.0, vec3<f32>(1.0)), 1.0);",
    "}",
  ].join("\n");
}

function createCube(gpu: GPUDevice): GPUTexture {
  const cube = gpu.createTexture({
    label: "asymmetric source environment for positive and negative yaw",
    size: { width: 1, height: 1, depthOrArrayLayers: 6 },
    mipLevelCount: 1,
    format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  resources.push(cube);
  for (let face = 0; face < faceColors.length; face += 1) {
    const rgb = faceColors[face]!;
    const packed = new Uint16Array([floatToHalf(rgb[0]), floatToHalf(rgb[1]), floatToHalf(rgb[2]), 0x3c00]);
    gpu.queue.writeTexture(
      { texture: cube, origin: { x: 0, y: 0, z: face } },
      packed,
      { offset: 0, bytesPerRow: 8, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
  }
  return cube;
}

function createLut(gpu: GPUDevice): GPUTexture {
  const lut = gpu.createTexture({
    label: "ideal test DFG with A=1 and B=0",
    size: { width: 1, height: 1 },
    format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  resources.push(lut);
  gpu.queue.writeTexture(
    { texture: lut },
    new Uint16Array([0x3c00, 0, 0, 0x3c00]),
    { offset: 0, bytesPerRow: 8, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  return lut;
}

function createCasesBuffer(gpu: GPUDevice): GPUBuffer {
  const data = new Float32Array(cases.length * 12);
  cases.forEach((item, index) => {
    const base = index * 12;
    data.set([item.normal[0], item.normal[1], item.normal[2], 0], base);
    data.set([item.view[0], item.view[1], item.view[2], 0], base + 4);
    data.set([0, 0, 0, 0], base + 8);
  });
  const buffer = gpu.createBuffer({
    label: "seven yaw and NoV probes",
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  resources.push(buffer);
  gpu.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

function createBindGroups(
  gpu: GPUDevice,
  pipeline: GPURenderPipeline,
  cube: GPUTexture,
  lut: GPUTexture,
  sampler: GPUSampler,
  caseBuffer: GPUBuffer,
): { readonly sceneGroups: readonly GPUBindGroup[]; readonly caseGroup: GPUBindGroup } {
  const sceneLayout = pipeline.getBindGroupLayout(0);
  const sceneGroups = cases.map((item, index) => {
    const controls = gpu.createBuffer({
      label: "specular controls for case " + index,
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    resources.push(controls);
    gpu.queue.writeBuffer(controls, 0, new Float32Array([1, item.yaw, 0, 0]));
    return gpu.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 3, resource: cube.createView({ dimension: "cube" }) },
        { binding: 4, resource: sampler },
        { binding: 5, resource: lut.createView() },
        { binding: 6, resource: sampler },
        { binding: 7, resource: { buffer: controls } },
      ],
    });
  });
  const caseGroup = gpu.createBindGroup({
    layout: pipeline.getBindGroupLayout(1),
    entries: [{ binding: 0, resource: { buffer: caseBuffer } }],
  });
  return { sceneGroups, caseGroup };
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
  gpu.pushErrorScope("validation");

  const cube = createCube(gpu);
  const lut = createLut(gpu);
  const caseBuffer = createCasesBuffer(gpu);
  const sampler = gpu.createSampler({ minFilter: "nearest", magFilter: "nearest", mipmapFilter: "nearest" });
  const module = gpu.createShaderModule({ label: "production specular WGSL yaw and NoV probe", code: makeTestShader() });
  const pipeline = gpu.createRenderPipeline({
    label: "specular IBL yaw and NoV probe",
    layout: "auto",
    vertex: { module, entryPoint: "vertexMain" },
    fragment: { module, entryPoint: "fragmentMain", targets: [{ format: "rgba16float" }] },
    primitive: { topology: "triangle-list" },
  });
  const bindGroups = createBindGroups(gpu, pipeline, cube, lut, sampler, caseBuffer);
  const target = gpu.createTexture({
    label: "seven specular IBL probes rgba16float target",
    size: { width: 1, height: cases.length },
    format: "rgba16float",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  resources.push(target);
  const readback = gpu.createBuffer({
    label: "seven specular IBL probes readback",
    size: 256 * cases.length,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  resources.push(readback);

  const encoder = gpu.createCommandEncoder({ label: "render production specular yaw and NoV probes" });
  for (let index = 0; index < cases.length; index += 1) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: index === 0 ? "clear" : "load",
        storeOp: "store",
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroups.sceneGroups[index]!);
    pass.setBindGroup(1, bindGroups.caseGroup);
    pass.setScissorRect(0, index, 1, 1);
    pass.draw(3);
    pass.end();
  }
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: readback, bytesPerRow: 256, rowsPerImage: cases.length },
    { width: 1, height: cases.length, depthOrArrayLayers: 1 },
  );
  gpu.queue.submit([encoder.finish()]);
  const validationError = await gpu.popErrorScope();
  if (validationError) throw new Error("WebGPU validation error: " + validationError.message);
  await gpu.queue.onSubmittedWorkDone();

  await readback.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(readback.getMappedRange());
  const actual = cases.map((_, index) => [
    halfToFloat(words[index * 128]!),
    halfToFloat(words[index * 128 + 1]!),
    halfToFloat(words[index * 128 + 2]!),
  ]);
  readback.unmap();

  let maxError = 0;
  const lines: string[] = [];
  for (let index = 0; index < cases.length; index += 1) {
    const item = cases[index]!;
    const observed = actual[index]!;
    let expected: readonly number[];
    if (item.expectedBlack) {
      expected = [0, 0, 0];
    } else {
      const worldReflection = reflection(item.normal, item.view);
      const sourceDirection = rotateY(worldReflection, -item.yaw);
      const actualExpectedFace = faceForAxis(sourceDirection);
      if (faceForAxis(worldReflection) !== item.expectedWorldFace || actualExpectedFace !== item.expectedOriginalFace) {
        throw new Error("CPU yaw fixture setup failed for " + item.label + ": source direction " + sourceDirection);
      }
      expected = Array.from(
        convertRadianceStandardRgbToLinearSrgb(faceColors[item.expectedOriginalFace!]!),
      );
    }
    for (let channel = 0; channel < 3; channel += 1) {
      const error = Math.abs(observed[channel]! - expected[channel]!);
      maxError = Math.max(maxError, error);
      if (!Number.isFinite(observed[channel]) || error > 0.025) {
        throw new Error("GPU/CPU mismatch for " + item.label + " channel " + channel +
          ": GPU=" + observed[channel] + " expected=" + expected[channel] + " error=" + error);
      }
    }
    lines.push("PASS " + item.label + ": GPU=" + observed.map((value) => value.toFixed(3)));
  }
  lines.push("PASS positive yaw rotates source +X toward world -Z; inverse cubemap lookup agrees at +90/-90 degrees.");
  lines.push("PASS tangent NoV=0 keeps the LUT endpoint; backside NoV<0 is black.");
  lines.push("max absolute channel error=" + maxError.toFixed(5) + ".");
  report.push(...lines);
  writeStatus();
  for (const resource of resources) resource.destroy();
  resources.length = 0;
  expectedDeviceDestroy = true;
  gpu.destroy();
}

void run().catch((error) => {
  report.push("FAIL " + (error instanceof Error ? error.stack || error.message : String(error)));
  writeStatus();
  for (const resource of resources) {
    try { resource.destroy(); } catch { /* Continue cleanup after partial setup. */ }
  }
  resources.length = 0;
  if (device) {
    expectedDeviceDestroy = true;
    try { device.destroy(); } catch { /* Device may already be lost. */ }
  }
});
