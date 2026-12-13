import { convertRadianceStandardRgbToLinearSrgb } from "../../../src/terra/lighting/environment/radiance-color.ts";
import { terraViewerShader } from "../../../src/terra/viewer/materials/viewer-shader.ts";
import { withTerraSpecularIbl } from "../../../src/terra/lighting/environment/specular-ibl-shader.ts";

const status = document.querySelector<HTMLPreElement>("#result");
if (!status) throw new Error("Radiance color GPU probe is missing #result.");
const report: string[] = [];
const resources: Array<{ destroy(): void }> = [];
let device: GPUDevice | undefined;
let expectedDeviceDestroy = false;
function writeStatus(): void { status!.textContent = report.join("\n"); }

interface Probe {
  readonly source: readonly [number, number, number];
  readonly direct: readonly [number, number, number];
  readonly emissive: readonly [number, number, number];
  readonly label: string;
}
const probes: readonly Probe[] = [
  {
    label: "Radiance green retains negative sRGB red; direct red is added before final clamp",
    source: [0, 1, 0], direct: [0.05, 0, 0], emissive: [0, 0, 0],
  },
  {
    label: "Radiance green plus insufficient direct red clamps only after addition",
    source: [0, 1, 0], direct: [0.01, 0, 0], emissive: [0, 0, 0],
  },
  {
    label: "signed Radiance input remains unclipped through the matrix",
    source: [-0.2, 0.05, 0.1], direct: [0.1, 0.02, 0.02], emissive: [0, 0, 0],
  },
  {
    label: "HDR Radiance values stay linear and above one",
    source: [8, 4, 2], direct: [0.1, 0.2, 0.3], emissive: [0.05, 0, 0],
  },
  {
    label: "Radiance red primary keeps its above-one linear response",
    source: [1, 0, 0], direct: [0, 0, 0], emissive: [0, 0, 0],
  },
];

function extractProductionColorWgsl(): string {
  const composed = withTerraSpecularIbl(terraViewerShader);
  const startMarker = "fn terraRadianceStandardRgbToLinearSrgb";
  const endMarker = "\nfn terraSpecularIblRotateY";
  const start = composed.indexOf(startMarker);
  const end = composed.indexOf(endMarker, start);
  if (start < 0 || end < 0) {
    throw new Error("Could not isolate production Radiance color conversion WGSL.");
  }
  return composed.slice(start, end);
}
function makeShader(): string {
  return [
    extractProductionColorWgsl(),
    "struct ColorProbe { source: vec4<f32>, direct: vec4<f32>, emissive: vec4<f32>, }",
    "@group(0) @binding(0) var<storage, read> probes: array<ColorProbe>;",
    "struct VertexOut { @builtin(position) position: vec4<f32>, }",
    "struct FragmentOut { @location(0) converted: vec4<f32>, @location(1) composite: vec4<f32>, }",
    "@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {",
    "  let p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));",
    "  var o: VertexOut; o.position = vec4<f32>(p[index], 0.0, 1.0); return o;",
    "}",
    "@fragment fn fragmentMain(@builtin(position) position: vec4<f32>) -> FragmentOut {",
    "  let probe = probes[u32(position.y)];",
    "  let converted = terraRadianceStandardRgbToLinearSrgb(probe.source.xyz);",
    "  let beforeFinalClamp = converted + probe.direct.xyz + probe.emissive.xyz;",
    "  var output: FragmentOut;",
    "  output.converted = vec4<f32>(converted, 1.0);",
    "  output.composite = vec4<f32>(clamp(beforeFinalClamp, vec3<f32>(0.0), vec3<f32>(65504.0)), 1.0);",
    "  return output;",
    "}",
  ].join("\n");
}
function makeProbeBuffer(gpu: GPUDevice): GPUBuffer {
  const data = new Float32Array(probes.length * 12);
  probes.forEach((probe, index) => {
    const offset = index * 12;
    data.set([...probe.source, 0], offset);
    data.set([...probe.direct, 0], offset + 4);
    data.set([...probe.emissive, 0], offset + 8);
  });
  const buffer = gpu.createBuffer({
    label: "Radiance color transform probes",
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  resources.push(buffer);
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

  const probeBuffer = makeProbeBuffer(gpu);
  gpu.pushErrorScope("validation");
  const module = gpu.createShaderModule({ label: "production Radiance color conversion WGSL probe", code: makeShader() });
  const pipeline = gpu.createRenderPipeline({
    label: "Radiance color transform plus direct composition probe",
    layout: "auto",
    vertex: { module, entryPoint: "vertexMain" },
    fragment: {
      module,
      entryPoint: "fragmentMain",
      targets: [{ format: "rgba16float" }, { format: "rgba16float" }],
    },
    primitive: { topology: "triangle-list" },
  });
  const bindGroup = gpu.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: probeBuffer } }],
  });
  const targets = [0, 1].map((index) => {
    const target = gpu.createTexture({
      label: "Radiance color probe target " + index,
      size: { width: 1, height: probes.length },
      format: "rgba16float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    resources.push(target);
    return target;
  });
  const rowPitch = 256;
  const planeBytes = rowPitch * probes.length;
  const readback = gpu.createBuffer({
    label: "Radiance color transform readback",
    size: planeBytes * 2,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  resources.push(readback);
  const encoder = gpu.createCommandEncoder({ label: "evaluate signed Radiance matrix and direct addition" });
  const pass = encoder.beginRenderPass({
    colorAttachments: targets.map((target) => ({
      view: target.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear" as const,
      storeOp: "store" as const,
    })),
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
  for (let index = 0; index < targets.length; index += 1) {
    encoder.copyTextureToBuffer(
      { texture: targets[index]! },
      { buffer: readback, offset: index * planeBytes, bytesPerRow: rowPitch, rowsPerImage: probes.length },
      { width: 1, height: probes.length, depthOrArrayLayers: 1 },
    );
  }
  gpu.queue.submit([encoder.finish()]);
  const validationError = await gpu.popErrorScope();
  if (validationError) throw new Error("Color probe validation error: " + validationError.message);
  await gpu.queue.onSubmittedWorkDone();
  await readback.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(readback.getMappedRange());
  const actualConverted: number[][] = [];
  const actualComposite: number[][] = [];
  let maxAbsoluteError = 0;
  const lines: string[] = [];
  for (let index = 0; index < probes.length; index += 1) {
    const converted = [0, 1, 2].map((channel) =>
      halfToFloat(words[index * 128 + channel]!));
    const composite = [0, 1, 2].map((channel) =>
      halfToFloat(words[planeBytes / 2 + index * 128 + channel]!));
    actualConverted.push(converted);
    actualComposite.push(composite);
    const cpu64 = convertRadianceStandardRgbToLinearSrgb(probes[index]!.source);
    for (let channel = 0; channel < 3; channel += 1) {
      const error = Math.abs(converted[channel]! - cpu64[channel]!);
      maxAbsoluteError = Math.max(maxAbsoluteError, error);
      const tolerance = Math.max(0.001, Math.abs(cpu64[channel]!) * 0.0005);
      if (!Number.isFinite(converted[channel]) || error > tolerance) {
        throw new Error(probes[index]!.label + " conversion channel " + channel +
          ": GPU=" + converted[channel] + ", CPU=" + cpu64[channel] + ", error=" + error);
      }
      const cpuComposite = Math.min(65504, Math.max(0,
        cpu64[channel]! + probes[index]!.direct[channel]! + probes[index]!.emissive[channel]!));
      const compositeError = Math.abs(composite[channel]! - cpuComposite);
      maxAbsoluteError = Math.max(maxAbsoluteError, compositeError);
      const compositeTolerance = Math.max(0.001, Math.abs(cpuComposite) * 0.0005);
      if (!Number.isFinite(composite[channel]) || compositeError > compositeTolerance) {
        throw new Error(probes[index]!.label + " post-add clamp channel " + channel +
          ": GPU=" + composite[channel] + ", CPU=" + cpuComposite + ", error=" + compositeError);
      }
    }
  }
  readback.unmap();
  if (!(actualConverted[0]![0]! < 0 && actualComposite[0]![0]! > 0 &&
      actualComposite[0]![0]! < probes[0]!.direct[0])) {
    throw new Error("Out-of-gamut Radiance green was clipped before direct-light addition.");
  }
  if (actualComposite[1]![0] !== 0) {
    throw new Error("Negative green-induced red contribution should clamp only after addition.");
  }
  if (!(actualConverted[3]![0]! > 1 && actualComposite[3]![0]! > 1)) {
    throw new Error("HDR linear RGB above one was not preserved before tone mapping.");
  }
  for (let index = 0; index < probes.length; index += 1) {
    lines.push("PASS " + probes[index]!.label);
  }
  lines.push("PASS signed green contribution is preserved until direct addition, then final linear clamp.");
  lines.push("PASS Radiance-standard RGB → linear-sRGB matrix agrees with CPU; no tone mapping is applied here.");
  lines.push("max absolute channel error=" + maxAbsoluteError.toExponential(3) + ".");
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
