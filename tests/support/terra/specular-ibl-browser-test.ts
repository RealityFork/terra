import {
  evaluateSpecularSplitSum,
  prefilterSpecularEnvironment,
  integrateSpecularBrdfLut,
  type LinearEnvironment,
  type Vec3,
} from "../../../src/terra/lighting/environment/specular-ibl.ts";

const canvas = document.querySelector<HTMLCanvasElement>("#specular-canvas");
const status = document.querySelector<HTMLPreElement>("#specular-status");
if (!canvas || !status) throw new Error("Specular IBL demo is missing expected DOM elements.");
const resources: Array<{ destroy(): void }> = [];
let activeDevice: GPUDevice | undefined;
const report: string[] = [];
let expectedDeviceDestroy = false;
function writeStatus(): void { status!.textContent = report.join("\n"); }

function halfBits(value: number): number {
  if (!Number.isFinite(value)) throw new RangeError("Refusing to upload non-finite half-float.");
  if (Math.abs(value) > 65504) throw new RangeError("Radiance exceeds finite rgba16float range.");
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
  if (exponent >= 31) throw new RangeError("Radiance exceeds finite rgba16float range.");
  return sign | (exponent << 10) | roundedMantissa;
}
function halfValue(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}
function align(value: number, multiple: number): number { return Math.ceil(value / multiple) * multiple; }

interface NumericSample {
  readonly roughness: number;
  readonly noV: number;
  readonly maxMip: number;
  readonly f0: Vec3;
}
function createSampleBuffer(device: GPUDevice, samples: readonly NumericSample[], label: string): GPUBuffer {
  const data = new Float32Array(samples.length * 8);
  samples.forEach((sample, index) => {
    const offset = index * 8;
    data.set([sample.roughness, sample.noV, sample.maxMip, 0,
      sample.f0[0], sample.f0[1], sample.f0[2], 0], offset);
  });
  const buffer = device.createBuffer({
    label,
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  resources.push(buffer);
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

function makeEnvironment(width: number, height: number, uniform: boolean, light: Vec3 = [0.25, 0.88, -0.4]): LinearEnvironment {
  const rgb = new Float32Array(width * height * 3);
  const ll = Math.hypot(...light);
  for (let y = 0; y < height; y += 1) {
    const theta = Math.PI * (y + 0.5) / height;
    for (let x = 0; x < width; x += 1) {
      const phi = 2 * Math.PI * (x + 0.5) / width - Math.PI;
      const d: Vec3 = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
      const offset = (y * width + x) * 3;
      if (uniform) {
        rgb.set([4, 1.5, 0.25], offset);
      } else {
        const sun = Math.max((d[0] * light[0] + d[1] * light[1] + d[2] * light[2]) / ll, 0);
        const horizon = Math.max(d[1], 0);
        rgb[offset] = 0.08 + 28 * Math.pow(sun, 40) + 0.2 * horizon;
        rgb[offset + 1] = 0.12 + 18 * Math.pow(sun, 40) + 0.35 * horizon;
        rgb[offset + 2] = 0.18 + 8 * Math.pow(sun, 40) + 0.55 * horizon;
      }
    }
  }
  return { width, height, rgb };
}

function createCubeTexture(
  device: GPUDevice,
  prefilter: ReturnType<typeof prefilterSpecularEnvironment>,
  label: string,
): GPUTexture {
  if (prefilter.faceSize > device.limits.maxTextureDimension2D) {
    throw new RangeError("Cube face size exceeds maxTextureDimension2D.");
  }
  if (device.limits.maxTextureArrayLayers < 6) throw new RangeError("Device cannot create a six-layer cube view.");
  const texture = device.createTexture({
    label,
    size: { width: prefilter.faceSize, height: prefilter.faceSize, depthOrArrayLayers: 6 },
    mipLevelCount: prefilter.levels.length,
    dimension: "2d",
    format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  resources.push(texture);
  for (let mip = 0; mip < prefilter.levels.length; mip += 1) {
    const level = prefilter.levels[mip]!;
    const rowBytes = align(level.size * 8, 256);
    for (let face = 0; face < 6; face += 1) {
      const source = level.faces[face]!;
      const bytes = new Uint8Array(rowBytes * level.size);
      const packed = new Uint16Array(bytes.buffer);
      const rowHalfStride = rowBytes / 2;
      for (let y = 0; y < level.size; y += 1) {
        for (let x = 0; x < level.size; x += 1) {
          const s = (y * level.size + x) * 3;
          const d = y * rowHalfStride + x * 4;
          packed[d] = halfBits(source[s]!);
          packed[d + 1] = halfBits(source[s + 1]!);
          packed[d + 2] = halfBits(source[s + 2]!);
          packed[d + 3] = halfBits(1);
        }
      }
      device.queue.writeTexture(
        { texture, origin: { x: 0, y: 0, z: face }, mipLevel: mip },
        bytes,
        { offset: 0, bytesPerRow: rowBytes, rowsPerImage: level.size },
        { width: level.size, height: level.size, depthOrArrayLayers: 1 },
      );
    }
  }
  return texture;
}
function createBrdfTexture(device: GPUDevice, lut: ReturnType<typeof integrateSpecularBrdfLut>): GPUTexture {
  const texture = device.createTexture({
    label: "linear DFG split-sum A/B LUT",
    size: { width: lut.width, height: lut.height },
    format: "rgba16float",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  resources.push(texture);
  const rowBytes = align(lut.width * 8, 256);
  const bytes = new Uint8Array(rowBytes * lut.height);
  const packed = new Uint16Array(bytes.buffer);
  const rowHalfStride = rowBytes / 2;
  for (let y = 0; y < lut.height; y += 1) {
    for (let x = 0; x < lut.width; x += 1) {
      const source = (y * lut.width + x) * 2;
      const d = y * rowHalfStride + x * 4;
      packed[d] = halfBits(lut.ab[source]!);
      packed[d + 1] = halfBits(lut.ab[source + 1]!);
      packed[d + 2] = halfBits(0);
      packed[d + 3] = halfBits(1);
    }
  }
  device.queue.writeTexture(
    { texture }, bytes,
    { offset: 0, bytesPerRow: rowBytes, rowsPerImage: lut.height },
    { width: lut.width, height: lut.height, depthOrArrayLayers: 1 },
  );
  return texture;
}
async function readRgb16(buffer: GPUBuffer, pixelCount: number): Promise<Array<[number, number, number]>> {
  await buffer.mapAsync(GPUMapMode.READ);
  const values = new Uint16Array(buffer.getMappedRange().slice(0, pixelCount * 8));
  const pixels: Array<[number, number, number]> = [];
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const offset = pixel * 4;
    pixels.push([halfValue(values[offset]!), halfValue(values[offset + 1]!), halfValue(values[offset + 2]!)]);
  }
  buffer.unmap();
  return pixels;
}

function shaderCode(): string {
  return [
    "struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32>, }",
    "struct NumericSample { data: vec4<f32>, f0: vec4<f32>, }",
    "@group(0) @binding(0) var environmentMap: texture_cube<f32>;",
    "@group(0) @binding(1) var environmentSampler: sampler;",
    "@group(0) @binding(2) var brdfMap: texture_2d<f32>;",
    "@group(0) @binding(3) var brdfSampler: sampler;",
    "@group(0) @binding(4) var<storage, read> numericSamples: array<NumericSample>;",
    "@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {",
    " let p = array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0));",
    " var out: VertexOut; out.position=vec4<f32>(p[index],0.0,1.0); out.uv=p[index]*0.5+vec2<f32>(0.5); return out; }",
    "fn shade(normal: vec3<f32>, viewInput: vec3<f32>, roughness: f32, noV: f32, f0: vec3<f32>, maxMip: f32) -> vec3<f32> {",
    " let n=normalize(normal); let view=normalize(viewInput);",
    " let reflection=normalize(2.0*dot(n,view)*n-view);",
    " let env=textureSampleLevel(environmentMap,environmentSampler,reflection,roughness*maxMip).rgb;",
    " let lutSize=vec2<f32>(textureDimensions(brdfMap,0));",
    " let dfgUv=vec2<f32>(clamp(noV,0.5/lutSize.x,1.0-0.5/lutSize.x),(clamp(roughness,0.0,1.0)*(lutSize.y-1.0)+0.5)/lutSize.y);",
    " let dfg=textureSampleLevel(brdfMap,brdfSampler,dfgUv,0.0).rg;",
    " return env*(f0*dfg.x+vec3<f32>(dfg.y)); }",
    "fn displayMap(c: vec3<f32>) -> vec3<f32> { let m=c/(c+vec3<f32>(1.0)); return pow(max(m,vec3<f32>(0.0)),vec3<f32>(1.0/2.2)); }",
    "@fragment fn sphereFragment(input: VertexOut) -> @location(0) vec4<f32> {",
    " let p=vec2<f32>(input.uv.x*2.0-1.0,1.0-input.uv.y*2.0); let r2=dot(p,p);",
    " if (r2>1.0) { discard; } let n=vec3<f32>(p,sqrt(max(0.0,1.0-r2)));",
    " return vec4<f32>(displayMap(shade(n,vec3<f32>(0.0,0.0,1.0),0.38,max(n.z,0.001),vec3<f32>(0.72,0.42,0.12),5.0)),1.0); }",
    "@fragment fn numericFragment(input: VertexOut) -> @location(0) vec4<f32> {",
    " let index=min(u32(input.position.x),arrayLength(&numericSamples)-1u); let sample=numericSamples[index];",
    " let roughness=sample.data.x; let noV=sample.data.y; let maxMip=sample.data.z;",
    " let view=vec3<f32>(sqrt(max(0.0,1.0-noV*noV)),0.0,noV);",
    " return vec4<f32>(shade(vec3<f32>(0.0,0.0,1.0),view,roughness,noV,sample.f0.rgb,maxMip),1.0); }",
    "@fragment fn environmentOnlyFragment(input: VertexOut) -> @location(0) vec4<f32> {",
    " let index=min(u32(input.position.x),arrayLength(&numericSamples)-1u); let sample=numericSamples[index];",
    " let reflection=vec3<f32>(0.0,0.0,1.0);",
    " return vec4<f32>(textureSampleLevel(environmentMap,environmentSampler,reflection,sample.data.x*sample.data.z).rgb,1.0); }",
  ].join("\n");
}

async function main(): Promise<void> {
  try {
    if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU adapter is available.");
    const device = await adapter.requestDevice();
    activeDevice = device;
    device.addEventListener("uncapturederror", (event) => {
      report.push("FAIL uncaptured GPU error: " + (event as GPUUncapturedErrorEvent).error.message);
      writeStatus();
    });
    void device.lost.then((info) => { if (!expectedDeviceDestroy) { report.push("FAIL device lost: " + info.message); writeStatus(); } });

    const prefilterStart = performance.now();
    const visualPrefilter = prefilterSpecularEnvironment(makeEnvironment(128, 64, false), { faceSize: 32, sampleCount: 64 });
    const uniformPrefilter = prefilterSpecularEnvironment(makeEnvironment(16, 8, true), { faceSize: 8, sampleCount: 64 });
    const spotPrefilter = prefilterSpecularEnvironment(makeEnvironment(128, 64, false, [0, 0, 1]), { faceSize: 31, sampleCount: 128 });
    const prefilterMilliseconds = performance.now() - prefilterStart;
    const lutStart = performance.now();
    const lut = integrateSpecularBrdfLut({ width: 64, height: 64, sampleCount: 128 });
    const lutMilliseconds = performance.now() - lutStart;
    const cpuReferenceLut = integrateSpecularBrdfLut({ width: 64, height: 64, sampleCount: 1024 });

    device.pushErrorScope("validation");
    const context = canvas!.getContext("webgpu");
    if (!context) throw new Error("Could not acquire WebGPU canvas context.");
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format: canvasFormat, alphaMode: "opaque" });
    const visualTexture = createCubeTexture(device, visualPrefilter, "roughness prefiltered HDR environment");
    const uniformTexture = createCubeTexture(device, uniformPrefilter, "uniform HDR environment for numeric reference");
    const spotTexture = createCubeTexture(device, spotPrefilter, "directional HDR spot for roughness readback");
    const brdfTexture = createBrdfTexture(device, lut);
    const uniformSamples: readonly NumericSample[] = [
      { roughness: 0.01, noV: 0.25, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 0.01, noV: 0, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 0.01, noV: 1, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 0, noV: 0.25, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 1, noV: 0.25, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 0.1, noV: 0.5, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 0.25, noV: 0.25, maxMip: uniformPrefilter.levels.length - 1, f0: [0.04, 0.04, 0.04] },
      { roughness: 0.5, noV: 1.0, maxMip: uniformPrefilter.levels.length - 1, f0: [0.8, 0.4, 0.04] },
      { roughness: 0.8, noV: 0.9, maxMip: uniformPrefilter.levels.length - 1, f0: [1, 1, 1] },
    ];
    const spotSamples: readonly NumericSample[] = [
      { roughness: 0, noV: 1, maxMip: spotPrefilter.levels.length - 1, f0: [0, 0, 0] },
      { roughness: 0.8, noV: 1, maxMip: spotPrefilter.levels.length - 1, f0: [0, 0, 0] },
    ];
    const visualSampleBuffer = createSampleBuffer(device, [
      { roughness: 0.38, noV: 1, maxMip: visualPrefilter.levels.length - 1, f0: [0.72, 0.42, 0.12] },
    ], "sphere sample parameters");
    const uniformSampleBuffer = createSampleBuffer(device, uniformSamples, "uniform environment parameter matrix");
    const spotSampleBuffer = createSampleBuffer(device, spotSamples, "spot environment roughness pair");
    const envSampler = device.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear" });
    const brdfSampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
    const layout = device.createBindGroupLayout({
      label: "prefiltered environment and DFG LUT",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "cube" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage", minBindingSize: 32 } },
      ],
    });
    const module = device.createShaderModule({ label: "Terra split-sum specular IBL", code: shaderCode() });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const visualPipeline = device.createRenderPipeline({
      label: "HDR roughness-aware specular sphere",
      layout: pipelineLayout,
      vertex: { module, entryPoint: "vertexMain" },
      fragment: { module, entryPoint: "sphereFragment", targets: [{ format: canvasFormat }] },
      primitive: { topology: "triangle-list" },
    });
    const numericPipeline = device.createRenderPipeline({
      label: "linear HDR parameter matrix readback",
      layout: pipelineLayout,
      vertex: { module, entryPoint: "vertexMain" },
      fragment: { module, entryPoint: "numericFragment", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" },
    });
    const environmentPipeline = device.createRenderPipeline({
      label: "roughness-only environment readback",
      layout: pipelineLayout,
      vertex: { module, entryPoint: "vertexMain" },
      fragment: { module, entryPoint: "environmentOnlyFragment", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" },
    });
    const bind = (texture: GPUTexture, samples: GPUBuffer) => device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: texture.createView({ dimension: "cube" }) },
        { binding: 1, resource: envSampler },
        { binding: 2, resource: brdfTexture.createView() },
        { binding: 3, resource: brdfSampler },
        { binding: 4, resource: { buffer: samples } },
      ],
    });
    const visualGroup = bind(visualTexture, visualSampleBuffer);
    const uniformGroup = bind(uniformTexture, uniformSampleBuffer);
    const spotGroup = bind(spotTexture, spotSampleBuffer);
    const makeReadbackTarget = (width: number, label: string) => {
      const texture = device.createTexture({
        label: label + " texture",
        size: { width, height: 1 },
        format: "rgba16float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const buffer = device.createBuffer({
        label: label + " buffer",
        size: 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      resources.push(texture, buffer);
      return { texture, buffer, width };
    };
    const uniformTarget = makeReadbackTarget(uniformSamples.length, "uniform HDR numeric matrix");
    const spotTarget = makeReadbackTarget(spotSamples.length, "spot roughness pair");
    const encoder = device.createCommandEncoder({ label: "specular IBL render and numeric matrices" });
    const visualPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.01, g: 0.015, b: 0.025, a: 1 },
        loadOp: "clear", storeOp: "store",
      }],
    });
    visualPass.setPipeline(visualPipeline);
    visualPass.setBindGroup(0, visualGroup);
    visualPass.draw(3);
    visualPass.end();
    const renderReadbackRow = (
      target: ReturnType<typeof makeReadbackTarget>,
      pipeline: GPURenderPipeline,
      group: GPUBindGroup,
    ) => {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.texture.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear", storeOp: "store",
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target.texture },
        { buffer: target.buffer, bytesPerRow: 256, rowsPerImage: 1 },
        { width: target.width, height: 1, depthOrArrayLayers: 1 },
      );
    };
    renderReadbackRow(uniformTarget, numericPipeline, uniformGroup);
    renderReadbackRow(spotTarget, environmentPipeline, spotGroup);
    device.queue.submit([encoder.finish()]);
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error("WebGPU validation error: " + validationError.message);
    await device.queue.onSubmittedWorkDone();
    const gpuUniform = await readRgb16(uniformTarget.buffer, uniformSamples.length);
    const gpuSpot = await readRgb16(spotTarget.buffer, spotSamples.length);
    const uniformExpected = uniformSamples.map((sample) => {
      const lobe = evaluateSpecularSplitSum(cpuReferenceLut, sample.noV, sample.roughness, sample.f0);
      return [4 * lobe[0], 1.5 * lobe[1], 0.25 * lobe[2]] as const;
    });
    let maxUniformError = 0;
    for (let sampleIndex = 0; sampleIndex < uniformSamples.length; sampleIndex += 1) {
      const actual = gpuUniform[sampleIndex]!;
      const expected = uniformExpected[sampleIndex]!;
      const error = Math.max(...actual.map((value, channel) => Math.abs(value - expected[channel]!)));
      maxUniformError = Math.max(maxUniformError, error);
      if (error > 0.035) {
        throw new Error("Uniform HDR GPU/CPU mismatch for sample " + sampleIndex +
          ": GPU=" + actual + ", CPU higher-sample reference=" + expected + ", error=" + error);
      }
    }
    const centerAtMip = (mip: number): [number, number, number] => {
      const level = spotPrefilter.levels[mip]!;
      const center = Math.floor(level.size / 2);
      const offset = (center * level.size + center) * 3;
      return [level.faces[4]![offset]!, level.faces[4]![offset + 1]!, level.faces[4]![offset + 2]!];
    };
    const cpuSpotExpected = spotSamples.map((sample) => {
      const lod = sample.roughness * (spotPrefilter.levels.length - 1);
      const lower = Math.floor(lod);
      const upper = Math.min(spotPrefilter.levels.length - 1, lower + 1);
      const blend = lod - lower;
      const a = centerAtMip(lower);
      const b = centerAtMip(upper);
      return a.map((value, channel) => value * (1 - blend) + b[channel]! * blend) as [number, number, number];
    });
    let maxSpotError = 0;
    for (let sampleIndex = 0; sampleIndex < spotSamples.length; sampleIndex += 1) {
      const actual = gpuSpot[sampleIndex]!;
      const expected = cpuSpotExpected[sampleIndex]!;
      const error = Math.max(...actual.map((value, channel) => Math.abs(value - expected[channel]!)));
      maxSpotError = Math.max(maxSpotError, error);
      if (error > 0.035) {
        throw new Error("Spot prefilter GPU/CPU mismatch at +Z for roughness " +
          spotSamples[sampleIndex]!.roughness + ": GPU=" + actual + ", CPU center-mip reference=" + expected + ", error=" + error);
      }
    }
    const spotChange = Math.max(...gpuSpot[0]!.map((value, channel) => Math.abs(value - gpuSpot[1]![channel]!)));
    if (spotChange < 0.5) throw new Error("Nonuniform environment roughness readback did not change the selected +Z reflection enough: " + spotChange);

    const gpuBytes = visualPrefilter.texelCount * 8 + uniformPrefilter.texelCount * 8 +
      spotPrefilter.texelCount * 8 + lut.width * lut.height * 8;
    report.push("PASS rendered roughness-prefiltered HDR environment on a sphere.");
    report.push("PASS " + uniformSamples.length + " uniform-HDR cases across roughness, NoV and F0; higher-sample CPU LUT max RGB error " + maxUniformError.toFixed(5));
    report.push("PASS nonuniform +Z environment prefilter roughness 0 -> 0.8 changed by " + spotChange.toFixed(4) +
      "; odd-sized cube center reference max error " + maxSpotError.toFixed(5));
    report.push("Independent full-hemisphere BRDF oracle is covered by Node tests.");
    report.push("CPU prefilter batch time " + prefilterMilliseconds.toFixed(2) + " ms for visual, uniform and spot maps; not a single-map timing. CPU arrays " +
      (visualPrefilter.byteLength + uniformPrefilter.byteLength + spotPrefilter.byteLength + lut.byteLength) + " bytes.");
    report.push("CPU DFG time " + lutMilliseconds.toFixed(2) + " ms; estimated rgba16float textures " +
      gpuBytes + " bytes, excluding temporary/driver allocations.");
    report.push("Profile: faceSize=32, 64 GGX samples/texel, DFG=64x64 with 128 samples.");
    report.push("Limit: no PDF-based source mip selection; high-contrast HDR emitters may alias.");
    writeStatus();
    window.addEventListener("pagehide", () => {
      expectedDeviceDestroy = true;
      for (const resource of resources) resource.destroy();
      device.destroy();
    }, { once: true });
  } catch (error) {
    report.push("FAIL " + (error instanceof Error ? error.message : String(error)));
    writeStatus();
    for (const resource of resources) resource.destroy();
    resources.length = 0;
    expectedDeviceDestroy = true;
    activeDevice?.destroy();
    activeDevice = undefined;
  }
}
void main();
