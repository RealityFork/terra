import {
  createTerraProceduralDiffuseEnvironment,
  evaluateLambertianEnvironmentRadiance,
  packDiffuseEnvironmentSHForGpu,
  projectDiffuseEnvironmentSH,
  type DiffuseEnvironmentSH,
  type Vec3,
} from '../../../src/terra/lighting/environment/diffuse-ibl.ts';
import { terraDiffuseIblShader } from '../../../src/terra/lighting/environment/diffuse-ibl-shader.ts';

const canvasElement = document.querySelector<HTMLCanvasElement>('#ibl-canvas');
const resultElement = document.querySelector<HTMLPreElement>('#ibl-result');
if (!canvasElement || !resultElement) throw new Error('Diffuse IBL test page is missing its canvas or result element.');
const canvas: HTMLCanvasElement = canvasElement;
const result: HTMLPreElement = resultElement;

type GpuResource = { destroy(): void };
const resources: GpuResource[] = [];
const report: string[] = [];
let activeDevice: GPUDevice | undefined;
const albedo: Vec3 = [0.72, 0.52, 0.31];
const mapWidth = 256;
const mapHeight = 128;

function writeGpuBuffer(device: GPUDevice, buffer: GPUBuffer, data: Float32Array | Uint32Array): void {
  device.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
}

function makeSphere(latitudeSegments: number, longitudeSegments: number): { vertices: Float32Array; indices: Uint32Array } {
  const vertices = new Float32Array((latitudeSegments + 1) * (longitudeSegments + 1) * 6);
  let cursor = 0;
  for (let latitude = 0; latitude <= latitudeSegments; latitude += 1) {
    const theta = Math.PI * latitude / latitudeSegments;
    const sinTheta = Math.sin(theta);
    const cosTheta = Math.cos(theta);
    for (let longitude = 0; longitude <= longitudeSegments; longitude += 1) {
      const phi = 2 * Math.PI * longitude / longitudeSegments;
      const x = sinTheta * Math.cos(phi);
      const y = cosTheta;
      const z = sinTheta * Math.sin(phi);
      vertices.set([x * 0.72, y * 0.72, z * 0.72, x, y, z], cursor);
      cursor += 6;
    }
  }
  const indices = new Uint32Array(latitudeSegments * longitudeSegments * 6);
  cursor = 0;
  const stride = longitudeSegments + 1;
  for (let latitude = 0; latitude < latitudeSegments; latitude += 1) {
    for (let longitude = 0; longitude < longitudeSegments; longitude += 1) {
      const a = latitude * stride + longitude;
      const b = a + stride;
      indices.set([a, b, a + 1, a + 1, b, b + 1], cursor);
      cursor += 6;
    }
  }
  return { vertices, indices };
}

function halfToNumber(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function createSurfaceGroup(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  buffer: GPUBuffer,
  normal: Vec3,
): GPUBindGroup {
  const values = new Float32Array([
    normal[0], normal[1], normal[2], 0,
    albedo[0], albedo[1], albedo[2], 0,
  ]);
  writeGpuBuffer(device, buffer, values);
  return device.createBindGroup({
    layout,
    entries: [{ binding: 0, resource: { buffer } }],
  });
}

async function main(): Promise<void> {
  try {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable; open this page in a WebGPU-enabled browser.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    const device = await adapter.requestDevice();
    activeDevice = device;
    device.addEventListener('uncapturederror', (event) => {
      const gpuEvent = event as GPUUncapturedErrorEvent;
      report.push('FAIL uncaptured GPU error: ' + gpuEvent.error.message);
      result.textContent = report.join('\n');
    });
    void device.lost.then((info) => {
      report.push(`FAIL device lost (${info.reason}): ${info.message}`);
      result.textContent = report.join('\n');
    });

    const hdrEnvironment = createTerraProceduralDiffuseEnvironment(mapWidth, mapHeight).linearRgb;
    const environment: DiffuseEnvironmentSH = projectDiffuseEnvironmentSH(
      hdrEnvironment,
      mapWidth,
      mapHeight,
      { yawRadians: 0.27 },
    );
    const packedCoefficients = packDiffuseEnvironmentSHForGpu(environment);
    const packedEquivalent: DiffuseEnvironmentSH = {
      ...environment,
      coefficients: Float64Array.from(
        { length: 27 },
        (_, index) => packedCoefficients[Math.floor(index / 3) * 4 + index % 3]!,
      ),
    };
    const format = navigator.gpu.getPreferredCanvasFormat();
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('Could not acquire a WebGPU canvas context.');
    context.configure({ device, format, alphaMode: 'opaque' });

    const coefficientLayout = device.createBindGroupLayout({
      label: 'diffuse IBL nine-coefficient input',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 144 } }],
    });
    const surfaceLayout = device.createBindGroupLayout({
      label: 'diffuse IBL material and sample normal',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [coefficientLayout, surfaceLayout] });
    const coefficientBuffer = device.createBuffer({
      label: 'nine linear-HDR RGB SH coefficients',
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const surfaceBuffer = device.createBuffer({
      label: 'diffuse IBL material and test normal',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    resources.push(coefficientBuffer, surfaceBuffer);
    writeGpuBuffer(device, coefficientBuffer, packedCoefficients);
    const coefficientGroup = device.createBindGroup({
      layout: coefficientLayout,
      entries: [{ binding: 0, resource: { buffer: coefficientBuffer } }],
    });
    const module = device.createShaderModule({ label: 'shared Terra diffuse IBL SH evaluator', code: terraDiffuseIblShader });
    const compilationPromise = module.getCompilationInfo();

    device.pushErrorScope('validation');
    const spherePipeline = device.createRenderPipeline({
      label: 'diffuse IBL shaded sphere',
      layout: pipelineLayout,
      vertex: {
        module,
        entryPoint: 'sphereVertex',
        buffers: [{ arrayStride: 24, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
        ] }],
      },
      fragment: { module, entryPoint: 'sphereFragment', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const numericPipeline = device.createRenderPipeline({
      label: 'diffuse IBL numeric linear radiance readback',
      layout: pipelineLayout,
      vertex: { module, entryPoint: 'fullscreenVertex' },
      fragment: { module, entryPoint: 'numericFragment', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const scopeErrorPromise = device.popErrorScope();
    const [compilation, scopeError] = await Promise.all([compilationPromise, scopeErrorPromise]);
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) throw new Error(shaderErrors.map((message) => message.message).join('\n'));
    if (scopeError) throw new Error('Diffuse IBL pipeline validation failed: ' + scopeError.message);

    const sphere = makeSphere(32, 48);
    const vertexBuffer = device.createBuffer({
      label: 'diffuse IBL demo sphere vertices',
      size: sphere.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = device.createBuffer({
      label: 'diffuse IBL demo sphere indices',
      size: sphere.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    resources.push(vertexBuffer, indexBuffer);
    writeGpuBuffer(device, vertexBuffer, sphere.vertices);
    writeGpuBuffer(device, indexBuffer, sphere.indices);

    const numericTarget = device.createTexture({
      label: 'diffuse IBL one-pixel numeric target',
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'diffuse IBL numeric readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const depthTexture = device.createTexture({
      label: 'diffuse IBL sphere depth',
      size: [canvas.width, canvas.height],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    resources.push(numericTarget, readback, depthTexture);

    const numericNormals: readonly Vec3[] = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0.3, 0.8, -0.4],
    ];
    for (const normal of numericNormals) {
      const surfaceGroup = createSurfaceGroup(device, surfaceLayout, surfaceBuffer, normal);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: 'diffuse IBL numeric check' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: numericTarget.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(numericPipeline);
      pass.setBindGroup(0, coefficientGroup);
      pass.setBindGroup(1, surfaceGroup);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: numericTarget },
        { buffer: readback, bytesPerRow: 256 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      const numericValidationPromise = device.popErrorScope();
      const numericValidationError = await numericValidationPromise;
      if (numericValidationError) throw new Error('Diffuse IBL numeric pass validation failed: ' + numericValidationError.message);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(readback.getMappedRange()).slice(0, 8);
      readback.unmap();
      const gpu = [0, 1, 2].map((channel) => halfToNumber(bytes[channel * 2]! | (bytes[channel * 2 + 1]! << 8)));
      const cpu = evaluateLambertianEnvironmentRadiance(packedEquivalent, normal, albedo);
      for (let channel = 0; channel < 3; channel += 1) {
        const tolerance = Math.max(0.015, Math.abs(cpu[channel]!) * 0.003);
        if (Math.abs(gpu[channel]! - cpu[channel]!) > tolerance) {
          throw new Error(`GPU/CPU mismatch n=${normal}: GPU ${gpu}, CPU ${Array.from(cpu)}`);
        }
      }
      report.push(`PASS GPU/CPU n=${normal.map((value) => value.toFixed(2))}: ${gpu.map((value) => value.toFixed(4))}`);
    }

    const surfaceGroup = createSurfaceGroup(device, surfaceLayout, surfaceBuffer, [0, 0, 1]);
    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'diffuse IBL sphere frame' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.02, g: 0.025, b: 0.04, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    });
    pass.setPipeline(spherePipeline);
    pass.setBindGroup(0, coefficientGroup);
    pass.setBindGroup(1, surfaceGroup);
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    pass.drawIndexed(sphere.indices.length);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const frameValidationPromise = device.popErrorScope();
    const frameValidationError = await frameValidationPromise;
    if (frameValidationError) throw new Error('Diffuse IBL sphere frame validation failed: ' + frameValidationError.message);
    await device.queue.onSubmittedWorkDone();

    report.unshift(`PASS projected ${mapWidth}x${mapHeight} linear HDR environment to 9 SH coefficients; yaw=0.27 rad`);
    result.textContent = report.join('\n');
    window.addEventListener('pagehide', () => {
      for (const resource of resources) resource.destroy();
      device.destroy();
    }, { once: true });
  } catch (error) {
    report.push('FAIL ' + (error instanceof Error ? error.message : String(error)));
    result.textContent = report.join('\n');
    for (const resource of resources) resource.destroy();
    resources.length = 0;
    activeDevice?.destroy();
    activeDevice = undefined;
  }
}

void main();
