import {
  evaluateLambertianEnvironmentRadiance,
  packDiffuseEnvironmentSHForGpu,
  type DiffuseEnvironmentSH,
  type Vec3,
} from '../../../src/terra/lighting/environment/diffuse-ibl.ts';
import { projectTerraRgbeDiffuseEnvironment } from '../../../src/terra/lighting/environment/rgbe-diffuse-ibl.ts';
import { terraDiffuseIblShader } from '../../../src/terra/lighting/environment/diffuse-ibl-shader.ts';

const resultElement = document.querySelector<HTMLPreElement>('#result');
if (!resultElement) throw new Error('RGBE diffuse IBL GPU fixture is missing #result.');
const result: HTMLPreElement = resultElement;

const width = 128;
const height = 64;
const albedo: Vec3 = [1, 1, 1];

type OwnedResource = GPUBuffer | GPUTexture;
const resources: OwnedResource[] = [];

function encodePlane(values: readonly number[], output: number[]): void {
  let start = 0;
  while (start < values.length) {
    let runEnd = start + 1;
    while (runEnd < values.length && values[runEnd] === values[start] && runEnd - start < 127) runEnd += 1;
    if (runEnd - start >= 2) {
      output.push(128 + runEnd - start, values[start]!);
      start = runEnd;
      continue;
    }

    const literalStart = start++;
    while (start < values.length && start - literalStart < 128) {
      if (start + 1 < values.length && values[start] === values[start + 1]) break;
      start += 1;
    }
    output.push(start - literalStart, ...values.slice(literalStart, start));
  }
}

function encodeHdr(pixel: (column: number, row: number) => readonly [number, number, number, number]): Uint8Array {
  const bytes = [...new TextEncoder().encode(
    `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`,
  )];
  for (let row = 0; row < height; row += 1) {
    bytes.push(2, 2, width >> 8, width & 255);
    for (let channel = 0; channel < 4; channel += 1) {
      const values = Array.from({ length: width }, (_, column) => pixel(column, row)[channel]!);
      encodePlane(values, bytes);
    }
  }
  return new Uint8Array(bytes);
}

function packedEquivalent(environment: DiffuseEnvironmentSH, packed: Float32Array): DiffuseEnvironmentSH {
  return {
    ...environment,
    coefficients: Float64Array.from(
      { length: 27 },
      (_, index) => packed[Math.floor(index / 3) * 4 + index % 3]!,
    ),
  };
}

function halfToNumber(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function requireClose(label: string, gpu: ArrayLike<number>, cpu: ArrayLike<number>, floorTolerance = 0.012): void {
  for (let channel = 0; channel < 3; channel += 1) {
    const tolerance = Math.max(floorTolerance, Math.abs(cpu[channel]!) * 0.003);
    if (!Number.isFinite(gpu[channel]!) || Math.abs(gpu[channel]! - cpu[channel]!) > tolerance) {
      throw new Error(
        label + ' GPU/CPU mismatch: GPU=[' + [gpu[0], gpu[1], gpu[2]].join(', ') + '], CPU=[' +
        [cpu[0], cpu[1], cpu[2]].join(', ') + '], tolerance=' + tolerance,
      );
    }
  }
}

function constantFixture(): Uint8Array {
  // E=137 reconstructs exactly to Radiance-linear [257, 129, 65].
  return encodeHdr(() => [128, 64, 32, 137]);
}

function directionalFixture(): Uint8Array {
  // The central longitude is between these columns; this sample is just to its +X side.
  const brightColumn = Math.floor(width / 2);
  const brightRow = Math.floor(height / 2);
  return encodeHdr((column, row) =>
    column === brightColumn && row === brightRow ? [200, 100, 50, 140] : [0, 0, 0, 0],
  );
}

async function main(): Promise<void> {
  let device: GPUDevice | undefined;
  try {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    device = await adapter.requestDevice();

    const coefficientLayout = device.createBindGroupLayout({
      label: 'RGBE-to-SH GPU test coefficients',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 144 },
      }],
    });
    const surfaceLayout = device.createBindGroupLayout({
      label: 'RGBE-to-SH GPU test normal and albedo',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 32 },
      }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [coefficientLayout, surfaceLayout] });
    const coefficientBuffer = device.createBuffer({
      label: 'packed linear sRGB diffuse SH coefficients',
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const surfaceBuffer = device.createBuffer({
      label: 'surface normal and linear albedo',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const target = device.createTexture({
      label: 'one-pixel linear radiance render target',
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'one-pixel RGBA16F readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(coefficientBuffer, surfaceBuffer, target, readback);

    const coefficientsGroup = device.createBindGroup({
      layout: coefficientLayout,
      entries: [{ binding: 0, resource: { buffer: coefficientBuffer } }],
    });
    const surfaceGroup = device.createBindGroup({
      layout: surfaceLayout,
      entries: [{ binding: 0, resource: { buffer: surfaceBuffer } }],
    });
    const shader = device.createShaderModule({
      label: 'shared Terra diffuse SH numeric shader',
      code: terraDiffuseIblShader,
    });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) throw new Error(shaderErrors.map((message) => message.message).join('\n'));

    device.pushErrorScope('validation');
    const pipeline = device.createRenderPipeline({
      label: 'shared SH evaluator to RGBA16F readback',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'fullscreenVertex' },
      fragment: { module: shader, entryPoint: 'numericFragment', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('SH readback pipeline validation failed: ' + pipelineError.message);

    async function evaluateGpu(
      packed: Float32Array,
      normal: Vec3,
      label: string,
    ): Promise<Float64Array> {
      device!.queue.writeBuffer(coefficientBuffer, 0, packed.buffer as ArrayBuffer, packed.byteOffset, packed.byteLength);
      device!.queue.writeBuffer(
        surfaceBuffer,
        0,
        new Float32Array([normal[0], normal[1], normal[2], 0, albedo[0], albedo[1], albedo[2], 0]),
      );
      device!.pushErrorScope('validation');
      const encoder = device!.createCommandEncoder({ label: label + ' encoder' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, coefficientsGroup);
      pass.setBindGroup(1, surfaceGroup);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: readback, bytesPerRow: 256 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device!.queue.submit([encoder.finish()]);
      const validationError = await device!.popErrorScope();
      if (validationError) throw new Error(label + ' validation failed: ' + validationError.message);
      await device!.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ, 0, 256);
      const view = new DataView(readback.getMappedRange(0, 256));
      const output = Float64Array.from([0, 1, 2], (channel) => halfToNumber(view.getUint16(channel * 2, true)));
      readback.unmap();
      return output;
    }

    const lines: string[] = [];
    const constantBytes = constantFixture();
    const constant = projectTerraRgbeDiffuseEnvironment(constantBytes);
    const constantPacked = packDiffuseEnvironmentSHForGpu(constant);
    const constantCpuEnvironment = packedEquivalent(constant, constantPacked);
    const constantCpu = evaluateLambertianEnvironmentRadiance(constantCpuEnvironment, [0, 1, 0], albedo);
    const constantGpu = await evaluateGpu(constantPacked, [0, 1, 0], 'constant Radiance HDR');
    requireClose('constant Radiance HDR', constantGpu, constantCpu, 0.025);

    // Independent known value from RGBE bytes [128,64,32,137] and the documented
    // Radiance-standard-RGB to linear-sRGB matrix, before finite-grid SH error.
    const knownLinearSrgb = [315.0247845976819, 122.32798101978814, 59.77633964972404];
    for (let channel = 0; channel < 3; channel += 1) {
      const tolerance = Math.max(0.08, knownLinearSrgb[channel]! * 0.002);
      if (Math.abs(constantCpu[channel]! - knownLinearSrgb[channel]!) > tolerance) {
        throw new Error(
          'constant Radiance known-color mismatch: CPU=[' + Array.from(constantCpu) +
          '], expected linear sRGB=[' + knownLinearSrgb + ']',
        );
      }
    }
    lines.push('PASS known Radiance RGBE color → SH → linear sRGB pack → GPU readback: [' +
      Array.from(constantGpu).map((value) => value.toFixed(4)).join(', ') + ']');

    const directionalBytes = directionalFixture();
    const normalPositiveX: Vec3 = [1, 0, 0];
    const normalNegativeZ: Vec3 = [0, 0, -1];
    const yawCases = [
      { yaw: 0, normal: normalPositiveX },
      { yaw: 0, normal: normalNegativeZ },
      { yaw: Math.PI / 2, normal: normalPositiveX },
      { yaw: Math.PI / 2, normal: normalNegativeZ },
    ] as const;
    const yawGpuValues: number[][] = [];
    for (const [index, item] of yawCases.entries()) {
      const environment = projectTerraRgbeDiffuseEnvironment(directionalBytes, { yawRadians: item.yaw });
      const packed = packDiffuseEnvironmentSHForGpu(environment);
      const cpuEnvironment = packedEquivalent(environment, packed);
      const cpu = evaluateLambertianEnvironmentRadiance(cpuEnvironment, item.normal, albedo);
      const gpu = await evaluateGpu(packed, item.normal, 'directional yaw=' + item.yaw + ' n=' + item.normal.join(','));
      requireClose('directional yaw=' + item.yaw + ' normal=' + item.normal, gpu, cpu);
      yawGpuValues.push(Array.from(gpu));
      lines.push('PASS yaw=' + item.yaw.toFixed(3) + ' n=[' + item.normal.join(',') + '] GPU=' +
        Array.from(gpu).map((value) => value.toFixed(5)).join(','));
    }
    if (!(yawGpuValues[0]![0]! > yawGpuValues[1]![0]! &&
          yawGpuValues[3]![0]! > yawGpuValues[2]![0]!)) {
      throw new Error('positive yaw did not move the bright +X-side source from +X response toward -Z response');
    }
    lines.push('PASS yaw rotation response checked against the CPU reference and expected +X → -Z direction');
    lines.unshift('PASS end-to-end fixture uses RGBE ' + width + 'x' + height +
      ' → projectTerraRgbeDiffuseEnvironment → SH pack → shared Terra WGSL evaluator → RGBA16F readback.');
    result.dataset.state = 'pass';
    result.textContent = lines.join('\n');
  } catch (error) {
    result.dataset.state = 'fail';
    result.textContent = 'FAIL ' + (error instanceof Error ? error.message : String(error));
  } finally {
    for (const resource of resources) resource.destroy();
    device?.destroy();
  }
}

void main();
