import { floatToHalf, halfToFloat } from '../../gi/atlas.ts';
import { terraToneMapShader } from '../../postprocess/tone-map-shader.ts';
import { TERRA_TONEMAP_EDGE_AA_WGSL } from '../../postprocess/tone-map-edge-aa.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

/** CPU equivalent of the renderer's clamped linear-to-sRGB output transfer. */
export function terraStaticRendererLinearToSrgbCpu(value: number): number {
  if (!Number.isFinite(value)) throw new TerraStaticGlbRendererError('linear color must be finite');
  const c = Math.min(1, Math.max(0, value));
  if (c === 1) return 1;
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

// Match the RGBA16F intermediate and the shared Reinhard/sRGB transform for a clear color.
const roundToHalf = (Math as Math & { f16round?: (x: number) => number }).f16round ??
  ((value: number) => halfToFloat(floatToHalf(value)));
function displayChannel(linear: number): number {
  const hdr = roundToHalf(linear);
  const mapped = hdr / (1 + hdr);
  return terraStaticRendererLinearToSrgbCpu(mapped);
}

const defaultHdrBackground = [0.0031056, 0.0031056, 0.0039497] as const;

export function hdrClearColor(background: readonly [number, number, number] | undefined, directDisplay: boolean): GPUColorDict {
  const [r, g, b] = background ?? defaultHdrBackground;
  if (directDisplay) return { r: displayChannel(r), g: displayChannel(g), b: displayChannel(b), a: 1 };
  return { r, g, b, a: 1 };
}

export interface TerraHdrDistanceFog {
  readonly near: number;
  readonly far: number;
  readonly density: number;
  readonly colorLinear: readonly [number, number, number];
}

export function snapshotHdrDistanceFog(fog: TerraHdrDistanceFog): TerraHdrDistanceFog {
  if (!fog || !Array.isArray(fog.colorLinear) || fog.colorLinear.length !== 3) {
    throw new TerraStaticGlbRendererError('HDR distance fog requires an RGB color');
  }
  const { near, far, density } = fog;
  const values = [near, far, density, ...fog.colorLinear];
  if (!values.every(x => typeof x === 'number' && Number.isFinite(Math.fround(x))) ||
      Math.fround(near) <= 0 || Math.fround(far) <= Math.fround(near) || density < 0 ||
      fog.colorLinear.some(x => x < 0 || x > 65504)) {
    throw new TerraStaticGlbRendererError('Invalid HDR distance fog clip planes, density or color');
  }
  return { near, far, density, colorLinear: [fog.colorLinear[0], fog.colorLinear[1], fog.colorLinear[2]] };
}

// Recover positive view-space depth for a finite WebGPU perspective projection.
// Clear depth belongs to the background, whose color the caller sets separately.
const fogShader = /* wgsl */ `
@group(0) @binding(2) var sceneDepth: texture_depth_2d;
override fogNear: f32; override fogFar: f32; override fogDensity: f32;
override fogR: f32; override fogG: f32; override fogB: f32;
fn foggedRadiance(pixel: vec2i) -> vec3f {
  let radiance = textureLoad(hdrColor, pixel, 0).rgb;
  let depth = textureLoad(sceneDepth, pixel, 0);
  if (depth >= 1.0) { return radiance; }
  let viewDepth = fogNear / ((1.0 - depth) + depth * (fogNear / fogFar));
  let opticalDepth = viewDepth * fogDensity;
  return mix(vec3f(fogR, fogG, fogB), radiance, exp(-opticalDepth * opticalDepth));
}
`;

/** A single output transform from a linear RGBA16F scene attachment to an opaque unorm canvas. */
export async function createStaticRendererHdrToneMap(
  device: GPUDevice, format: GPUTextureFormat, edgeAa = false, lifetime?: StaticRendererGpuLifetime, fog?: TerraHdrDistanceFog,
) {
  const marker = '  let hdr = max(textureLoad(hdrColor, coordinate, 0).rgb, vec3<f32>(0.0));';
  if (terraToneMapShader.split(marker).length !== 2) throw new TerraStaticGlbRendererError('HDR exposure shader seam is missing');
  const code = terraToneMapShader.replace('@group(0) @binding(0) var hdrColor: texture_2d<f32>;',
    '@group(0) @binding(0) var hdrColor: texture_2d<f32>;\nstruct TerraExposure { value: vec4<f32> };\n@group(0) @binding(1) var<uniform> terraExposure: TerraExposure;')
    .replace(marker, '  let hdr = max(textureLoad(hdrColor, coordinate, 0).rgb, vec3<f32>(0.0)) * terraExposure.value.x;');
  let outputShader = edgeAa ? TERRA_TONEMAP_EDGE_AA_WGSL : code;
  if (fog) {
    const pixel = edgeAa ? 'clamp(p,vec2i(0),last)' : 'coordinate';
    const sample = edgeAa ? 'textureLoad(hdrColor,' + pixel + ',0).rgb' : 'textureLoad(hdrColor, coordinate, 0).rgb';
    if (!outputShader.includes(sample)) throw new TerraStaticGlbRendererError('HDR distance fog sample is missing');
    outputShader = outputShader.replace(sample, 'foggedRadiance(' + pixel + ')') + fogShader;
  }
  const shader = device.createShaderModule({ label: 'Terra HDR Reinhard output', code: outputShader });
  if (typeof shader.getCompilationInfo === 'function') {
    const info = await shader.getCompilationInfo();
    const errors = info.messages.filter(message => message.type === 'error');
    if (errors.length) throw new TerraStaticGlbRendererError('HDR tone-map shader compilation failed: ' + errors.map(item => item.message).join('; '));
  }
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let layout: GPUBindGroupLayout | undefined;
  let pipeline: GPURenderPipeline | undefined;
  let exposureBuffer: GPUBuffer | undefined;
  let failure: unknown;
  try {
    layout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
      ...(fog ? [{ binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' as const } }] : [])] });
    exposureBuffer = device.createBuffer({ label: 'Terra HDR exposure', size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(exposureBuffer, 0, new Float32Array([1, 0, 0, 0]));
    pipeline = device.createRenderPipeline({
      label: 'Terra HDR Reinhard output pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: shader, entryPoint: 'fullscreenVertex' },
      fragment: { module: shader, entryPoint: 'toneMapFragment', targets: [{ format }],
        ...(fog ? { constants: { fogNear: fog.near, fogFar: fog.far, fogDensity: fog.density,
          fogR: fog.colorLinear[0], fogG: fog.colorLinear[1], fogB: fog.colorLinear[2] } } : {}) },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
  } catch (error) { failure = error; }
  const errors = await Promise.allSettled([device.popErrorScope(), device.popErrorScope()]);
  const scopeFailure = errors.find(item => item.status === 'rejected' || item.value !== null);
  if (failure || scopeFailure || !layout || !pipeline || !exposureBuffer) {
    try { exposureBuffer?.destroy(); } catch { /* Preserve initialization failure. */ }
    throw new TerraStaticGlbRendererError('HDR tone-map pipeline creation failed', { cause: failure ?? scopeFailure });
  }
  const ownedLayout = layout, ownedPipeline = pipeline, ownedExposure = exposureBuffer;
  const gpuLifetime = lifetime ?? createStaticRendererGpuLifetime(device);
  let unitExposure = true;
  let disposal: Promise<void> | undefined;
  let cached: { input: GPUTextureView; depth?: GPUTextureView; group: GPUBindGroup } | undefined;
  return {
    usesDepth: fog !== undefined,
    get unitExposure() { return unitExposure; },
    encode(encoder: GPUCommandEncoder, input: GPUTextureView, output: GPUTextureView, depth: GPUTextureView): void {
      const sampledDepth = fog ? depth : undefined;
      if (!cached || cached.input !== input || cached.depth !== sampledDepth) {
        const group = device.createBindGroup({ layout: ownedLayout, entries: [{ binding: 0, resource: input },
          { binding: 1, resource: { buffer: ownedExposure, size: 16 } }, ...(sampledDepth ? [{ binding: 2, resource: sampledDepth }] : [])] });
        cached = { input, depth: sampledDepth, group };
      }
      const pass = encoder.beginRenderPass({ label: 'Terra HDR Reinhard output',
        colorAttachments: [{ view: output, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(ownedPipeline);
      pass.setBindGroup(0, cached.group);
      pass.draw(3);
      pass.end();
    },
    setExposure(value: Float32Array<ArrayBuffer>): void {
      device.queue.writeBuffer(ownedExposure, 0, value);
      unitExposure = value[0] === 1;
    },
    dispose(): Promise<void> {
      if (disposal) return disposal;
      cached = undefined;
      disposal = gpuLifetime.waitForSafeGpuRetirement().then(() => { ownedExposure.destroy(); });
      return disposal;
    },
  };
}
