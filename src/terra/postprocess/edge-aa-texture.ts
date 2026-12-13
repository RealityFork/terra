import { EDGE_AA_MAX_PIXELS, type EdgeAaColorSpace, type EdgeAaOptions } from './edge-aa.ts';

export interface EdgeAaTextureConfig {
  readonly width: number;
  readonly height: number;
  readonly colorSpace: EdgeAaColorSpace;
  /** Non-sRGB unorm output format. The caller supplies a matching render attachment view. */
  readonly outputFormat: 'rgba8unorm' | 'bgra8unorm';
  readonly options?: EdgeAaOptions;
}
export interface EdgeAaTextureLimits {
  readonly maxTextureDimension2D: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxColorAttachments: number;
}
export interface EdgeAaTextureValidatedConfig {
  readonly width: number;
  readonly height: number;
  readonly pixelCount: number;
  readonly colorSpace: EdgeAaColorSpace;
  readonly outputFormat: 'rgba8unorm' | 'bgra8unorm';
  readonly strength: number;
  readonly edgeThreshold: number;
  readonly alphaThreshold: number;
}
export class EdgeAaTextureError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'EdgeAaTextureError';
  }
}
const PARAMS_BYTES = 32;
const MAX_DIMENSION = 8192;
const DEFAULT_STRENGTH = 0.25;
const DEFAULT_THRESHOLD = 0.045;
const DEFAULT_ALPHA_THRESHOLD = 0.999;

const WGSL = `
struct Params {
  width: u32, height: u32, strength: f32, threshold: f32,
  alphaThreshold: f32, srgb: u32, _pad0: u32, _pad1: u32,
}
@group(0) @binding(0) var sourceTexture: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;

struct VertexOut { @builtin(position) position: vec4<f32>, }
@vertex
fn fullscreenVertex(@builtin(vertex_index) index: u32) -> VertexOut {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
  );
  var out: VertexOut;
  out.position = vec4<f32>(positions[index], 0.0, 1.0);
  return out;
}
fn linearChannel(v: f32) -> f32 {
  if (params.srgb == 0u) { return v; }
  if (v <= 0.04045) { return v / 12.92; }
  return pow((v + 0.055) / 1.055, 2.4);
}
fn storedChannel(v: f32) -> f32 {
  if (params.srgb == 0u) { return v; }
  if (v <= 0.0031308) { return v * 12.92; }
  return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}
fn luma(c: vec4<f32>) -> f32 {
  return dot(vec3<f32>(linearChannel(c.r), linearChannel(c.g), linearChannel(c.b)), vec3<f32>(0.2126, 0.7152, 0.0722));
}
fn indexAt(x: i32, y: i32) -> vec2<i32> {
  return vec2<i32>(clamp(x, 0, i32(params.width) - 1), clamp(y, 0, i32(params.height) - 1));
}
@fragment
fn edgeAaFragment(input: VertexOut) -> @location(0) vec4<f32> {
  let p = vec2<i32>(input.position.xy);
  let center = textureLoad(sourceTexture, p, 0);
  var result = center;
  if (center.a >= params.alphaThreshold) {
    let l = textureLoad(sourceTexture, indexAt(p.x - 1, p.y), 0);
    let r = textureLoad(sourceTexture, indexAt(p.x + 1, p.y), 0);
    let u = textureLoad(sourceTexture, indexAt(p.x, p.y - 1), 0);
    let d = textureLoad(sourceTexture, indexAt(p.x, p.y + 1), 0);
    if (l.a >= params.alphaThreshold && r.a >= params.alphaThreshold && u.a >= params.alphaThreshold && d.a >= params.alphaThreshold) {
      let lc = luma(center); let ll = luma(l); let lr = luma(r); let lu = luma(u); let ld = luma(d);
      let gx = abs(lr - ll); let gy = abs(ld - lu);
      let contrast = max(max(max(lc, ll), max(lr, lu)), ld) - min(min(min(lc, ll), min(lr, lu)), ld);
      if (contrast >= params.threshold) {
        var a = l; var b = r;
        if (gx >= gy) { a = u; b = d; }
        if (a.a >= params.alphaThreshold && b.a >= params.alphaThreshold) {
          let edgeFactor = clamp((contrast - params.threshold) / max(contrast, 1e-6), 0.0, 1.0);
          let centerLinear = vec3<f32>(linearChannel(center.r), linearChannel(center.g), linearChannel(center.b));
          let aLinear = vec3<f32>(linearChannel(a.r), linearChannel(a.g), linearChannel(a.b));
          let bLinear = vec3<f32>(linearChannel(b.r), linearChannel(b.g), linearChannel(b.b));
          let meanLinear = (aLinear + bLinear) * 0.5;
          let candidate = clamp(centerLinear + (meanLinear - centerLinear) * (params.strength * edgeFactor), min(centerLinear, min(aLinear, bLinear)), max(centerLinear, max(aLinear, bLinear)));
          result = vec4<f32>(storedChannel(candidate.r), storedChannel(candidate.g), storedChannel(candidate.b), center.a);
        }
      }
    }
  }
  return result;
}
`;

export function validateEdgeAaTextureConfig(config: EdgeAaTextureConfig, limits?: EdgeAaTextureLimits): EdgeAaTextureValidatedConfig {
  if (!Number.isSafeInteger(config.width) || config.width < 1 || config.width > MAX_DIMENSION) throw new EdgeAaTextureError(`width must be an integer in [1, ${MAX_DIMENSION}]`);
  if (!Number.isSafeInteger(config.height) || config.height < 1 || config.height > MAX_DIMENSION) throw new EdgeAaTextureError(`height must be an integer in [1, ${MAX_DIMENSION}]`);
  const pixelCount = config.width * config.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > EDGE_AA_MAX_PIXELS) throw new EdgeAaTextureError(`pixel count exceeds limit ${EDGE_AA_MAX_PIXELS}`);
  if (config.colorSpace !== 'linear' && config.colorSpace !== 'srgb') throw new EdgeAaTextureError('colorSpace must be explicitly linear or srgb');
  if (config.outputFormat !== 'rgba8unorm' && config.outputFormat !== 'bgra8unorm') throw new EdgeAaTextureError('outputFormat must be rgba8unorm or bgra8unorm');
  const strength = config.options?.strength ?? DEFAULT_STRENGTH;
  const edgeThreshold = config.options?.edgeThreshold ?? DEFAULT_THRESHOLD;
  const alphaThreshold = config.options?.alphaThreshold ?? DEFAULT_ALPHA_THRESHOLD;
  if (!Number.isFinite(strength) || strength < 0 || strength > 0.5) throw new EdgeAaTextureError('strength must be in [0, 0.5]');
  if (!Number.isFinite(edgeThreshold) || edgeThreshold < 0 || edgeThreshold > 1) throw new EdgeAaTextureError('edgeThreshold must be in [0, 1]');
  if (!Number.isFinite(alphaThreshold) || alphaThreshold < 0 || alphaThreshold > 1) throw new EdgeAaTextureError('alphaThreshold must be in [0, 1]');
  if (limits) {
    if (Math.max(config.width, config.height) > limits.maxTextureDimension2D) throw new EdgeAaTextureError('dimensions exceed device maxTextureDimension2D');
    if (limits.maxUniformBufferBindingSize < PARAMS_BYTES) throw new EdgeAaTextureError('parameter uniform exceeds device maxUniformBufferBindingSize');
    if (limits.maxSampledTexturesPerShaderStage < 1) throw new EdgeAaTextureError('device requires at least one sampled texture per fragment stage');
    if (limits.maxColorAttachments < 1) throw new EdgeAaTextureError('device requires at least one color attachment');
  }
  return {
    width: config.width, height: config.height, pixelCount, colorSpace: config.colorSpace,
    outputFormat: config.outputFormat, strength, edgeThreshold, alphaThreshold,
  };
}
function message(error: unknown): string { return error instanceof Error ? error.message : String(error); }

/** Pushes both scopes before synchronous creation and pops them in LIFO order before awaiting either result. */
async function withGpuScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validationPushed = false, oomPushed = false, operationError: unknown, failed = false, result!: T;
  const scopeErrors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); validationPushed = true;
    device.pushErrorScope('out-of-memory'); oomPushed = true;
    result = operation();
  } catch (error) { failed = true; operationError = error; }
  const popped: Promise<GPUError | null>[] = [];
  if (oomPushed) { try { popped.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); } }
  if (validationPushed) { try { popped.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); } }
  const results = await Promise.allSettled(popped);
  for (const item of results) {
    if (item.status === 'rejected') scopeErrors.push(item.reason);
    else if (item.value) scopeErrors.push(item.value);
  }
  if (failed) throw new EdgeAaTextureError(`${label} failed.${scopeErrors.length ? ` Captured GPU scope errors: ${scopeErrors.map(message).join('; ')}.` : ''}`, { cause: operationError });
  if (scopeErrors.length) throw new EdgeAaTextureError(`${label} failed: ${scopeErrors.map(message).join('; ')}`, { cause: scopeErrors[0] });
  return result;
}
function destroyBuffer(buffer: GPUBuffer | undefined): unknown[] {
  if (!buffer) return [];
  try { buffer.destroy(); return []; } catch (error) { return [error]; }
}

export interface EdgeAaTexturePass {
  readonly width: number;
  readonly height: number;
  readonly colorSpace: EdgeAaColorSpace;
  readonly outputFormat: 'rgba8unorm' | 'bgra8unorm';
  readonly disposed: boolean;
  /**
   * Records a full-frame pass into a caller-owned target view. The target must
   * be single-sampled, have this pass's dimensions/format, and use a texture
   * distinct from the sampled source; source/target aliasing is invalid.
   * No readback or per-frame buffers are used.
   */
  encode(encoder: GPUCommandEncoder, targetView: GPUTextureView): void;
  updateOptions(options: EdgeAaOptions): void;
  dispose(): void;
}
/**
 * Creates a reusable texture-backed FXAA-like pass. sourceView must be a
 * single-sampled, same-sized, non-sRGB rgba8unorm/bgra8unorm view of a
 * tone-mapped LDR image whose components are finite and in [0,1]. The caller
 * owns both source and target textures; they must be distinct. Use a persistent
 * LDR texture as the tone-map attachment, then encode this pass to the current
 * canvas texture. Recreate after resize or device loss.
 */
export async function createEdgeAaTexturePass(device: GPUDevice, sourceView: GPUTextureView, config: EdgeAaTextureConfig): Promise<EdgeAaTexturePass> {
  let deviceLost = false;
  void device.lost.then(() => { deviceLost = true; });
  const validated = validateEdgeAaTextureConfig(config, {
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxSampledTexturesPerShaderStage: device.limits.maxSampledTexturesPerShaderStage,
    maxColorAttachments: device.limits.maxColorAttachments,
  });
  let paramsBuffer: GPUBuffer | undefined;
  let pipeline: GPURenderPipeline;
  let bindGroup: GPUBindGroup;
  try {
    const resources = await withGpuScopes(device, 'texture edge AA uniform and shader creation', () => {
      paramsBuffer = device.createBuffer({ label: 'edge AA texture parameters', size: PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const module = device.createShaderModule({ label: 'edge AA texture shader', code: WGSL });
      return { module, paramsBuffer };
    });
    const compilation = await resources.module.getCompilationInfo();
    const errors = compilation.messages.filter(item => item.type === 'error');
    if (errors.length) throw new EdgeAaTextureError('WGSL compilation failed: ' + errors.map(item => item.message).join('\n'));
    const setup = await withGpuScopes(device, 'texture edge AA pipeline and binding creation', () => {
      const createdPipeline = device.createRenderPipeline({
        label: 'texture edge AA render pipeline',
        layout: 'auto',
        vertex: { module: resources.module, entryPoint: 'fullscreenVertex' },
        fragment: { module: resources.module, entryPoint: 'edgeAaFragment', targets: [{ format: validated.outputFormat }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
      const group = device.createBindGroup({
        label: 'texture edge AA source binding',
        layout: createdPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: sourceView }, { binding: 1, resource: { buffer: resources.paramsBuffer } }],
      });
      const bytes = new ArrayBuffer(PARAMS_BYTES), view = new DataView(bytes);
      view.setUint32(0, validated.width, true); view.setUint32(4, validated.height, true);
      view.setFloat32(8, validated.strength, true); view.setFloat32(12, validated.edgeThreshold, true);
      view.setFloat32(16, validated.alphaThreshold, true); view.setUint32(20, validated.colorSpace === 'srgb' ? 1 : 0, true);
      device.queue.writeBuffer(resources.paramsBuffer, 0, bytes);
      return { pipeline: createdPipeline, bindGroup: group };
    });
    pipeline = setup.pipeline;
    bindGroup = setup.bindGroup;
    if (deviceLost) throw new EdgeAaTextureError('texture edge AA device was lost during setup');
  } catch (error) {
    const cleanup = destroyBuffer(paramsBuffer);
    const detail = cleanup.length ? ` Cleanup also failed: ${cleanup.map(message).join('; ')}.` : '';
    const cause = error instanceof EdgeAaTextureError && error.cause !== undefined ? error.cause : error;
    throw new EdgeAaTextureError((error instanceof Error ? error.message : String(error)) + detail, { cause });
  }

  let disposed = false;
  const assertActive = (): void => {
    if (disposed) throw new EdgeAaTextureError('texture edge AA pass is disposed');
    if (deviceLost) throw new EdgeAaTextureError('texture edge AA device is lost');
  };
  return {
    width: validated.width, height: validated.height, colorSpace: validated.colorSpace, outputFormat: validated.outputFormat,
    get disposed() { return disposed; },
    encode(encoder: GPUCommandEncoder, targetView: GPUTextureView): void {
      assertActive();
      const pass = encoder.beginRenderPass({
        label: 'texture edge AA',
        colorAttachments: [{ view: targetView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
    },
    updateOptions(options: EdgeAaOptions): void {
      assertActive();
      const next = validateEdgeAaTextureConfig({ ...config, options });
      const bytes = new ArrayBuffer(PARAMS_BYTES), view = new DataView(bytes);
      view.setUint32(0, validated.width, true); view.setUint32(4, validated.height, true);
      view.setFloat32(8, next.strength, true); view.setFloat32(12, next.edgeThreshold, true);
      view.setFloat32(16, next.alphaThreshold, true); view.setUint32(20, validated.colorSpace === 'srgb' ? 1 : 0, true);
      device.queue.writeBuffer(paramsBuffer!, 0, bytes);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      const cleanup = destroyBuffer(paramsBuffer);
      paramsBuffer = undefined;
      if (cleanup.length) throw new EdgeAaTextureError('texture edge AA parameter cleanup failed', { cause: cleanup[0] });
    },
  };
}
