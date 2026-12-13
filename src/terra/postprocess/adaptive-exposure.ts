/**
 * Bounded GPU log-luminance reduction and temporal exposure adaptation.
 *
 * This is an opt-in compute helper, not connected to the viewer tone mapper.
 * It measures the arithmetic mean of log(Rec.709 luminance) over a finite
 * rgba16float source. The caller must keep that source alive until submitted
 * frames complete; device-loss teardown is caller-owned. Exposure target is
 * clamp(keyValue / exp(meanLogLuminance), minExposure, maxExposure). Temporal
 * adaptation uses alpha = 1 - exp(-speed * deltaSeconds), selecting
 * brightenSpeed when exposure rises and darkenSpeed when it falls. cameraCut
 * snaps to the target. Limits: 8192 pixels per dimension, 4,194,304 pixels
 * total, deltaSeconds in [0,1], and a default 1 MiB scratch/state/parameter
 * buffer cap (excludes source texture and driver overhead).
 *
 * No frame performs CPU readback. The returned 8-byte state buffer contains
 * [meanLogLuminance, exposure] as two f32 values, written only by GPU compute.
 * Use a storage-buffer binding to consume it in a later pass in the same encoder.
 * One frame may be open at a time: submit its encoder then call markSubmitted(),
 * or discard it and call cancel() before beginning another frame.
 */
export interface TerraAdaptiveExposureConfig {
  readonly keyValue?: number;
  readonly minExposure?: number;
  readonly maxExposure?: number;
  readonly brightenSpeed?: number;
  readonly darkenSpeed?: number;
  readonly logLuminanceFloor?: number;
  /** Cap for reduction/state/parameter buffers only; excludes source texture and driver overhead. */
  readonly maxTransientBytes?: number;
}

export interface TerraAdaptiveExposureFrame {
  readonly deltaSeconds: number;
  readonly cameraCut?: boolean;
}

export interface TerraAdaptiveExposurePlan {
  readonly width: number;
  readonly height: number;
  readonly pixelCount: number;
  readonly workgroupSize: 256;
  readonly reductionGroupCounts: readonly number[];
  readonly reductionBufferBytes: readonly number[];
  readonly stateBufferBytes: 8;
  readonly parameterBufferBytes: number;
  readonly totalTransientBytes: number;
  readonly maxTransientBytes: number;
}

export class TerraAdaptiveExposureError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'TerraAdaptiveExposureError';
  }
}

const WORKGROUP_SIZE = 256;
const MAX_DIMENSION = 8192;
const MAX_PIXELS = 4_194_304;
const DEFAULT_TRANSIENT_CAP = 1024 * 1024;
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const UNIFORM = 0x40;
const COPY_DST = 0x08;
const TEXTURE_BINDING = 0x04;
const COMPUTE_STAGE = 0x4;

function positiveF32(value: number): boolean {
  return Number.isFinite(value) && Number.isFinite(Math.fround(value));
}

function configValues(config: TerraAdaptiveExposureConfig = {}) {
  const values = {
    keyValue: config.keyValue ?? 0.18,
    minExposure: config.minExposure ?? 0.05,
    maxExposure: config.maxExposure ?? 16,
    brightenSpeed: config.brightenSpeed ?? 2.5,
    darkenSpeed: config.darkenSpeed ?? 1.5,
    logLuminanceFloor: config.logLuminanceFloor ?? 1e-4,
    maxTransientBytes: config.maxTransientBytes ?? DEFAULT_TRANSIENT_CAP,
  };
  if (!positiveF32(values.keyValue) || values.keyValue <= 0 || Math.fround(values.keyValue) <= 0 || values.keyValue > 65504 ||
      !positiveF32(values.minExposure) || values.minExposure <= 0 || Math.fround(values.minExposure) <= 0 ||
      !positiveF32(values.maxExposure) || Math.fround(values.maxExposure) < Math.fround(values.minExposure) ||
      values.maxExposure > 65504 ||
      !Number.isFinite(values.brightenSpeed) || !Number.isFinite(Math.fround(values.brightenSpeed)) || values.brightenSpeed < 0 || values.brightenSpeed > 64 ||
      !Number.isFinite(values.darkenSpeed) || !Number.isFinite(Math.fround(values.darkenSpeed)) || values.darkenSpeed < 0 || values.darkenSpeed > 64 ||
      !positiveF32(values.logLuminanceFloor) || values.logLuminanceFloor < 1e-8 || values.logLuminanceFloor > 1 || Math.fround(values.logLuminanceFloor) <= 0 ||
      !Number.isSafeInteger(values.maxTransientBytes) || values.maxTransientBytes < 1) {
    throw new TerraAdaptiveExposureError('exposure config must have positive finite f32 key/ranges, speeds in [0,64], floor in [1e-8,1], and a positive safe byte cap');
  }
  return {
    ...values,
    keyValue: Math.fround(values.keyValue),
    minExposure: Math.fround(values.minExposure),
    maxExposure: Math.fround(values.maxExposure),
    brightenSpeed: Math.fround(values.brightenSpeed),
    darkenSpeed: Math.fround(values.darkenSpeed),
    logLuminanceFloor: Math.fround(values.logLuminanceFloor),
  };
}

export function planTerraAdaptiveExposure(
  width: number,
  height: number,
  maxTransientBytes = DEFAULT_TRANSIENT_CAP,
): TerraAdaptiveExposurePlan {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < 1 || height < 1 || width > MAX_DIMENSION || height > MAX_DIMENSION ||
      width * height > MAX_PIXELS) {
    throw new TerraAdaptiveExposureError('dimensions must be positive, at most 8192 per side and within 4194304 pixels');
  }
  if (!Number.isSafeInteger(maxTransientBytes) || maxTransientBytes < 1) {
    throw new TerraAdaptiveExposureError('maxTransientBytes must be a positive safe integer');
  }
  const pixelCount = width * height;
  const reductionGroupCounts: number[] = [Math.ceil(pixelCount / WORKGROUP_SIZE)];
  while (reductionGroupCounts[reductionGroupCounts.length - 1]! > 1) {
    reductionGroupCounts.push(Math.ceil(reductionGroupCounts[reductionGroupCounts.length - 1]! / WORKGROUP_SIZE));
  }
  const reductionBufferBytes = reductionGroupCounts.map((count) => count * 8);
  const parameterBufferBytes = 32 + 16 * (reductionGroupCounts.length - 1) + 48;
  const totalTransientBytes = reductionBufferBytes.reduce((sum, size) => sum + size, 0) + 8 + parameterBufferBytes;
  if (!Number.isSafeInteger(totalTransientBytes) || totalTransientBytes > maxTransientBytes) {
    throw new TerraAdaptiveExposureError('exposure reduction needs ' + totalTransientBytes + ' transient bytes; cap is ' + maxTransientBytes);
  }
  return Object.freeze({
    width, height, pixelCount, workgroupSize: WORKGROUP_SIZE,
    reductionGroupCounts: Object.freeze(reductionGroupCounts),
    reductionBufferBytes: Object.freeze(reductionBufferBytes),
    stateBufferBytes: 8 as const,
    parameterBufferBytes,
    totalTransientBytes,
    maxTransientBytes,
  });
}

const LUMINANCE_WGSL = `
struct FirstParams { width:u32, height:u32, pad0:u32, pad1:u32, logFloor:f32, pad2:u32, pad3:u32, pad4:u32, }
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> partials: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> firstParams: FirstParams;
var<workgroup> scratch: array<vec2<f32>,256>;
@compute @workgroup_size(256)
fn reduceLuminance(@builtin(global_invocation_id) gid:vec3<u32>,
                   @builtin(local_invocation_index) lane:u32,
                   @builtin(workgroup_id) group:vec3<u32>) {
  let index=gid.x;
  var value=vec2<f32>(0.0,0.0);
  let count=firstParams.width*firstParams.height;
  if(index<count) {
    let x=index%firstParams.width;
    let y=index/firstParams.width;
    let rgb=max(textureLoad(hdr,vec2<i32>(i32(x),i32(y)),0).rgb,vec3<f32>(0.0));
    let lum=dot(rgb,vec3<f32>(0.2126,0.7152,0.0722));
    value=vec2<f32>(log(max(lum,firstParams.logFloor)),1.0);
  }
  scratch[lane]=value;
  workgroupBarrier();
  for(var stride=128u;stride>0u;stride=stride/2u) {
    if(lane<stride) { scratch[lane]+=scratch[lane+stride]; }
    workgroupBarrier();
  }
  if(lane==0u) { partials[group.x]=scratch[0]; }
}
`;

const REDUCE_WGSL = `
struct ReduceParams { inputCount:u32, pad0:u32, pad1:u32, pad2:u32, }
@group(0) @binding(0) var<storage,read> inputValues:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> outputValues:array<vec2<f32>>;
@group(0) @binding(2) var<uniform> reduceParams:ReduceParams;
var<workgroup> scratch:array<vec2<f32>,256>;
@compute @workgroup_size(256)
fn reduceGroups(@builtin(global_invocation_id) gid:vec3<u32>,
                @builtin(local_invocation_index) lane:u32,
                @builtin(workgroup_id) group:vec3<u32>) {
  var value=vec2<f32>(0.0,0.0);
  if(gid.x<reduceParams.inputCount) { value=inputValues[gid.x]; }
  scratch[lane]=value;
  workgroupBarrier();
  for(var stride=128u;stride>0u;stride=stride/2u) {
    if(lane<stride) { scratch[lane]+=scratch[lane+stride]; }
    workgroupBarrier();
  }
  if(lane==0u) { outputValues[group.x]=scratch[0]; }
}
`;

const ADAPT_WGSL = `
struct AdaptParams {
  deltaSeconds:f32, brightenSpeed:f32, darkenSpeed:f32, keyValue:f32,
  minExposure:f32, maxExposure:f32, cameraCut:u32, pad:u32,
}
struct State { averageLogLuminance:f32, exposure:f32, }
@group(0) @binding(0) var<storage,read> aggregate:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> state:State;
@group(0) @binding(2) var<uniform> params:AdaptParams;
@compute @workgroup_size(1)
fn adaptExposure() {
  let sums=aggregate[0];
  let averageLog=sums.x/max(sums.y,1.0);
  let targetExposure=clamp(params.keyValue/exp(averageLog),params.minExposure,params.maxExposure);
  let previous=state.exposure;
  var exposure=targetExposure;
  if(params.cameraCut==0u && previous>0.0) {
    let speed=select(params.darkenSpeed,params.brightenSpeed,targetExposure>previous);
    let alpha=1.0-exp(-speed*params.deltaSeconds);
    exposure=previous+(targetExposure-previous)*alpha;
  }
  state.averageLogLuminance=averageLog;
  state.exposure=clamp(exposure,params.minExposure,params.maxExposure);
}
`;

async function withScopes<T>(device: GPUDevice, fn: () => T): Promise<T> {
  let result!: T;
  let thrown: unknown;
  let validation = false, oom = false;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); validation = true;
    device.pushErrorScope('out-of-memory'); oom = true;
    result = fn();
  } catch (error) { thrown = error; }
  const pops: Promise<GPUError | null>[] = [];
  if (oom) { try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  if (validation) { try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  for (const item of await Promise.allSettled(pops)) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (thrown !== undefined) throw new TerraAdaptiveExposureError('GPU exposure setup failed: ' + String(thrown), thrown);
  if (errors.length) throw new TerraAdaptiveExposureError('GPU exposure validation failed: ' + errors.map(String).join('; '), errors[0]);
  return result;
}

export interface TerraAdaptiveExposureFrameToken {
  readonly stateBuffer: GPUBuffer;
  markSubmitted(): void;
  /** Call only after abandoning the encoder that contains this frame's compute commands. */
  cancel(): void;
}

export interface TerraAdaptiveExposureResources {
  readonly plan: TerraAdaptiveExposurePlan;
  /** Borrowed storage buffer: [averageLogLuminance:f32, exposure:f32]. Never destroy it. */
  readonly stateBuffer: GPUBuffer;
  readonly isDisposed: boolean;
  /** Records reduction+adaptation into the caller's encoder; performs no CPU readback. */
  beginFrame(encoder: GPUCommandEncoder, frame: TerraAdaptiveExposureFrame): TerraAdaptiveExposureFrameToken;
  /** Immediate; only call after discarding all unsubmitted encoders that reference these resources. */
  dispose(): void;
  disposeAfterSubmittedWork(): Promise<void>;
}

export async function createTerraAdaptiveExposure(
  device: GPUDevice,
  width: number,
  height: number,
  source: GPUTexture,
  config: TerraAdaptiveExposureConfig = {},
): Promise<TerraAdaptiveExposureResources> {
  const values = configValues(config);
  const plan = planTerraAdaptiveExposure(width, height, values.maxTransientBytes);
  if (!device || !source || source.width !== width || source.height !== height ||
      source.format !== 'rgba16float' || (source.usage & TEXTURE_BINDING) === 0) {
    throw new TerraAdaptiveExposureError('source must be a matching rgba16float texture with TEXTURE_BINDING usage');
  }
  if (width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D) {
    throw new TerraAdaptiveExposureError('exposure source exceeds maxTextureDimension2D');
  }
  if (plan.reductionGroupCounts.some((count) => count > device.limits.maxComputeWorkgroupsPerDimension)) {
    throw new TerraAdaptiveExposureError('exposure reduction exceeds maxComputeWorkgroupsPerDimension');
  }
  for (const bytes of plan.reductionBufferBytes) {
    if (bytes > device.limits.maxStorageBufferBindingSize || bytes > device.limits.maxBufferSize) {
      throw new TerraAdaptiveExposureError('exposure reduction exceeds storage-buffer device limits');
    }
  }
  const firstModule = device.createShaderModule({ label: 'Terra HDR luminance reduction WGSL', code: LUMINANCE_WGSL });
  const reduceModule = device.createShaderModule({ label: 'Terra HDR reduction WGSL', code: REDUCE_WGSL });
  const adaptModule = device.createShaderModule({ label: 'Terra temporal exposure adaptation WGSL', code: ADAPT_WGSL });
  for (const [label, module] of [['luminance', firstModule], ['reduction', reduceModule], ['adaptation', adaptModule]] as const) {
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) throw new TerraAdaptiveExposureError(label + ' WGSL compilation failed: ' + shaderErrors.map((item) => item.message).join('; '));
  }

  const buffers: GPUBuffer[] = [];
  let frameParams: GPUBuffer | undefined;
  let state: GPUBuffer | undefined;
  let disposed = false;
  let released = false;
  let frameOpen = false;
  let disposePromise: Promise<void> | undefined;
  const release = () => {
    if (released) return;
    released = true;
    for (const buffer of buffers) { try { buffer.destroy(); } catch {} }
    buffers.length = 0;
    try { state?.destroy(); } catch {}
    state = undefined;
    try { frameParams?.destroy(); } catch {}
    frameParams = undefined;
  };
  try {
    const created = await withScopes(device, () => {
      const luminancePipeline = device.createComputePipeline({ label: 'Terra luminance partial reduction', layout: 'auto', compute: { module: firstModule, entryPoint: 'reduceLuminance' } });
      const reducePipeline = device.createComputePipeline({ label: 'Terra luminance tree reduction', layout: 'auto', compute: { module: reduceModule, entryPoint: 'reduceGroups' } });
      const adaptPipeline = device.createComputePipeline({ label: 'Terra temporal exposure adaptation', layout: 'auto', compute: { module: adaptModule, entryPoint: 'adaptExposure' } });
      for (const bytes of plan.reductionBufferBytes) {
        const buffer = device.createBuffer({ label: 'Terra exposure reduction partials', size: bytes, usage: STORAGE });
        buffers.push(buffer);
      }
      state = device.createBuffer({ label: 'Terra adaptive exposure state', size: 8, usage: STORAGE | COPY_SRC });
      frameParams = device.createBuffer({ label: 'Terra adaptive exposure frame parameters', size: 48, usage: UNIFORM | COPY_DST });
      device.queue.writeBuffer(state, 0, new Float32Array([0, 0]));
      const firstParams = device.createBuffer({ label: 'Terra exposure first-pass parameters', size: 32, usage: UNIFORM | COPY_DST });
      buffers.push(firstParams);
      const firstParamBytes = new ArrayBuffer(32);
      const firstParamView = new DataView(firstParamBytes);
      firstParamView.setUint32(0, width, true);
      firstParamView.setUint32(4, height, true);
      firstParamView.setFloat32(16, values.logLuminanceFloor, true);
      device.queue.writeBuffer(firstParams, 0, firstParamBytes);
      const reduceParams = plan.reductionGroupCounts.slice(0, -1).map((_, index) => {
        const buffer = device.createBuffer({ label: 'Terra exposure reduce parameters ' + index, size: 16, usage: UNIFORM | COPY_DST });
        buffers.push(buffer);
        device.queue.writeBuffer(buffer, 0, new Uint32Array([plan.reductionGroupCounts[index]!, 0, 0, 0]));
        return buffer;
      });
      const firstBind = device.createBindGroup({
        layout: luminancePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: source.createView() },
          { binding: 1, resource: { buffer: buffers[0]! } },
          { binding: 2, resource: { buffer: firstParams } },
        ],
      });
      const reduceBinds = reduceParams.map((params, index) => device.createBindGroup({
        layout: reducePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: buffers[index]! } },
          { binding: 1, resource: { buffer: buffers[index + 1]! } },
          { binding: 2, resource: { buffer: params } },
        ],
      }));
      const adaptBind = device.createBindGroup({
        layout: adaptPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: buffers[plan.reductionBufferBytes.length - 1]! } },
          { binding: 1, resource: { buffer: state! } },
          { binding: 2, resource: { buffer: frameParams! } },
        ],
      });
      return { luminancePipeline, reducePipeline, adaptPipeline, firstBind, reduceBinds, adaptBind };
    });
    return {
      plan,
      get stateBuffer() { return state!; },
      get isDisposed() { return disposed; },
      beginFrame(encoder, frame): TerraAdaptiveExposureFrameToken {
        if (disposed) throw new TerraAdaptiveExposureError('exposure resources are disposed');
        if (frameOpen) throw new TerraAdaptiveExposureError('only one exposure frame may be open at a time');
        if (!frame || !Number.isFinite(frame.deltaSeconds) || frame.deltaSeconds < 0 || frame.deltaSeconds > 1) {
          throw new TerraAdaptiveExposureError('deltaSeconds must be finite and in [0,1]');
        }
        frameOpen = true;
        try {
        const params = new ArrayBuffer(48);
        const view = new DataView(params);
        view.setFloat32(0, Math.fround(frame.deltaSeconds), true);
        view.setFloat32(4, Math.fround(values.brightenSpeed), true);
        view.setFloat32(8, Math.fround(values.darkenSpeed), true);
        view.setFloat32(12, Math.fround(values.keyValue), true);
        view.setFloat32(16, Math.fround(values.minExposure), true);
        view.setFloat32(20, Math.fround(values.maxExposure), true);
        view.setUint32(24, frame.cameraCut ? 1 : 0, true);
        view.setUint32(28, 0, true);
        device.queue.writeBuffer(frameParams!, 0, params);
          const pass = encoder.beginComputePass({ label: 'Terra adaptive exposure frame' });
          pass.setPipeline(created.luminancePipeline);
          pass.setBindGroup(0, created.firstBind);
          pass.dispatchWorkgroups(plan.reductionGroupCounts[0]!);
          for (let index = 0; index < created.reduceBinds.length; index += 1) {
            pass.setPipeline(created.reducePipeline);
            pass.setBindGroup(0, created.reduceBinds[index]!);
            pass.dispatchWorkgroups(plan.reductionGroupCounts[index + 1]!);
          }
          pass.setPipeline(created.adaptPipeline);
          pass.setBindGroup(0, created.adaptBind);
          pass.dispatchWorkgroups(1);
          pass.end();
        } catch (error) {
          frameOpen = false;
          throw error;
        }
        let closed = false;
        const close = () => { if (!closed) { closed = true; frameOpen = false; } };
        return {
          stateBuffer: state!,
          markSubmitted: close,
          cancel: close,
        };
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        frameOpen = false;
        release();
      },
      disposeAfterSubmittedWork(): Promise<void> {
        if (disposePromise) return disposePromise;
        if (frameOpen) throw new TerraAdaptiveExposureError('close the open frame with markSubmitted() or cancel() before disposal');
        if (released) return Promise.resolve();
        disposed = true;
        disposePromise = (async () => {
          let error: unknown;
          try { await device.queue.onSubmittedWorkDone(); } catch (reason) { error = reason; }
          release();
          if (error !== undefined) throw new TerraAdaptiveExposureError('queue fence failed while disposing exposure resources: ' + String(error), error);
        })();
        return disposePromise;
      },
    };
  } catch (error) {
    release();
    if (error instanceof TerraAdaptiveExposureError) throw error;
    throw new TerraAdaptiveExposureError('GPU exposure allocation failed: ' + String(error), error);
  }
}

export interface TerraAdaptiveExposureCpuResult {
  readonly averageLogLuminance: number;
  readonly targetExposure: number;
  readonly exposure: number;
}

export function terraAdaptiveExposureCpu(
  rgba: Float32Array,
  width: number,
  height: number,
  config: TerraAdaptiveExposureConfig = {},
  frame: TerraAdaptiveExposureFrame = { deltaSeconds: 0, cameraCut: true },
  previousExposure = 0,
): TerraAdaptiveExposureCpuResult {
  const values = configValues(config);
  planTerraAdaptiveExposure(width, height, values.maxTransientBytes);
  if (!(rgba instanceof Float32Array) || rgba.length !== width * height * 4 ||
      !frame || !Number.isFinite(frame.deltaSeconds) || frame.deltaSeconds < 0 || frame.deltaSeconds > 1 ||
      !Number.isFinite(previousExposure) || previousExposure < 0 || !Number.isFinite(Math.fround(previousExposure))) {
    throw new TerraAdaptiveExposureError('CPU oracle requires packed finite RGBA input, deltaSeconds in [0,1], and non-negative finite previous exposure');
  }
  let sum = 0;
  for (let index = 0; index < rgba.length; index += 4) {
    const r = rgba[index]!, g = rgba[index + 1]!, b = rgba[index + 2]!;
    if (![r, g, b, rgba[index + 3]!].every(Number.isFinite)) {
      throw new TerraAdaptiveExposureError('CPU source contains a non-finite value');
    }
    const luminance = Math.max(r * 0.2126 + g * 0.7152 + b * 0.0722, 0);
    sum += Math.log(Math.max(luminance, values.logLuminanceFloor));
  }
  const averageLogLuminance = Math.fround(sum / (width * height));
  let targetExposure = Math.max(values.minExposure, Math.min(values.maxExposure, values.keyValue / Math.exp(averageLogLuminance)));
  let exposure = targetExposure;
  const previous = Math.fround(previousExposure);
  const dt = Math.fround(frame.deltaSeconds);
  if (!frame.cameraCut && previous > 0) {
    const speed = targetExposure > previous ? values.brightenSpeed : values.darkenSpeed;
    const alpha = 1 - Math.exp(-speed * dt);
    exposure = previous + (targetExposure - previous) * alpha;
  }
  targetExposure = Math.fround(targetExposure);
  return { averageLogLuminance, targetExposure, exposure: Math.fround(Math.max(values.minExposure, Math.min(values.maxExposure, exposure))) };
}
