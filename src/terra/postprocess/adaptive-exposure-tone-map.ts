import {
  createTerraAdaptiveExposure,
  type TerraAdaptiveExposureConfig,
  type TerraAdaptiveExposureFrame,
  type TerraAdaptiveExposureFrameToken,
  type TerraAdaptiveExposurePlan,
  type TerraAdaptiveExposureResources,
} from './adaptive-exposure.ts';

/**
 * Same-frame bridge for adaptive exposure followed by the viewer's existing
 * Reinhard+sRGB display curve. Output must be a linear unorm canvas target
 * (rgba8unorm or bgra8unorm), because this shader explicitly applies sRGB OETF.
 */
export const terraAdaptiveExposureToneMapShader = `
struct ExposureState { averageLogLuminance:f32, exposure:f32, }
@group(0) @binding(0) var hdrColor: texture_2d<f32>;
@group(0) @binding(1) var<storage,read> exposureState: ExposureState;
struct FullscreenOutput { @builtin(position) position:vec4<f32>, }
@vertex fn fullscreenVertex(@builtin(vertex_index) vertexIndex:u32) -> FullscreenOutput {
  let positions=array<vec2<f32>,3>(
    vec2<f32>(-1.0,-1.0),vec2<f32>(3.0,-1.0),vec2<f32>(-1.0,3.0)
  );
  var output:FullscreenOutput;
  output.position=vec4<f32>(positions[vertexIndex],0.0,1.0);
  return output;
}
@fragment fn toneMapFragment(input:FullscreenOutput) -> @location(0) vec4<f32> {
  let coordinate=vec2<i32>(input.position.xy);
  let hdr=max(textureLoad(hdrColor,coordinate,0).rgb,vec3<f32>(0.0))*exposureState.exposure;
  let mapped=hdr/(hdr+vec3<f32>(1.0));
  let linearSegment=mapped*12.92;
  let nonlinearSegment=1.055*pow(mapped,vec3<f32>(1.0/2.4))-vec3<f32>(0.055);
  let display=select(linearSegment,nonlinearSegment,mapped>vec3<f32>(0.0031308));
  return vec4<f32>(display,1.0);
}
`;

export interface TerraAdaptiveToneMappedFrame {
  readonly stateBuffer: GPUBuffer;
  markSubmitted(): void;
  /** Call only after discarding the encoder containing both compute and render commands. */
  cancel(): void;
}

export interface TerraAdaptiveToneMapResources {
  readonly plan: TerraAdaptiveExposurePlan;
  readonly source: GPUTexture;
  readonly isDisposed: boolean;
  /** Records reduction then tone map to the same caller-owned encoder. */
  encodeFrame(encoder: GPUCommandEncoder, output: GPUTexture, frame: TerraAdaptiveExposureFrame): TerraAdaptiveToneMappedFrame;
  /** Immediate; discard every unsubmitted encoder that references this path first. */
  dispose(): void;
  /** Waits for prior queue work, then disposes exposure storage. */
  disposeAfterSubmittedWork(): Promise<void>;
}

export interface TerraAdaptiveToneMapPass<TOutput = GPUTexture> {
  encode(encoder: GPUCommandEncoder, output: TOutput): void;
}

/** Ordering seam shared by the GPU bridge and mock command-order regression. */
export function recordTerraAdaptiveToneMappedFrame<TOutput>(
  encoder: GPUCommandEncoder,
  exposure: Pick<TerraAdaptiveExposureResources, 'beginFrame'>,
  toneMap: TerraAdaptiveToneMapPass<TOutput>,
  output: TOutput,
  frame: TerraAdaptiveExposureFrame,
): TerraAdaptiveToneMappedFrame {
  const exposureFrame: TerraAdaptiveExposureFrameToken = exposure.beginFrame(encoder, frame);
  try {
    toneMap.encode(encoder, output);
  } catch (error) {
    exposureFrame.cancel();
    throw error;
  }
  return exposureFrame;
}

async function withSetupScopes<T>(device: GPUDevice, run: () => T): Promise<T> {
  let result!: T;
  let thrown: unknown;
  let validation = false, oom = false;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); validation = true;
    device.pushErrorScope('out-of-memory'); oom = true;
    result = run();
  } catch (error) {
    thrown = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  if (oom) { try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  if (validation) { try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  for (const item of await Promise.allSettled(pops)) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (thrown !== undefined) throw new Error('adaptive tone-map setup failed: ' + String(thrown), { cause: thrown });
  if (errors.length) throw new Error('adaptive tone-map validation failed: ' + errors.map(String).join('; '), { cause: errors[0] });
  return result;
}

/**
 * Creates an explicit, standalone HDR -> adaptive exposure -> tone-map path.
 * Caller owns the source and must keep it alive through all submitted frames.
 * The wrapper owns exposure buffers; device-loss teardown remains caller-owned.
 */
export async function createTerraAdaptiveToneMap(
  device: GPUDevice,
  width: number,
  height: number,
  source: GPUTexture,
  outputFormat: 'rgba8unorm' | 'bgra8unorm',
  exposureConfig: TerraAdaptiveExposureConfig = {},
): Promise<TerraAdaptiveToneMapResources> {
  if (outputFormat !== 'rgba8unorm' && outputFormat !== 'bgra8unorm') {
    throw new Error('adaptive tone map requires rgba8unorm or bgra8unorm output because it applies sRGB encoding');
  }
  const exposure = await createTerraAdaptiveExposure(device, width, height, source, exposureConfig);
  try {
    const module = device.createShaderModule({ label: 'Terra adaptive exposure tone-map WGSL', code: terraAdaptiveExposureToneMapShader });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) throw new Error('adaptive tone-map WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('; '));
    const made = await withSetupScopes(device, () => {
      const pipeline = device.createRenderPipeline({
        label: 'Terra adaptive exposure tone-map pipeline',
        layout: 'auto',
        vertex: { module, entryPoint: 'fullscreenVertex' },
        fragment: { module, entryPoint: 'toneMapFragment', targets: [{ format: outputFormat }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: source.createView() },
          { binding: 1, resource: { buffer: exposure.stateBuffer } },
        ],
      });
      return { pipeline, bindGroup };
    });
    let disposed = false;
    const toneMapPass: TerraAdaptiveToneMapPass = {
      encode(encoder, output): void {
        if (disposed) throw new Error('adaptive tone-map resources are disposed');
        if (!output || output.width !== width || output.height !== height ||
            output.format !== outputFormat || (output.usage & 0x10) === 0) {
          throw new Error('tone-map output must be a matching render-attachment texture');
        }
        const pass = encoder.beginRenderPass({
          label: 'Terra adaptive Reinhard+sRGB tone map',
          colorAttachments: [{
            view: output.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        pass.setPipeline(made.pipeline);
        pass.setBindGroup(0, made.bindGroup);
        pass.draw(3);
        pass.end();
      },
    };
    return {
      plan: exposure.plan,
      source,
      get isDisposed() { return disposed; },
      encodeFrame(encoder, output, frame): TerraAdaptiveToneMappedFrame {
        if (disposed) throw new Error('adaptive tone-map resources are disposed');
        return recordTerraAdaptiveToneMappedFrame(encoder, exposure, toneMapPass, output, frame);
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        exposure.dispose();
      },
      async disposeAfterSubmittedWork(): Promise<void> {
        if (disposed) return;
        const disposal = exposure.disposeAfterSubmittedWork();
        disposed = true;
        await disposal;
      },
    };
  } catch (error) {
    exposure.dispose();
    throw error;
  }
}
