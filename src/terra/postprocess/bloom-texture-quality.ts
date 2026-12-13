/**
 * Opt-in bounded multilevel HDR bloom.
 *
 * This standalone path is intentionally separate from createTerraTextureBloom:
 * legacy callers keep its one-half-resolution behavior. Presets control the
 * number of downsample levels and blur radius in each level's texels. Intensity
 * is divided evenly across levels. The byte estimate covers this helper's
 * rgba16float intermediates and parameter buffer only; it excludes the caller's
 * source texture, driver allocation overhead, pipeline/bind-group storage, and
 * other helper instances or scene resources. The cap reserves a same-size
 * replacement peak; it is not a process/tab-wide GPU memory cap. There is no
 * performance or visual-quality claim. This helper has no resize method; dispose
 * it before recreating for a new size unless the caller accounts for both plans.
 */
export type TerraTextureBloomQualityPreset = 'low' | 'medium' | 'high';

export interface TerraTextureBloomQuality {
  readonly preset: TerraTextureBloomQualityPreset;
  readonly levels?: number;
  readonly radius?: number;
  /** Maximum logical bytes for initial allocation and same-size replacement peak. */
  readonly maxTransientBytes?: number;
}

export interface TerraTextureBloomLevelSize {
  readonly width: number;
  readonly height: number;
}

export interface TerraTextureBloomQualityPlan {
  readonly preset: TerraTextureBloomQualityPreset;
  readonly levels: readonly TerraTextureBloomLevelSize[];
  readonly radius: number;
  readonly intermediateTextureBytes: number;
  readonly initialPeakBytes: number;
  /** Conservative same-size replacement estimate, with old and candidate target sets alive. */
  readonly resizePeakBytes: number;
  readonly maxTransientBytes: number;
}

export class TerraTextureBloomQualityError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'TerraTextureBloomQualityError';
  }
}

const DEFAULT_TRANSIENT_CAP = 256 * 1024 * 1024;
const MAX_DIMENSION = 8192;
const MAX_PIXELS = 4_194_304;
const MAX_LEVELS = 3;
const BYTES_PER_RGBA16F_PIXEL = 8;
// WebGPU enum bit values kept numeric so CPU planners can be imported in Node.
const TEXTURE_BINDING = 0x04;
const BUFFER_UNIFORM = 0x40;
const BUFFER_COPY_DST = 0x08;
const FRAGMENT_STAGE = 0x2;
const USAGE = 0x10 | TEXTURE_BINDING | 0x01;

const PRESETS: Readonly<Record<TerraTextureBloomQualityPreset, { levels: number; radius: number }>> = {
  low: { levels: 1, radius: 2 },
  medium: { levels: 2, radius: 3 },
  high: { levels: 3, radius: 4 },
};
const validQualityPlans = new WeakSet<object>();

export function planTerraTextureBloomQuality(
  width: number,
  height: number,
  quality: TerraTextureBloomQualityPreset | TerraTextureBloomQuality,
): TerraTextureBloomQualityPlan {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < 1 || height < 1 || width > MAX_DIMENSION || height > MAX_DIMENSION ||
      width * height > MAX_PIXELS) {
    throw new TerraTextureBloomQualityError('dimensions must be positive, at most 8192 per side and within 4194304 pixels');
  }
  const config = typeof quality === 'string'
    ? { preset: quality, ...PRESETS[quality] }
    : quality;
  if (!config || !['low', 'medium', 'high'].includes(config.preset)) {
    throw new TerraTextureBloomQualityError('quality preset must be low, medium, or high');
  }
  const profile = PRESETS[config.preset];
  const levelsCount = config.levels ?? profile.levels;
  const radius = config.radius ?? profile.radius;
  const cap = config.maxTransientBytes ?? DEFAULT_TRANSIENT_CAP;
  if (!Number.isInteger(levelsCount) || levelsCount < 1 || levelsCount > MAX_LEVELS ||
      !Number.isInteger(radius) || radius < 0 || radius > 8 ||
      !Number.isSafeInteger(cap) || cap < 1) {
    throw new TerraTextureBloomQualityError('levels must be in [1, 3], radius in [0, 8], and maxTransientBytes a positive safe integer');
  }

  const levels: TerraTextureBloomLevelSize[] = [];
  let w = Math.ceil(width / 2), h = Math.ceil(height / 2);
  for (let i = 0; i < levelsCount; i += 1) {
    levels.push({ width: w, height: h });
    w = Math.max(1, Math.ceil(w / 2));
    h = Math.max(1, Math.ceil(h / 2));
  }
  const fullBytes = width * height * BYTES_PER_RGBA16F_PIXEL;
  const pyramidBytes = levels.reduce((sum, level) =>
    sum + level.width * level.height * BYTES_PER_RGBA16F_PIXEL * 3, 0);
  // One full-resolution composite for a one-level plan; two ping-pong targets
  // when accumulating multiple levels without sampling the render attachment.
  const intermediateTextureBytes = pyramidBytes + fullBytes * (levelsCount === 1 ? 1 : 2);
  const initialPeakBytes = intermediateTextureBytes + 16;
  const resizePeakBytes = intermediateTextureBytes * 2 + 32;
  if (resizePeakBytes > cap) {
    throw new TerraTextureBloomQualityError(
      'bloom quality plan needs ' + resizePeakBytes + ' transient bytes during resize; cap is ' + cap,
    );
  }
  const plan: TerraTextureBloomQualityPlan = Object.freeze({
    preset: config.preset,
    levels: Object.freeze(levels.map((level) => Object.freeze(level))),
    radius,
    intermediateTextureBytes,
    initialPeakBytes,
    resizePeakBytes,
    maxTransientBytes: cap,
  });
  validQualityPlans.add(plan);
  return plan;
}

/** Logical bytes for keeping an active plan while allocating a candidate plan. */
export function estimateTerraTextureBloomQualityReplacementPeakBytes(
  active: TerraTextureBloomQualityPlan | undefined,
  candidate: TerraTextureBloomQualityPlan,
): number {
  if (!candidate || !validQualityPlans.has(candidate) ||
      (active !== undefined && !validQualityPlans.has(active))) {
    throw new TerraTextureBloomQualityError('replacement plans must come directly from planTerraTextureBloomQuality');
  }
  const expectedCandidateInitialBytes = candidate.intermediateTextureBytes + 16;
  if (!Number.isSafeInteger(expectedCandidateInitialBytes) || candidate.initialPeakBytes !== expectedCandidateInitialBytes) {
    throw new TerraTextureBloomQualityError('candidate plan has inconsistent initial allocation bytes');
  }
  return (active ? active.intermediateTextureBytes + 16 : 0) + expectedCandidateInitialBytes;
}

/** Fails before GPU allocation when the active+candidate logical budget is exceeded. */
export function assertTerraTextureBloomQualityReplacementBudget(
  active: TerraTextureBloomQualityPlan | undefined,
  candidate: TerraTextureBloomQualityPlan,
  maxActiveAndCandidateBytes: number,
): number {
  if (!Number.isSafeInteger(maxActiveAndCandidateBytes) || maxActiveAndCandidateBytes < 1) {
    throw new TerraTextureBloomQualityError('maxActiveAndCandidateBytes must be a positive safe integer');
  }
  const required = estimateTerraTextureBloomQualityReplacementPeakBytes(active, candidate);
  if (required > maxActiveAndCandidateBytes) {
    throw new TerraTextureBloomQualityError(
      'bloom replacement needs ' + required + ' active+candidate bytes; cap is ' + maxActiveAndCandidateBytes,
    );
  }
  return required;
}

const WGSL = `
struct Params { threshold: f32, knee: f32, radius: u32, intensity: f32, }
@group(0) @binding(0) var sourceTexture: texture_2d<f32>;
@group(0) @binding(1) var glowTexture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Params;
struct VertexOut { @builtin(position) position: vec4<f32>, }
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0)
  );
  var out: VertexOut;
  out.position = vec4<f32>(positions[index],0.0,1.0);
  return out;
}
fn extract(c: vec3<f32>) -> vec3<f32> {
  let color = max(c,vec3<f32>(0.0));
  let brightness = max(color.r,max(color.g,color.b));
  var soft = 0.0;
  if (params.knee > 0.0) {
    soft = clamp((brightness-params.threshold+params.knee)/(2.0*params.knee),0.0,1.0);
  }
  let contribution = max(brightness-params.threshold,params.knee*soft*soft);
  if (brightness <= 1e-8) { return vec3<f32>(0.0); }
  return color*(contribution/brightness);
}
@fragment fn thresholdDownsample(input: VertexOut) -> @location(0) vec4<f32> {
  let p = vec2<u32>(input.position.xy);
  let dims = textureDimensions(sourceTexture,0);
  var sum = vec3<f32>(0.0); var count = 0.0;
  for (var y=0u;y<2u;y+=1u) { for (var x=0u;x<2u;x+=1u) {
    let q = p*2u+vec2<u32>(x,y);
    if (q.x<dims.x && q.y<dims.y) { sum += extract(textureLoad(sourceTexture,vec2<i32>(q),0).rgb); count += 1.0; }
  }}
  return vec4<f32>(sum/max(count,1.0),1.0);
}
@fragment fn plainDownsample(input: VertexOut) -> @location(0) vec4<f32> {
  let p = vec2<u32>(input.position.xy);
  let dims = textureDimensions(sourceTexture,0);
  var sum = vec3<f32>(0.0); var count = 0.0;
  for (var y=0u;y<2u;y+=1u) { for (var x=0u;x<2u;x+=1u) {
    let q = p*2u+vec2<u32>(x,y);
    if (q.x<dims.x && q.y<dims.y) { sum += textureLoad(sourceTexture,vec2<i32>(q),0).rgb; count += 1.0; }
  }}
  return vec4<f32>(sum/max(count,1.0),1.0);
}
fn blur(p: vec2<u32>, horizontal: bool) -> vec4<f32> {
  let dims = textureDimensions(sourceTexture,0);
  let radius = i32(params.radius);
  let maxCoord = vec2<i32>(dims)-vec2<i32>(1);
  let sigma = max(f32(params.radius)*0.5,0.5);
  var sum = vec3<f32>(0.0); var total = 0.0;
  for (var k=-radius;k<=radius;k+=1) {
    let delta = select(vec2<i32>(0,k),vec2<i32>(k,0),horizontal);
    let q = clamp(vec2<i32>(p)+delta,vec2<i32>(0),maxCoord);
    let weight = select(1.0,exp(-f32(k*k)/(2.0*sigma*sigma)),params.radius>0u);
    sum += textureLoad(sourceTexture,q,0).rgb*weight; total += weight;
  }
  return vec4<f32>(sum/max(total,1e-8),1.0);
}
@fragment fn blurX(input: VertexOut) -> @location(0) vec4<f32> { return blur(vec2<u32>(input.position.xy),true); }
@fragment fn blurY(input: VertexOut) -> @location(0) vec4<f32> { return blur(vec2<u32>(input.position.xy),false); }
fn clean(v: f32) -> f32 { if (v!=v) { return 0.0; } return clamp(v,0.0,65504.0); }
@fragment fn composite(input: VertexOut) -> @location(0) vec4<f32> {
  let p = vec2<u32>(input.position.xy);
  let baseDims = textureDimensions(sourceTexture,0);
  let glowDims = textureDimensions(glowTexture,0);
  let q = min(p*glowDims/baseDims,glowDims-vec2<u32>(1));
  let base = textureLoad(sourceTexture,vec2<i32>(p),0);
  let glow = textureLoad(glowTexture,vec2<i32>(q),0).rgb;
  let intensity = min(params.intensity,65504.0);
  return vec4<f32>(
    min(clean(base.r)+min(clean(glow.r),65504.0/max(intensity,1e-8))*intensity,65504.0),
    min(clean(base.g)+min(clean(glow.g),65504.0/max(intensity,1e-8))*intensity,65504.0),
    min(clean(base.b)+min(clean(glow.b),65504.0/max(intensity,1e-8))*intensity,65504.0),
    base.a
  );
}
`;

export interface TerraTextureBloomQualityResources {
  readonly plan: TerraTextureBloomQualityPlan;
  readonly width: number;
  readonly height: number;
  readonly outputTexture: GPUTexture;
  readonly outputView: GPUTextureView;
  readonly isDisposed: boolean;
  /** Caller submits or discards encoders that reference owned targets before dispose(). */
  encode(encoder: GPUCommandEncoder): void;
  /** Idempotent immediate release; call directly on device loss. */
  dispose(): void;
  /** Blocks encoding now and releases after prior submitted work settles. */
  disposeAfterSubmittedWork(): Promise<void>;
}

function gpuErrorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error !== null && typeof error === 'object' && 'message' in error && typeof error.message === 'string') return error.message;
  return String(error);
}

function scopes<T>(device: GPUDevice, run: () => T): Promise<T> {
  return (async () => {
    let failed = false;
    let cause: unknown;
    let result!: T;
    let validation = false, oom = false;
    const errors: unknown[] = [];
    try {
      device.pushErrorScope('validation'); validation = true;
      device.pushErrorScope('out-of-memory'); oom = true;
      result = run();
    } catch (error) { failed = true; cause = error; }
    const pending: Promise<GPUError | null>[] = [];
    if (oom) { try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
    if (validation) { try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
    for (const item of await Promise.allSettled(pending)) {
      if (item.status === 'rejected') errors.push(item.reason);
      else if (item.value) errors.push(item.value);
    }
    if (failed) throw new TerraTextureBloomQualityError('GPU bloom quality setup failed: ' + String(cause), cause);
    if (errors.length) throw new TerraTextureBloomQualityError('GPU bloom quality validation failed: ' + errors.map(gpuErrorText).join('; '), errors[0]);
    return result;
  })();
}

/**
 * Creates a GPU-resident multilevel bloom chain. The caller must provide a
 * finite rgba16float source for CPU/GPU oracle parity; texture contents cannot
 * be scanned by this helper. The caller owns the source and must keep it alive
 * until every submitted encoder that uses the returned resources has completed.
 * Device-loss teardown is caller-owned.
 */
export async function createTerraTextureBloomQuality(
  device: GPUDevice,
  width: number,
  height: number,
  source: GPUTexture,
  options: { readonly threshold: number; readonly knee: number; readonly intensity: number },
  quality: TerraTextureBloomQualityPreset | TerraTextureBloomQuality,
): Promise<TerraTextureBloomQualityResources> {
  const plan = planTerraTextureBloomQuality(width, height, quality);
  if (!device || !source || source.width !== width || source.height !== height ||
      source.format !== 'rgba16float' || (source.usage & TEXTURE_BINDING) === 0) {
    throw new TerraTextureBloomQualityError('source must be a matching rgba16float texture with TEXTURE_BINDING usage');
  }
  if (!options || ![options.threshold, options.knee, options.intensity].every(Number.isFinite) ||
      options.threshold < 0 || options.knee < 0 || options.knee > 65504 || options.intensity < 0 ||
      ![Math.fround(options.threshold),Math.fround(options.knee),Math.fround(options.intensity)].every(Number.isFinite)) {
    throw new TerraTextureBloomQualityError('threshold, knee, and intensity must be finite Float32-compatible non-negative values; knee <= 65504');
  }
  if (width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D ||
      plan.levels.some((level) => level.width > device.limits.maxTextureDimension2D || level.height > device.limits.maxTextureDimension2D)) {
    throw new TerraTextureBloomQualityError('bloom quality target exceeds maxTextureDimension2D');
  }
  const radius = plan.radius;
  const paramBytes = new ArrayBuffer(16);
  const paramView = new DataView(paramBytes);
  const thresholdF32 = Math.fround(options.threshold);
  const kneeF32 = Math.fround(options.knee);
  const totalIntensityF32 = Math.min(Math.fround(options.intensity), 65504);
  const perLevelIntensityF32 = Math.fround(totalIntensityF32 / plan.levels.length);
  paramView.setFloat32(0,thresholdF32,true); paramView.setFloat32(4,kneeF32,true);
  paramView.setUint32(8,radius,true); paramView.setFloat32(12,perLevelIntensityF32,true);

  const owned: GPUTexture[] = [];
  let parameter: GPUBuffer | undefined;
  let disposed = false;
  let resourcesReleased = false;
  let disposePromise: Promise<void> | undefined;
  const releaseOwnedResources = (): void => {
    if(resourcesReleased)return;
    resourcesReleased=true;
    for(const item of owned){try{item.destroy();}catch{}}
    owned.length=0;
    try{parameter?.destroy();}catch{}
    parameter=undefined;
  };
  const texture = (label:string,w:number,h:number):GPUTexture => {
    const created = device.createTexture({label,size:[w,h],format:'rgba16float',usage:USAGE});
    owned.push(created); return created;
  };
  try {
    const module = device.createShaderModule({label:'Terra multilevel HDR bloom WGSL',code:WGSL});
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message)=>message.type==='error');
    if (errors.length) throw new TerraTextureBloomQualityError('WGSL compilation failed: '+errors.map((e)=>e.message).join('; '));
    const made = await scopes(device,()=>{
      parameter=device.createBuffer({label:'Terra multilevel bloom parameters',size:16,usage:BUFFER_UNIFORM|BUFFER_COPY_DST});
      device.queue.writeBuffer(parameter,0,paramBytes);
      const layout=device.createBindGroupLayout({entries:[
        {binding:0,visibility:FRAGMENT_STAGE,texture:{sampleType:'unfilterable-float',viewDimension:'2d'}},
        {binding:1,visibility:FRAGMENT_STAGE,texture:{sampleType:'unfilterable-float',viewDimension:'2d'}},
        {binding:2,visibility:FRAGMENT_STAGE,buffer:{type:'uniform',minBindingSize:16}},
      ]});
      const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
      const entries=['thresholdDownsample','plainDownsample','blurX','blurY','composite'];
      const pipelines=entries.map((entry)=>device.createRenderPipeline({
        label:'Terra bloom quality '+entry,layout:pipelineLayout,
        vertex:{module,entryPoint:'vertexMain'},
        fragment:{module,entryPoint:entry,targets:[{format:'rgba16float'}]},
        primitive:{topology:'triangle-list',cullMode:'none'},
      }));
      return {layout,pipelines};
    });
    const targetState = await scopes(device, () => {
      const levels = plan.levels.map((size, index) => ({
        down: texture('Terra bloom quality level ' + index + ' downsample', size.width, size.height),
        horizontal: texture('Terra bloom quality level ' + index + ' horizontal', size.width, size.height),
        glow: texture('Terra bloom quality level ' + index + ' vertical', size.width, size.height),
      }));
      const outputA = texture('Terra bloom quality composite A', width, height);
      const outputB = plan.levels.length > 1 ? texture('Terra bloom quality composite B', width, height) : undefined;
      const bind = (a: GPUTexture, b: GPUTexture): GPUBindGroup => device.createBindGroup({ layout: made.layout, entries: [
        { binding: 0, resource: a.createView() }, { binding: 1, resource: b.createView() },
        { binding: 2, resource: { buffer: parameter! } },
      ] });
      const groups = levels.map((level, index) => ({
        down: bind(index === 0 ? source : levels[index - 1]!.down, index === 0 ? source : levels[index - 1]!.down),
        blurX: bind(level.down, level.down),
        blurY: bind(level.horizontal, level.horizontal),
      }));
      const composites = levels.map((level, index) => {
        const base = index === 0 ? source : (index % 2 === 1 ? outputA : outputB!);
        return bind(base, level.glow);
      });
      return { levels, outputA, outputB, groups, composites };
    });
    const { levels, outputA, outputB, groups, composites: compositeGroups } = targetState;
    const render = (encoder: GPUCommandEncoder, pipeline: GPURenderPipeline, group: GPUBindGroup, target: GPUTexture, label: string): void => {
      const pass = encoder.beginRenderPass({ label, colorAttachments: [{ view: target.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
    };
    const finalOutput = plan.levels.length === 1 ? outputA : (plan.levels.length % 2 === 1 ? outputA : outputB!);
    return {
      plan,width,height,
      get outputTexture(){return finalOutput;},
      get outputView(){return finalOutput.createView();},
      get isDisposed(){return disposed;},
      encode(encoder):void {
        if(disposed) throw new TerraTextureBloomQualityError('bloom quality resources are disposed');
        for(let i=0;i<levels.length;i++){
          const group=groups[i]!;
          const level=levels[i]!;
          render(encoder,made.pipelines[i===0?0:1]!,group.down,level.down,'Terra bloom quality downsample '+i);
          render(encoder,made.pipelines[2]!,group.blurX,level.horizontal,'Terra bloom quality blur X '+i);
          render(encoder,made.pipelines[3]!,group.blurY,level.glow,'Terra bloom quality blur Y '+i);
          const target=i%2===0?outputA:outputB!;
          render(encoder,made.pipelines[4]!,compositeGroups[i]!,target,'Terra bloom quality accumulate '+i);
        }
      },
      dispose():void {
        if(disposed)return;
        disposed=true;
        releaseOwnedResources();
      },
      disposeAfterSubmittedWork():Promise<void> {
        if(disposePromise)return disposePromise;
        if(resourcesReleased)return Promise.resolve();
        disposed=true;
        disposePromise=(async()=>{
          let fenceError:unknown;
          try { await device.queue.onSubmittedWorkDone(); } catch(error) { fenceError=error; }
          releaseOwnedResources();
          if(fenceError!==undefined) {
            throw new TerraTextureBloomQualityError('queue fence failed while disposing bloom quality resources: '+String(fenceError),fenceError);
          }
        })();
        return disposePromise;
      },
    };
  } catch(error) {
    for(const item of owned){try{item.destroy();}catch{}}
    try{parameter?.destroy();}catch{}
    if(error instanceof TerraTextureBloomQualityError) throw error;
    throw new TerraTextureBloomQualityError('bloom quality allocation failed: '+(error instanceof Error?error.message:String(error)),error);
  }
}

export interface TerraTextureBloomQualityCpuResult {
  readonly composite: Float32Array;
  readonly glowLevels: readonly Float32Array[];
}

/** CPU oracle; rejects non-finite source channels and non-finite/out-of-contract options. */
export function terraTextureBloomQualityCpu(
  rgba: Float32Array,width:number,height:number,
  options:{readonly threshold:number;readonly knee:number;readonly intensity:number},
  quality:TerraTextureBloomQualityPreset|TerraTextureBloomQuality,
):TerraTextureBloomQualityCpuResult {
  const plan=planTerraTextureBloomQuality(width,height,quality);
  if(!(rgba instanceof Float32Array)||rgba.length!==width*height*4||!options||
      ![options.threshold,options.knee,options.intensity].every(Number.isFinite)||
      options.threshold<0||options.knee<0||options.knee>65504||options.intensity<0||
      ![Math.fround(options.threshold),Math.fround(options.knee),Math.fround(options.intensity)].every(Number.isFinite)) {
    throw new TerraTextureBloomQualityError('CPU reference requires tightly packed RGBA Float32 input and finite non-negative options with knee <= 65504');
  }
  const threshold=Math.fround(options.threshold);
  const knee=Math.fround(options.knee);
  const totalIntensity=Math.min(Math.fround(options.intensity),65504);
  const perLevelIntensity=Math.fround(totalIntensity/plan.levels.length);
  for(const value of rgba) if(!Number.isFinite(value)) throw new TerraTextureBloomQualityError('CPU source contains a non-finite value');
  const downsample=(input:Float32Array,iw:number,ih:number,ow:number,oh:number,extractFirst:boolean):Float32Array=>{
    const out=new Float32Array(ow*oh*4);
    for(let y=0;y<oh;y++)for(let x=0;x<ow;x++){
      let count=0; const d=(y*ow+x)*4;
      for(let oy=0;oy<2;oy++)for(let ox=0;ox<2;ox++){
        const sx=x*2+ox,sy=y*2+oy;if(sx>=iw||sy>=ih)continue;
        const s=(sy*iw+sx)*4; let color=[input[s]!,input[s+1]!,input[s+2]!];
        if(extractFirst){
          const c=color.map(v=>Math.max(0,v)); const brightness=Math.max(...c);
          let soft=0;if(knee>0)soft=Math.max(0,Math.min(1,(brightness-threshold+knee)/(2*knee)));
          const contribution=Math.max(brightness-threshold,knee*soft*soft);
          const scale=brightness>1e-8?contribution/brightness:0;color=c.map(v=>v*scale);
        }
        out[d]+=color[0]!;out[d+1]+=color[1]!;out[d+2]+=color[2]!;count++;
      }
      out[d]/=count;out[d+1]/=count;out[d+2]/=count;out[d+3]=1;
    }
    return out;
  };
  const blur=(input:Float32Array,w:number,h:number):Float32Array=>{
    const weights:number[]=[];const sigma=Math.max(plan.radius*.5,.5);let total=0;
    for(let k=-plan.radius;k<=plan.radius;k++){const v=plan.radius===0?1:Math.exp(-(k*k)/(2*sigma*sigma));weights.push(v);total+=v;}
    const norm=weights.map(v=>v/total),temp=new Float32Array(input.length),out=new Float32Array(input.length);
    for(let y=0;y<h;y++)for(let x=0;x<w;x++)for(let c=0;c<3;c++){
      let sum=0;for(let k=-plan.radius;k<=plan.radius;k++){const sx=Math.max(0,Math.min(w-1,x+k));sum+=input[(y*w+sx)*4+c]!*norm[k+plan.radius]!;}
      temp[(y*w+x)*4+c]=sum;
    }
    for(let y=0;y<h;y++)for(let x=0;x<w;x++)for(let c=0;c<3;c++){
      let sum=0;for(let k=-plan.radius;k<=plan.radius;k++){const sy=Math.max(0,Math.min(h-1,y+k));sum+=temp[(sy*w+x)*4+c]!*norm[k+plan.radius]!;}
      out[(y*w+x)*4+c]=sum;
    }
    for(let p=0;p<w*h;p++)out[p*4+3]=1;
    return out;
  };
  let previous=rgba,previousWidth=width,previousHeight=height;
  const glowLevels:Float32Array[]=[];
  for(let i=0;i<plan.levels.length;i++){
    const size=plan.levels[i]!;
    const down=downsample(previous,previousWidth,previousHeight,size.width,size.height,i===0);
    const glow=blur(down,size.width,size.height);glowLevels.push(glow);
    previous=down;previousWidth=size.width;previousHeight=size.height;
  }
  const composite=new Float32Array(rgba.length);const scale=perLevelIntensity;
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const p=(y*width+x)*4;composite[p]=Math.min(65504,Math.max(0,rgba[p]!));
    composite[p+1]=Math.min(65504,Math.max(0,rgba[p+1]!));composite[p+2]=Math.min(65504,Math.max(0,rgba[p+2]!));composite[p+3]=rgba[p+3]!;
    for(let i=0;i<glowLevels.length;i++){
      const size=plan.levels[i]!,gx=Math.min(size.width-1,Math.floor(x*size.width/width)),gy=Math.min(size.height-1,Math.floor(y*size.height/height));
      const g=(gy*size.width+gx)*4;
      composite[p]=Math.min(65504,composite[p]!+Math.max(0,glowLevels[i]![g]!)*scale);
      composite[p+1]=Math.min(65504,composite[p+1]!+Math.max(0,glowLevels[i]![g+1]!)*scale);
      composite[p+2]=Math.min(65504,composite[p+2]!+Math.max(0,glowLevels[i]![g+2]!)*scale);
    }
  }
  return {composite,glowLevels};
}
