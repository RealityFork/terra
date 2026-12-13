import { terraGpuShaderSource } from '../gpu/device.ts';
/**
 * Reusable standalone GPU billboards for Terra particle state buffers.
 *
 * This module consumes borrowed 48-byte Particle state buffers and emits camera-facing
 * quads into caller-owned color/depth attachments. It does not simulate particles,
 * render shadows, or integrate with the viewer. Optional GPU depth sorting orders alpha
 * particles within each emitter; emitter order remains scene binding order, so intersections
 * across emitters are approximate. Additive emitters are never sorted.
 */
import type {
  TerraGltfParticleEmitterSceneFrame,
  TerraGltfParticleEmitterBinding,
} from '../gltf/gltf-particle-emitter-scene.ts';

export const TERRA_PARTICLE_BILLBOARD_STATE_STRIDE = 48;
export const TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS = 32;
export const TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES = 4096;
export const TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES = 192;
export const TERRA_PARTICLE_BILLBOARD_MAX_RADIUS = 10;
export const TERRA_PARTICLE_BILLBOARD_MAX_LINEAR_COLOR = 16;
export const TERRA_PARTICLE_BILLBOARD_SORT_ITEM_BYTES = 16;
export const TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES = 1024 * 1024;

export class TerraParticleBillboardRendererError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraParticleBillboardRendererError';
  }
}

export type TerraParticleBillboardBlendMode = 'alpha' | 'additive';
export type TerraParticleBillboardColor = readonly [number, number, number, number];
export type TerraParticleBillboardVec3 = readonly [number, number, number];
export interface TerraParticleBillboardCamera {
  /** Column-major forward-Z world-to-clip matrix: WebGPU clip depth 0 is near and 1 is far. */
  readonly viewProjection: ArrayLike<number>;
  /** Orthonormal world-space camera axes. */
  readonly right: TerraParticleBillboardVec3;
  readonly up: TerraParticleBillboardVec3;
  readonly width: number;
  readonly height: number;
}

export interface TerraParticleBillboardAppearance {
  /** Linear RGB, bounded to [0,16], plus alpha in [0,1]. */
  readonly color: TerraParticleBillboardColor;
  /** World-space billboard radius, bounded by maxBillboardRadius. */
  readonly radius: number;
  /** Optional soft-particle fade range in normalized forward-Z clip-depth units [0,1], not world distance. */
  readonly softDepthFadeRange?: number;
  readonly blendMode?: TerraParticleBillboardBlendMode;
}

export interface TerraParticleBillboardTimestampCapture {
  readonly querySet: GPUQuerySet;
  /** Buffer created with QUERY_RESOLVE and COPY_SRC usage; the renderer writes 4 u64 timestamps here. */
  readonly resolveBuffer: GPUBuffer;
  readonly byteOffset?: number;
}

export interface TerraParticleBillboardRendererOptions {
  readonly colorFormat: GPUTextureFormat;
  readonly depthFormat?: GPUTextureFormat;
  /** May lower but cannot exceed the hard caps below. */
  readonly maxEmitters?: number;
  readonly maxParticles?: number;
  readonly maxBillboardRadius?: number;
  /** Opt-in soft particles: samples the bound depth view while attaching it read-only. */
  readonly softDepthFade?: boolean;
  /** Opt-in per-emitter GPU bitonic sort for alpha blending. Additive draws bypass sorting. */
  readonly depthSortAlpha?: boolean;
  /** May lower but cannot exceed the 1 MiB aggregate GPU sort scratch cap (state snapshot, items, metadata, parameters). */
  readonly maxSortingBytes?: number;
}

export interface TerraParticleBillboardRenderer {
  readonly status: 'ready' | 'device-lost' | 'disposed';
  readonly reason?: string;
  readonly maxEmitters: number;
  readonly maxParticles: number;
  readonly depthSortAlpha: boolean;
  readonly softDepthFade: boolean;
  readonly sortingBytes: number;
  /**
   * Replace borrowed state-buffer bindings transactionally. The renderer never
   * destroys these simulation-owned buffers. Rebind after the runtime changes scene.
   */
  bindScene(bindings: readonly TerraGltfParticleEmitterBinding[]): Promise<boolean>;
  /**
   * Bind a sampleable depth view for soft particles. The render method must use this exact view
   * as its depth attachment; the soft pass attaches it read-only and samples it.
   * Await queue completion before destroying a previously bound depth texture.
   */
  bindSoftDepthView(view: GPUTextureView): Promise<boolean>;
  /** Waits for queued draws, then forgets the borrowed depth view. */
  clearSoftDepthView(): Promise<void>;
  /**
   * Draw one runtime scene frame into loaded attachments and submit one render command.
   * When enabled, alpha particles are GPU-sorted far-to-near within each emitter with
   * particle-index tie breaks. Emitter order stays scene binding order, so sorting does
   * not resolve intersections between emitters. Additive draws bypass sorting. Sorting costs
   * O(N log²N) compare work per alpha emitter. One emitter at 4096 items uses 79 dispatches.
   * Emitters share the key and common-stage dispatches while retaining independent ranges;
   * capacities [129 × 31, 97] total 4096 and now use 37 dispatches instead of 1176.
   * The 1 MiB aggregate scratch cap bounds storage. GPU performance is unmeasured.
   * Call after its simulation step on the same queue. Views must use configured color/depth
   * formats, match the camera viewport, be sampleCount=1, and belong to this device; ownership is not inspectable.
   * With soft fade, depth must be forward-Z [0,1], the exact bound view, read-only, and distinct from color.
   */
  render(
    frame: TerraGltfParticleEmitterSceneFrame,
    colorView: GPUTextureView,
    depthView: GPUTextureView,
    camera: TerraParticleBillboardCamera,
    appearances?: ReadonlyMap<number, TerraParticleBillboardAppearance>,
    timestampCapture?: TerraParticleBillboardTimestampCapture,
  ): TerraParticleBillboardRenderResult;
  /** Test seam: borrowed sort item buffer; copy it on the same queue only for explicit diagnostics. */
  getSortedItemsBufferForDiagnostics(nodeIndex: number): GPUBuffer | undefined;
  /** Waits for submitted draws, then destroys only renderer-owned resources. */
  dispose(): Promise<void>;
}

export interface TerraParticleBillboardRenderResult {
  readonly mode: 'rendered' | 'fallback';
  readonly reason?: string;
  readonly drawCalls: number;
  readonly particleInstances: number;
}

interface BoundEmitter {
  readonly nodeIndex: number;
  readonly capacity: number;
  readonly stateBuffer: GPUBuffer;
  readonly bindGroup: GPUBindGroup;
  readonly sortOffset: number;
  readonly particleOffset: number;
  readonly slot: number;
  readonly sortCount: number;
}
interface SceneSortResources {
  readonly computeBindGroup: GPUBindGroup;
  readonly particleBuffer: GPUBuffer;
  readonly sortBuffer: GPUBuffer;
  readonly emitterMetaBuffer: GPUBuffer;
  readonly sortParamsBuffer: GPUBuffer;
  readonly maxSortCount: number;
  readonly stageCount: number;
  readonly paramsScratch: Uint8Array<ArrayBuffer>;
  readonly metadataScratch: Uint8Array<ArrayBuffer>;
}

interface LossState { lost: boolean; }

const SHADER = `
struct Particle {
  position: vec4<f32>,
  velocity: vec4<f32>,
  age: f32,
  lifetime: f32,
  active: u32,
  emissionId: u32,
};
struct ParticleArray { values: array<Particle> };
struct RenderUniforms {
  viewProjection: mat4x4<f32>,
  emitterWorld: mat4x4<f32>,
  cameraRight: vec4<f32>,
  cameraUp: vec4<f32>,
  color: vec4<f32>,
  radius: f32,
  sortMode: u32,
  sortStart: u32,
  softDepthFadeRange: f32,
};
@group(0) @binding(0) var<storage, read> particleArray: ParticleArray;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
struct SortItem { bucket: u32, depth: f32, particleIndex: u32, pad: u32 };
struct SortItemArray { values: array<SortItem> };
@group(0) @binding(2) var<storage, read> sortItems: SortItemArray;
@group(1) @binding(0) var sceneDepth: texture_depth_2d;

struct VertexOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) localCorner: vec2<f32>,
  @location(1) ageFade: f32,
  @location(2) @interpolate(flat) active: u32,
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VertexOut {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)
  );
  var particleIndex = instanceIndex;
  var sortedBucket = 0u;
  if (uniforms.sortMode != 0u) {
    let item = sortItems.values[uniforms.sortStart + instanceIndex];
    particleIndex = item.particleIndex;
    sortedBucket = item.bucket;
  }
  var particle: Particle;
  if (sortedBucket != 0u) {
    particle = Particle(vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 1.0, 0u, 0u);
  } else {
    particle = particleArray.values[particleIndex];
  }
  var output: VertexOut;
  output.localCorner = corners[vertexIndex];
  output.active = particle.active;
  output.ageFade = select(0.0, clamp(1.0 - particle.age / max(particle.lifetime, 1e-6), 0.0, 1.0), particle.active != 0u);
  if (particle.active == 0u) {
    output.clipPosition = vec4<f32>(3.0, 3.0, 2.0, 1.0);
    return output;
  }
  let centerWorld = uniforms.emitterWorld * particle.position;
  let cornerWorld = centerWorld.xyz
    + uniforms.cameraRight.xyz * corners[vertexIndex].x * uniforms.radius
    + uniforms.cameraUp.xyz * corners[vertexIndex].y * uniforms.radius;
  output.clipPosition = uniforms.viewProjection * vec4<f32>(cornerWorld, 1.0);
  return output;
}

@fragment
fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  if (input.active == 0u || dot(input.localCorner, input.localCorner) > 1.0) { discard; }
  let alpha = uniforms.color.a * input.ageFade;
  return vec4<f32>(uniforms.color.rgb, alpha);
}

@fragment
fn softFragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  if (input.active == 0u || dot(input.localCorner, input.localCorner) > 1.0) { discard; }
  let pixel = vec2<i32>(input.clipPosition.xy);
  let sceneDepthValue = textureLoad(sceneDepth, pixel, 0);
  // Forward-Z clear depth is 1.0. Preserve particles in empty pixels.
  var fade = 1.0;
  if (sceneDepthValue < 1.0) {
    fade = clamp((sceneDepthValue - input.clipPosition.z) / uniforms.softDepthFadeRange, 0.0, 1.0);
  }
  let alpha = uniforms.color.a * input.ageFade * fade;
  return vec4<f32>(uniforms.color.rgb, alpha);
}
`;

const UNIFORM_STRIDE = 256;
const SORT_PARAM_BYTES = 16;

const SORT_SHADER = `
struct Particle {
  position: vec4<f32>, velocity: vec4<f32>, age: f32, lifetime: f32,
  active: u32, emissionId: u32,
};
struct ParticleArray { values: array<Particle> };
struct SortItem { bucket: u32, depth: f32, particleIndex: u32, pad: u32 };
struct SortItemArray { values: array<SortItem> };
struct EmitterMeta {
  offsets: vec4<u32>,
  emitterWorld: mat4x4<f32>,
  viewProjection: mat4x4<f32>,
};
struct EmitterMetaArray { values: array<EmitterMeta> };
struct SortParams { workCount: u32, emitterCount: u32, k: u32, j: u32 };
@group(0) @binding(0) var<storage, read> particleArray: ParticleArray;
@group(0) @binding(1) var<storage, read_write> items: SortItemArray;
@group(0) @binding(2) var<storage, read> emitters: EmitterMetaArray;
@group(0) @binding(3) var<uniform> sortParams: SortParams;

fn itemLess(a: SortItem, b: SortItem) -> bool {
  if (a.bucket != b.bucket) { return a.bucket < b.bucket; }
  if (a.bucket == 0u && a.depth != b.depth) { return a.depth > b.depth; }
  return a.particleIndex < b.particleIndex;
}

@compute @workgroup_size(64)
fn makeDepthKeys(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let emitterIndex = gid.y;
  if (index >= sortParams.workCount || emitterIndex >= sortParams.emitterCount) { return; }
  let emitter = emitters.values[emitterIndex];
  let particleBase = emitter.offsets.x;
  let capacity = emitter.offsets.y;
  let sortCount = emitter.offsets.z;
  let itemBase = emitter.offsets.w;
  if (sortCount == 0u || index >= sortCount) { return; }
  if (index >= capacity) {
    items.values[itemBase + index] = SortItem(1u, 0.0, 0xffffffffu, 0u);
    return;
  }
  let particle = particleArray.values[particleBase + index];
  var bucket = 1u;
  var depth = 0.0;
  if (particle.active != 0u) {
    let centerWorld = emitter.emitterWorld * particle.position;
    let clip = emitter.viewProjection * centerWorld;
    if (clip.w > 1e-6) {
      let clipDepth = clip.z / clip.w;
      if (clipDepth >= 0.0 && clipDepth <= 1.0) {
        bucket = 0u;
        depth = clipDepth;
      }
    }
  }
  items.values[itemBase + index] = SortItem(bucket, depth, index, 0u);
}

@compute @workgroup_size(64)
fn bitonicStage(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let emitterIndex = gid.y;
  if (index >= sortParams.workCount || emitterIndex >= sortParams.emitterCount) { return; }
  let emitter = emitters.values[emitterIndex];
  let sortCount = emitter.offsets.z;
  if (sortCount < sortParams.k || index >= sortCount) { return; }
  let itemBase = emitter.offsets.w;
  let partner = index ^ sortParams.j;
  if (partner <= index || partner >= sortCount) { return; }
  let left = items.values[itemBase + index];
  let right = items.values[itemBase + partner];
  let ascending = (index & sortParams.k) == 0u;
  let swap = select(itemLess(right, left), itemLess(left, right), !ascending);
  if (swap) {
    items.values[itemBase + index] = right;
    items.values[itemBase + partner] = left;
  }
}
`;

const GPU_BUFFER_USAGE_STORAGE = 0x80;
const GPU_BUFFER_USAGE_UNIFORM = 0x40;
const GPU_BUFFER_USAGE_COPY_DST = 0x08;
const GPU_BUFFER_USAGE_COPY_SRC = 0x04;
const GPU_BUFFER_USAGE_QUERY_RESOLVE = 0x0200;
const GPU_SHADER_STAGE_VERTEX = 0x1;
const GPU_SHADER_STAGE_COMPUTE = 0x4;
const GPU_SHADER_STAGE_FRAGMENT = 0x2;
const DEFAULT_APPEARANCE: TerraParticleBillboardAppearance = Object.freeze({
  color: [1, 1, 1, 0.5] as const,
  radius: 0.05,
  blendMode: 'alpha',
});

function finiteF32(value: number, label: string): number {
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new TerraParticleBillboardRendererError(`${label} must be finite Float32`);
  }
  return Math.fround(value);
}

function validateCamera(camera: TerraParticleBillboardCamera): void {
  if (!camera || typeof camera !== 'object') throw new TerraParticleBillboardRendererError('camera is required');
  if (!Number.isSafeInteger(camera.width) || camera.width <= 0 ||
      !Number.isSafeInteger(camera.height) || camera.height <= 0) {
    throw new TerraParticleBillboardRendererError('camera viewport dimensions must be positive integers');
  }
  if (!camera.viewProjection || camera.viewProjection.length !== 16) {
    throw new TerraParticleBillboardRendererError('viewProjection must contain 16 values');
  }
  for (let index = 0; index < 16; index += 1) finiteF32(camera.viewProjection[index]!, `viewProjection[${index}]`);
  const axes = [camera.right, camera.up] as const;
  for (const axis of axes) {
    if (!axis || axis.length !== 3) throw new TerraParticleBillboardRendererError('camera axes must be 3-vectors');
    for (const value of axis) finiteF32(value, 'camera axis');
    const length = Math.hypot(axis[0], axis[1], axis[2]);
    if (Math.abs(length - 1) > 1e-3) throw new TerraParticleBillboardRendererError('camera right/up axes must be normalized');
  }
  const dot = camera.right[0] * camera.up[0] + camera.right[1] * camera.up[1] + camera.right[2] * camera.up[2];
  if (Math.abs(dot) > 1e-3) throw new TerraParticleBillboardRendererError('camera right/up axes must be orthogonal');
}

function validateAppearance(value: TerraParticleBillboardAppearance, maxRadius: number, softDepthFadeEnabled: boolean): TerraParticleBillboardAppearance {
  if (!value || typeof value !== 'object' || !Array.isArray(value.color) || value.color.length !== 4) {
    throw new TerraParticleBillboardRendererError('appearance color must be an RGBA tuple');
  }
  const color = value.color.map((component, index) => {
    const linear = finiteF32(component, `appearance color[${index}]`);
    const max = index === 3 ? 1 : TERRA_PARTICLE_BILLBOARD_MAX_LINEAR_COLOR;
    if (linear < 0 || linear > max) throw new TerraParticleBillboardRendererError(`appearance color[${index}] is outside [0,${max}]`);
    return linear;
  }) as [number, number, number, number];
  const radius = finiteF32(value.radius, 'appearance radius');
  if (radius <= 0 || radius > maxRadius) throw new TerraParticleBillboardRendererError(`appearance radius must be in (0,${maxRadius}]`);
  const blendMode = value.blendMode ?? 'alpha';
  if (blendMode !== 'alpha' && blendMode !== 'additive') throw new TerraParticleBillboardRendererError('blendMode must be alpha or additive');
  let softDepthFadeRange: number | undefined;
  if (value.softDepthFadeRange !== undefined) {
    if (!softDepthFadeEnabled) throw new TerraParticleBillboardRendererError('soft depth fade was not enabled when creating the renderer');
    softDepthFadeRange = finiteF32(value.softDepthFadeRange, 'soft depth fade range');
    if (softDepthFadeRange <= 0 || softDepthFadeRange > 1) throw new TerraParticleBillboardRendererError('soft depth fade range must be in (0,1] normalized clip-depth units');
  }
  return Object.freeze({ color: Object.freeze(color), radius, blendMode,
    ...(softDepthFadeRange === undefined ? {} : { softDepthFadeRange }) });
}

function makeUniformBytes(
  destination: Uint8Array<ArrayBuffer>,
  offset: number,
  camera: TerraParticleBillboardCamera,
  worldMatrix: readonly number[],
  appearance: TerraParticleBillboardAppearance,
  sorted: boolean,
  sortOffset: number,
): void {
  const view = new DataView(destination.buffer, destination.byteOffset + offset, TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES);
  for (let index = 0; index < 16; index += 1) view.setFloat32(index * 4, finiteF32(camera.viewProjection[index]!, 'viewProjection'), true);
  for (let index = 0; index < 16; index += 1) view.setFloat32(64 + index * 4, finiteF32(worldMatrix[index]!, 'emitter world matrix'), true);
  camera.right.forEach((value, index) => view.setFloat32(128 + index * 4, finiteF32(value, 'camera right'), true));
  camera.up.forEach((value, index) => view.setFloat32(144 + index * 4, finiteF32(value, 'camera up'), true));
  appearance.color.forEach((value, index) => view.setFloat32(160 + index * 4, value, true));
  view.setFloat32(176, appearance.radius, true);
  view.setUint32(180, sorted ? 1 : 0, true);
  view.setUint32(184, sorted ? sortOffset : 0, true);
  view.setFloat32(188, appearance.softDepthFadeRange ?? 0, true);
}

function isDeviceLost(lost: LossState): boolean { return lost.lost; }

function nextPowerOfTwo(value: number): number {
  let result = 1;
  while (result < value) result *= 2;
  return result;
}

function makeSortStages(sortCount: number): readonly { k: number; j: number }[] {
  const result: Array<{ k: number; j: number }> = [];
  for (let k = 2; k <= sortCount; k *= 2) {
    for (let j = k / 2; j >= 1; j /= 2) result.push(Object.freeze({ k, j }));
  }
  return Object.freeze(result);
}

const SORT_EMITTER_META_BYTES = 144;

export interface TerraParticleBillboardSortPlan {
  readonly emitters: readonly {
    readonly capacity: number;
    readonly sortCount: number;
    readonly itemOffset: number;
    readonly particleOffset: number;
  }[];
  readonly maxSortCount: number;
  readonly stages: readonly { readonly k: number; readonly j: number }[];
  readonly sortItemBytes: number;
  readonly particleSnapshotBytes: number;
  readonly emitterMetadataBytes: number;
  readonly dispatchParameterBytes: number;
  readonly totalScratchBytes: number;
  readonly dispatchCount: number;
  readonly workgroupsX: number;
}

/** Plan independent item ranges while sharing stage dispatches across all emitters. */
export function planTerraParticleBillboardSort(
  capacities: readonly number[],
  sortParamStride = 256,
): TerraParticleBillboardSortPlan {
  if (!Array.isArray(capacities) || capacities.length > TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS) {
    throw new TerraParticleBillboardRendererError('sort planner exceeds emitter hard limit');
  }
  if (!Number.isSafeInteger(sortParamStride) || sortParamStride < SORT_PARAM_BYTES || sortParamStride % 16 !== 0) {
    throw new TerraParticleBillboardRendererError('sort planner parameter stride must be a 16-byte multiple');
  }
  let particleTotal = 0;
  let itemOffset = 0;
  let particleOffset = 0;
  let maxSortCount = 0;
  const emitters = capacities.map(capacity => {
    if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES) {
      throw new TerraParticleBillboardRendererError('sort planner capacity is outside renderer hard limit');
    }
    particleTotal += capacity;
    if (particleTotal > TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES) {
      throw new TerraParticleBillboardRendererError('sort planner exceeds aggregate particle hard limit');
    }
    const sortCount = nextPowerOfTwo(capacity);
    const result = Object.freeze({ capacity, sortCount, itemOffset, particleOffset });
    itemOffset += sortCount;
    particleOffset += capacity;
    maxSortCount = Math.max(maxSortCount, sortCount);
    return result;
  });
  const stages = Object.freeze(makeSortStages(maxSortCount));
  const sortItemBytes = itemOffset * TERRA_PARTICLE_BILLBOARD_SORT_ITEM_BYTES;
  const particleSnapshotBytes = particleTotal * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE;
  const emitterMetadataBytes = capacities.length * SORT_EMITTER_META_BYTES;
  const dispatchParameterBytes = capacities.length === 0 ? 0 : (stages.length + 1) * sortParamStride;
  const totalScratchBytes = sortItemBytes + particleSnapshotBytes + emitterMetadataBytes + dispatchParameterBytes;
  return Object.freeze({
    emitters: Object.freeze(emitters),
    maxSortCount,
    stages,
    sortItemBytes,
    particleSnapshotBytes,
    emitterMetadataBytes,
    dispatchParameterBytes,
    totalScratchBytes,
    dispatchCount: capacities.length === 0 ? 0 : stages.length + 1,
    workgroupsX: Math.ceil(maxSortCount / 64),
  });
}

/** CPU oracle for valid depth first, far-to-near, with source-index tie breaks. */
export function sortTerraParticleBillboardDepthsCpu(depths: readonly (number | null)[]): readonly number[] {
  if (!Array.isArray(depths) || depths.length > TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES) {
    throw new TerraParticleBillboardRendererError('depth list exceeds sorting hard limit');
  }
  return Object.freeze(depths.map((depth, particleIndex) => ({
    depth: depth === null ? null : finiteF32(depth, 'particle clip depth'), particleIndex,
  })).map(item => ({ ...item, depth: item.depth !== null && (item.depth < 0 || item.depth > 1) ? null : item.depth }))
    .sort((a, b) => {
      if ((a.depth === null) !== (b.depth === null)) return a.depth === null ? 1 : -1;
      if (a.depth !== null && b.depth !== null && a.depth !== b.depth) return b.depth - a.depth;
      return a.particleIndex - b.particleIndex;
    }).map(item => item.particleIndex));
}

function writeSortParams(
  destination: Uint8Array<ArrayBuffer>,
  byteOffset: number,
  workCount: number,
  emitterCount: number,
  k: number,
  j: number,
): void {
  const view = new DataView(destination.buffer, destination.byteOffset + byteOffset, SORT_PARAM_BYTES);
  view.setUint32(0, workCount, true);
  view.setUint32(4, emitterCount, true);
  view.setUint32(8, k, true);
  view.setUint32(12, j, true);
}

function writeEmitterSortMetadata(
  destination: Uint8Array<ArrayBuffer>,
  slot: number,
  particleOffset: number,
  capacity: number,
  sortCount: number,
  itemOffset: number,
  worldMatrix: readonly number[],
  viewProjection: ArrayLike<number>,
): void {
  const byteOffset = slot * SORT_EMITTER_META_BYTES;
  const view = new DataView(destination.buffer, destination.byteOffset + byteOffset, SORT_EMITTER_META_BYTES);
  view.setUint32(0, particleOffset, true);
  view.setUint32(4, capacity, true);
  view.setUint32(8, sortCount, true);
  view.setUint32(12, itemOffset, true);
  for (let index = 0; index < 16; index += 1) {
    view.setFloat32(16 + index * 4, finiteF32(worldMatrix[index]!, 'emitter world matrix'), true);
    view.setFloat32(80 + index * 4, finiteF32(viewProjection[index]!, 'viewProjection'), true);
  }
}

class TerraParticleBillboardRendererImpl implements TerraParticleBillboardRenderer {
  private bound: readonly BoundEmitter[] = Object.freeze([]);
  private disposed = false;
  private disposal: Promise<void> | undefined;
  private lastError: string | undefined;
  private busy = false;
  private binding = false;
  private bindOperation: Promise<boolean> | undefined;
  private readonly loss: LossState;
  private readonly scratch: Uint8Array<ArrayBuffer>;
  private privateBuffers: GPUBuffer[] = [];
  private activeSortingBytes = 0;
  private sortResources: SceneSortResources | undefined;
  private softDepthView: GPUTextureView | undefined;
  private softDepthBindGroup: GPUBindGroup | undefined;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelineAlpha: GPURenderPipeline,
    private readonly pipelineAdditive: GPURenderPipeline,
    private readonly pipelineAlphaSoft: GPURenderPipeline | undefined,
    private readonly pipelineAdditiveSoft: GPURenderPipeline | undefined,
    private readonly bindGroupLayout: GPUBindGroupLayout,
    private readonly softDepthBindGroupLayout: GPUBindGroupLayout | undefined,
    private readonly sortBindGroupLayout: GPUBindGroupLayout | undefined,
    private readonly sortPipelineKeys: GPUComputePipeline | undefined,
    private readonly sortPipelineStage: GPUComputePipeline | undefined,
    private readonly uniformBuffer: GPUBuffer,
    private readonly fallbackSortBuffer: GPUBuffer,
    private readonly colorFormat: GPUTextureFormat,
    private readonly depthFormat: GPUTextureFormat,
    readonly maxEmitters: number,
    readonly maxParticles: number,
    private readonly maxRadius: number,
    private readonly uniformStride: number,
    readonly depthSortAlpha: boolean,
    readonly softDepthFade: boolean,
    private readonly maxSortingBytes: number,
    private readonly sortParamStride: number,
    loss: LossState,
  ) {
    this.loss = loss;
    this.scratch = new Uint8Array(new ArrayBuffer(this.uniformStride * this.maxEmitters));
  }

  get sortingBytes(): number { return this.activeSortingBytes; }

  get status(): 'ready' | 'device-lost' | 'disposed' {
    if (this.disposed) return 'disposed';
    return isDeviceLost(this.loss) ? 'device-lost' : 'ready';
  }
  get reason(): string | undefined {
    return this.status === 'device-lost' ? 'GPU device was lost' : this.lastError;
  }

  async bindScene(bindings: readonly TerraGltfParticleEmitterBinding[]): Promise<boolean> {
    if (this.status !== 'ready') return false;
    if (this.binding) { this.lastError = 'a scene bind is already in progress'; return false; }
    this.binding = true;
    const operation = this.bindSceneUnlocked(bindings);
    this.bindOperation = operation;
    try { return await operation; }
    finally {
      if (this.bindOperation === operation) this.bindOperation = undefined;
      this.binding = false;
    }
  }

  async bindSoftDepthView(view: GPUTextureView): Promise<boolean> {
    if (this.status !== 'ready') return false;
    if (!this.softDepthFade || !this.softDepthBindGroupLayout) {
      this.lastError = 'soft depth fade was not enabled when creating the renderer';
      return false;
    }
    if (this.binding || this.busy) { this.lastError = 'renderer is busy binding or rendering'; return false; }
    this.binding = true;
    const operation = this.bindSoftDepthViewUnlocked(view);
    this.bindOperation = operation;
    try { return await operation; }
    finally {
      if (this.bindOperation === operation) this.bindOperation = undefined;
      this.binding = false;
    }
  }

  private async bindSoftDepthViewUnlocked(view: GPUTextureView): Promise<boolean> {
    const popErrors: Promise<GPUError | null>[] = [];
    const popFailures: unknown[] = [];
    let validationOpen = false;
    let oomOpen = false;
    const pop = (): void => {
      if (validationOpen) { validationOpen = false; try { popErrors.push(this.device.popErrorScope()); } catch (error) { popFailures.push(error); } }
      if (oomOpen) { oomOpen = false; try { popErrors.push(this.device.popErrorScope()); } catch (error) { popFailures.push(error); } }
    };
    try {
      if (!view || typeof view !== 'object') throw new TerraParticleBillboardRendererError('a sampleable soft depth view is required');
      this.device.pushErrorScope('out-of-memory');
      oomOpen = true;
      this.device.pushErrorScope('validation');
      validationOpen = true;
      const candidate = this.device.createBindGroup({
        label: 'Terra particle soft depth input',
        layout: this.softDepthBindGroupLayout!,
        entries: [{ binding: 0, resource: view }],
      });
      pop();
      const settled = await Promise.allSettled(popErrors);
      if (this.status !== 'ready') throw new TerraParticleBillboardRendererError('GPU device was lost while binding soft depth');
      if (popFailures.length) throw popFailures[0];
      const rejected = settled.find(result => result.status === 'rejected');
      if (rejected?.status === 'rejected') throw rejected.reason;
      const gpuError = settled.find(result => result.status === 'fulfilled' && result.value);
      if (gpuError?.status === 'fulfilled' && gpuError.value) throw new TerraParticleBillboardRendererError(gpuError.value.message);
      try { await this.device.queue.onSubmittedWorkDone(); } catch (error) { if (this.status === 'ready') throw error; }
      if (this.status !== 'ready') throw new TerraParticleBillboardRendererError('GPU device was lost before publishing soft depth');
      this.softDepthView = view;
      this.softDepthBindGroup = candidate;
      this.lastError = undefined;
      return true;
    } catch (error) {
      pop();
      await Promise.allSettled(popErrors);
      this.lastError = error instanceof Error ? error.message : String(error);
      return false;
    }
  }

  async clearSoftDepthView(): Promise<void> {
    if (this.binding || this.busy) throw new TerraParticleBillboardRendererError('renderer is busy binding or rendering');
    this.binding = true;
    try {
      try { await this.device.queue.onSubmittedWorkDone(); } catch { /* caller may be clearing after loss */ }
      this.softDepthView = undefined;
      this.softDepthBindGroup = undefined;
    } finally {
      this.binding = false;
    }
  }

  private async bindSceneUnlocked(bindings: readonly TerraGltfParticleEmitterBinding[]): Promise<boolean> {
    if (this.status !== 'ready') return false;
    try {
      if (!Array.isArray(bindings)) throw new TerraParticleBillboardRendererError('scene bindings must be an array');
      if (bindings.length > this.maxEmitters) throw new TerraParticleBillboardRendererError('scene exceeds renderer emitter cap; refusing truncation');
      let totalParticles = 0;
      const seen = new Set<number>();
      for (const binding of bindings) {
        if (!Number.isSafeInteger(binding.nodeIndex) || binding.nodeIndex < 0 || seen.has(binding.nodeIndex)) {
          throw new TerraParticleBillboardRendererError('scene node indices must be unique non-negative integers');
        }
        seen.add(binding.nodeIndex);
        if (!Number.isSafeInteger(binding.capacity) || binding.capacity < 1 ||
            !Number.isSafeInteger(binding.batchCapacity) || binding.batchCapacity < 1 ||
            binding.batchCapacity > binding.capacity) {
          throw new TerraParticleBillboardRendererError(`invalid capacity for emitter node ${binding.nodeIndex}`);
        }
        totalParticles += binding.capacity;
        if (totalParticles > this.maxParticles) throw new TerraParticleBillboardRendererError('scene exceeds renderer particle cap; refusing truncation');
        const requiredBytes = binding.capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE;
        const requiredUsage = GPU_BUFFER_USAGE_STORAGE | (this.depthSortAlpha ? GPU_BUFFER_USAGE_COPY_SRC : 0);
        if (!Number.isSafeInteger(requiredBytes) || requiredBytes > this.device.limits.maxStorageBufferBindingSize ||
            binding.stateBuffer.size < requiredBytes || (binding.stateBuffer.usage & requiredUsage) !== requiredUsage) {
          throw new TerraParticleBillboardRendererError(`invalid borrowed particle state buffer for node ${binding.nodeIndex}`);
        }
      }
      const plan = this.depthSortAlpha ? planTerraParticleBillboardSort(bindings.map(binding => binding.capacity), this.sortParamStride) : undefined;
      const candidateSortingBytes = plan?.totalScratchBytes ?? 0;
      if (this.sortingBytes + candidateSortingBytes > this.maxSortingBytes) {
        throw new TerraParticleBillboardRendererError('scene exceeds renderer GPU sorting byte cap; refusing truncation');
      }
      if (plan && (
        plan.particleSnapshotBytes > this.device.limits.maxStorageBufferBindingSize ||
        plan.sortItemBytes > this.device.limits.maxStorageBufferBindingSize ||
        plan.emitterMetadataBytes > this.device.limits.maxStorageBufferBindingSize ||
        plan.particleSnapshotBytes > this.device.limits.maxBufferSize ||
        plan.sortItemBytes > this.device.limits.maxBufferSize ||
        plan.emitterMetadataBytes > this.device.limits.maxBufferSize ||
        plan.dispatchParameterBytes > this.device.limits.maxBufferSize
      )) throw new TerraParticleBillboardRendererError('shared sort scratch exceeds device storage limits');

      const candidate: BoundEmitter[] = [];
      const candidateOwned: GPUBuffer[] = [];
      let candidateSortResources: SceneSortResources | undefined;
      const popFailures: unknown[] = [];
      let validationScopeOpen = false;
      let oomScopeOpen = false;
      const popErrors: Promise<GPUError | null>[] = [];
      const pop = (): void => {
        if (validationScopeOpen) {
          validationScopeOpen = false;
          try { popErrors.push(this.device.popErrorScope()); } catch (error) { popFailures.push(error); }
        }
        if (oomScopeOpen) {
          oomScopeOpen = false;
          try { popErrors.push(this.device.popErrorScope()); } catch (error) { popFailures.push(error); }
        }
      };
      try {
        this.device.pushErrorScope('out-of-memory');
        oomScopeOpen = true;
        this.device.pushErrorScope('validation');
        validationScopeOpen = true;
        if (plan && bindings.length > 0) {
          const particleBuffer = this.device.createBuffer({
            label: 'particle billboard shared particle snapshot',
            size: plan.particleSnapshotBytes,
            usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
          });
          candidateOwned.push(particleBuffer);
          const sortBuffer = this.device.createBuffer({
            label: 'particle billboard shared sort item ranges',
            size: plan.sortItemBytes,
            usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC,
          });
          candidateOwned.push(sortBuffer);
          const emitterMetaBuffer = this.device.createBuffer({
            label: 'particle billboard shared emitter sort metadata',
            size: plan.emitterMetadataBytes,
            usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
          });
          candidateOwned.push(emitterMetaBuffer);
          const sortParamsBuffer = this.device.createBuffer({
            label: 'particle billboard shared dispatch parameters',
            size: plan.dispatchParameterBytes,
            usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
          });
          candidateOwned.push(sortParamsBuffer);
          const paramsScratch = new Uint8Array(new ArrayBuffer(plan.dispatchParameterBytes));
          writeSortParams(paramsScratch, 0, plan.maxSortCount, bindings.length, 0, 0);
          plan.stages.forEach((stage, index) => writeSortParams(
            paramsScratch, (index + 1) * this.sortParamStride,
            plan.maxSortCount, bindings.length, stage.k, stage.j,
          ));
          const computeBindGroup = this.device.createBindGroup({
            label: 'particle billboard shared batch sort binding',
            layout: this.sortBindGroupLayout!,
            entries: [
              { binding: 0, resource: { buffer: particleBuffer, offset: 0, size: plan.particleSnapshotBytes } },
              { binding: 1, resource: { buffer: sortBuffer, offset: 0, size: plan.sortItemBytes } },
              { binding: 2, resource: { buffer: emitterMetaBuffer, offset: 0, size: plan.emitterMetadataBytes } },
              { binding: 3, resource: { buffer: sortParamsBuffer, offset: 0, size: SORT_PARAM_BYTES } },
            ],
          });
          candidateSortResources = {
            computeBindGroup, particleBuffer, sortBuffer, emitterMetaBuffer, sortParamsBuffer,
            maxSortCount: plan.maxSortCount, stageCount: plan.stages.length,
            paramsScratch, metadataScratch: new Uint8Array(new ArrayBuffer(plan.emitterMetadataBytes)),
          };
        }
        const sharedSortBuffer = candidateSortResources?.sortBuffer ?? this.fallbackSortBuffer;
        for (let index = 0; index < bindings.length; index += 1) {
          const binding = bindings[index]!;
          const requiredBytes = binding.capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE;
          const planned = plan?.emitters[index];
          const itemBytes = plan?.sortItemBytes ?? TERRA_PARTICLE_BILLBOARD_SORT_ITEM_BYTES;
          const bindGroup = this.device.createBindGroup({
            label: `terra particle billboard node ${binding.nodeIndex}`,
            layout: this.bindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: binding.stateBuffer, offset: 0, size: requiredBytes } },
              { binding: 1, resource: { buffer: this.uniformBuffer, offset: 0, size: TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES } },
              { binding: 2, resource: { buffer: sharedSortBuffer, offset: 0, size: itemBytes } },
            ],
          });
          candidate.push(Object.freeze({
            nodeIndex: binding.nodeIndex, capacity: binding.capacity, stateBuffer: binding.stateBuffer, bindGroup,
            sortOffset: planned?.itemOffset ?? 0, particleOffset: planned?.particleOffset ?? 0,
            slot: index, sortCount: planned?.sortCount ?? 0,
          }));
        }
        pop();
        const settled = await Promise.allSettled(popErrors);
        if (this.status !== 'ready') throw new TerraParticleBillboardRendererError('GPU device was lost while binding particle scene');
        if (popFailures.length) throw popFailures[0];
        const failure = settled.find(result => result.status === 'rejected');
        if (failure?.status === 'rejected') throw failure.reason;
        const gpuScopeError = settled.find(result => result.status === 'fulfilled' && result.value);
        if (gpuScopeError?.status === 'fulfilled' && gpuScopeError.value) throw new TerraParticleBillboardRendererError(gpuScopeError.value.message);
        const oldPrivate = this.privateBuffers;
        try { await this.device.queue.onSubmittedWorkDone(); } catch (error) {
          if (this.status === 'ready') throw error;
        }
        if (this.status !== 'ready') throw new TerraParticleBillboardRendererError('GPU device was lost before publishing particle scene bindings');
        this.privateBuffers = candidateOwned;
        this.activeSortingBytes = candidateSortingBytes;
        this.sortResources = candidateSortResources;
        this.bound = Object.freeze(candidate);
        for (const buffer of oldPrivate) { try { buffer.destroy(); } catch { /* cleanup continues */ } }
        this.lastError = undefined;
        return true;
      } catch (error) {
        pop();
        await Promise.allSettled(popErrors);
        for (const buffer of candidateOwned) { try { buffer.destroy(); } catch { /* cleanup continues */ } }
        this.lastError = error instanceof Error ? error.message : String(error);
        return false;
      }
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : String(error);
      return false;
    }
  }

  render(
    frame: TerraGltfParticleEmitterSceneFrame,
    colorView: GPUTextureView,
    depthView: GPUTextureView,
    camera: TerraParticleBillboardCamera,
    appearances: ReadonlyMap<number, TerraParticleBillboardAppearance> = new Map(),
    timestampCapture?: TerraParticleBillboardTimestampCapture,
  ): TerraParticleBillboardRenderResult {
    if (this.status !== 'ready') return this.fallback(this.reason ?? 'particle billboard renderer unavailable');
    if (this.binding) return this.fallback('scene binding is in progress');
    if (this.busy) return this.fallback('one render call at a time is allowed');
    if (!frame || frame.mode !== 'particle-emitters' || frame.status !== 'ready') {
      return this.fallback(frame?.reason ?? 'particle scene frame is not renderable');
    }
    try {
      validateCamera(camera);
      if (!appearances || typeof appearances.get !== 'function') throw new TerraParticleBillboardRendererError('appearances must be a ReadonlyMap');
      if (timestampCapture !== undefined) {
        const offset = timestampCapture.byteOffset ?? 0;
        if (!this.device.features.has('timestamp-query') || !timestampCapture.querySet || !timestampCapture.resolveBuffer ||
            !Number.isSafeInteger(offset) || offset < 0 || offset % 8 !== 0 || timestampCapture.resolveBuffer.size < offset + 32 ||
            (timestampCapture.resolveBuffer.usage & (GPU_BUFFER_USAGE_QUERY_RESOLVE | GPU_BUFFER_USAGE_COPY_SRC)) !== (GPU_BUFFER_USAGE_QUERY_RESOLVE | GPU_BUFFER_USAGE_COPY_SRC)) {
          throw new TerraParticleBillboardRendererError('timestamp capture requires enabled timestamp-query and a 32-byte aligned QUERY_RESOLVE|COPY_SRC buffer');
        }
      }
      if (frame.emitters.length > this.maxEmitters) throw new TerraParticleBillboardRendererError('frame exceeds renderer emitter cap');
      if (frame.emitters.length !== this.bound.length) throw new TerraParticleBillboardRendererError('frame does not match the bound scene');
      const byNode = new Map(this.bound.map(item => [item.nodeIndex, item]));
      const resolved = frame.emitters.map((emitter, index) => {
        const bound = byNode.get(emitter.nodeIndex);
        if (!bound || bound.capacity !== emitter.capacity || bound.stateBuffer !== emitter.stateBuffer) {
          throw new TerraParticleBillboardRendererError('stale frame binding; bind the current runtime scene first');
        }
        let appearance = appearances.get(emitter.nodeIndex) ?? DEFAULT_APPEARANCE;
        appearance = validateAppearance(appearance, this.maxRadius, this.softDepthFade);
        for (let component = 0; component < 16; component += 1) {
          finiteF32(emitter.worldMatrix[component]!, `emitter ${emitter.nodeIndex} matrix`);
        }
        const sorted = this.depthSortAlpha && appearance.blendMode === 'alpha';
        makeUniformBytes(this.scratch, index * this.uniformStride, camera, emitter.worldMatrix, appearance, sorted, bound.sortOffset);
        return { emitter, bound, appearance, sorted };
      });
      let instanceTotal = 0;
      for (const item of resolved) {
        instanceTotal += item.emitter.capacity;
        if (instanceTotal > this.maxParticles) throw new TerraParticleBillboardRendererError('frame exceeds renderer particle cap');
      }
      if (resolved.length === 0) {
        this.lastError = undefined;
        return { mode: 'rendered', drawCalls: 0, particleInstances: 0 };
      }
      const hasSoftParticles = resolved.some(item => item.appearance.softDepthFadeRange !== undefined);
      if (hasSoftParticles && (!this.softDepthView || this.softDepthView !== depthView || !this.softDepthBindGroup || colorView === depthView)) {
        throw new TerraParticleBillboardRendererError('soft particles require the exact bound depth view, read-only depth attachment, and a distinct color view');
      }
      this.busy = true;
      try {
        this.device.queue.writeBuffer(this.uniformBuffer, 0, this.scratch);
        const sortedItems = resolved.filter(item => item.sorted);
        const maxActiveSortCount = sortedItems.reduce((max, item) => Math.max(max, item.bound.sortCount), 0);
        const activeSortStages = makeSortStages(maxActiveSortCount);
        const sortResources = this.sortResources;
        if (sortedItems.length > 0 && !sortResources) throw new TerraParticleBillboardRendererError('shared sort resources are unavailable');
        if (timestampCapture && sortedItems.length === 0) throw new TerraParticleBillboardRendererError('timestamp capture requires at least one sorted alpha emitter');
        if (sortResources) {
          this.device.queue.writeBuffer(sortResources.sortParamsBuffer, 0, sortResources.paramsScratch);
          sortResources.metadataScratch.fill(0);
          for (const item of resolved) writeEmitterSortMetadata(
            sortResources.metadataScratch,
            item.bound.slot,
            item.bound.particleOffset,
            item.bound.capacity,
            item.sorted ? item.bound.sortCount : 0,
            item.bound.sortOffset,
            item.emitter.worldMatrix,
            camera.viewProjection,
          );
          this.device.queue.writeBuffer(sortResources.emitterMetaBuffer, 0, sortResources.metadataScratch);
        }
        const encoder = this.device.createCommandEncoder({ label: 'terra particle billboard frame' });
        if (sortResources && sortedItems.length > 0) {
          for (const item of sortedItems) {
            encoder.copyBufferToBuffer(
              item.bound.stateBuffer, 0,
              sortResources.particleBuffer, item.bound.particleOffset * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
              item.bound.capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
            );
          }
          const sortedPassCount = activeSortStages.length + 1;
          let sortPassOrdinal = 0;
          const keyTimestampWrites = timestampCapture ? {
            querySet: timestampCapture.querySet,
            beginningOfPassWriteIndex: 0,
            ...(sortedPassCount === 1 ? { endOfPassWriteIndex: 1 } : {}),
          } : undefined;
          const keyPass = encoder.beginComputePass({
            label: 'particle batched depth keys',
            ...(keyTimestampWrites ? { timestampWrites: keyTimestampWrites } : {}),
          });
          sortPassOrdinal += 1;
          keyPass.setPipeline(this.sortPipelineKeys!);
          keyPass.setBindGroup(0, sortResources.computeBindGroup, [0]);
          keyPass.dispatchWorkgroups(Math.ceil(maxActiveSortCount / 64), resolved.length);
          keyPass.end();
          activeSortStages.forEach((stage, stageIndex) => {
            const stageTimestampWrites = timestampCapture ? {
              querySet: timestampCapture.querySet,
              ...(sortPassOrdinal === sortedPassCount - 1 ? { endOfPassWriteIndex: 1 } : {}),
            } : undefined;
            const sortPass = encoder.beginComputePass({
              label: `particle batched bitonic stage k${stage.k} j${stage.j}`,
              ...(stageTimestampWrites ? { timestampWrites: stageTimestampWrites } : {}),
            });
            sortPassOrdinal += 1;
            sortPass.setPipeline(this.sortPipelineStage!);
            sortPass.setBindGroup(0, sortResources.computeBindGroup, [(stageIndex + 1) * this.sortParamStride]);
            sortPass.dispatchWorkgroups(Math.ceil(maxActiveSortCount / 64), resolved.length);
            sortPass.end();
          });
        }
        const pass = encoder.beginRenderPass({
          label: 'terra particle billboards',
          colorAttachments: [{ view: colorView, loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: hasSoftParticles
            ? { view: depthView, depthReadOnly: true }
            : { view: depthView, depthLoadOp: 'load', depthStoreOp: 'store' },
          ...(timestampCapture ? { timestampWrites: {
            querySet: timestampCapture.querySet,
            beginningOfPassWriteIndex: 2,
            endOfPassWriteIndex: 3,
          } } : {}),
        });
        pass.setViewport(0, 0, camera.width, camera.height, 0, 1);
        for (let index = 0; index < resolved.length; index += 1) {
          const item = resolved[index]!;
          const soft = item.appearance.softDepthFadeRange !== undefined;
          const additive = item.appearance.blendMode === 'additive';
          pass.setPipeline(soft
            ? (additive ? this.pipelineAdditiveSoft! : this.pipelineAlphaSoft!)
            : (additive ? this.pipelineAdditive : this.pipelineAlpha));
          pass.setBindGroup(0, item.bound.bindGroup, [index * this.uniformStride]);
          if (soft) pass.setBindGroup(1, this.softDepthBindGroup!);
          pass.draw(6, item.emitter.capacity, 0, 0);
        }
        pass.end();
        if (timestampCapture) {
          encoder.resolveQuerySet(timestampCapture.querySet, 0, 4, timestampCapture.resolveBuffer, timestampCapture.byteOffset ?? 0);
        }
        this.device.queue.submit([encoder.finish()]);
        this.lastError = undefined;
        return {
          mode: 'rendered',
          drawCalls: resolved.length,
          particleInstances: instanceTotal,
        };
      } catch (error) {
        this.lastError = error instanceof Error ? error.message : String(error);
        return this.fallback(this.lastError);
      } finally {
        this.busy = false;
      }
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : String(error);
      return this.fallback(this.lastError);
    }
  }

  getSortedItemsBufferForDiagnostics(nodeIndex: number): GPUBuffer | undefined {
    return this.sortResources && this.bound.some(item => item.nodeIndex === nodeIndex)
      ? this.sortResources.sortBuffer : undefined;
  }

  async dispose(): Promise<void> {
    if (this.disposal) return this.disposal;
    this.disposed = true;
    this.bound = Object.freeze([]);
    this.disposal = (async() => {
      try { await this.bindOperation; } catch { /* candidate bind cleanup continues */ }
      try { await this.device.queue.onSubmittedWorkDone(); } catch { /* cleanup after loss */ }
      this.uniformBuffer.destroy();
      this.fallbackSortBuffer.destroy();
      for (const buffer of this.privateBuffers) { try { buffer.destroy(); } catch { /* cleanup continues */ } }
      this.privateBuffers = [];
      this.activeSortingBytes = 0;
      this.sortResources = undefined;
      this.softDepthView = undefined;
      this.softDepthBindGroup = undefined;
    })();
    return this.disposal;
  }

  private fallback(reason: string): TerraParticleBillboardRenderResult {
    this.lastError = reason;
    return Object.freeze({ mode: 'fallback', reason, drawCalls: 0, particleInstances: 0 });
  }
}

function blendState(mode: TerraParticleBillboardBlendMode): GPUBlendState {
  return mode === 'alpha'
    ? {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    }
    : {
      color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
}

function observeLoss(promise: Promise<GPUDeviceLostInfo>): LossState {
  const state: LossState = { lost: false };
  void promise.then(() => { state.lost = true; }, () => { state.lost = true; });
  return state;
}

function validateOptions(device: GPUDevice, options: TerraParticleBillboardRendererOptions): {
  maxEmitters: number; maxParticles: number; maxRadius: number; depthFormat: GPUTextureFormat; uniformStride: number;
  depthSortAlpha: boolean; softDepthFade: boolean; maxSortingBytes: number; sortParamStride: number;
} {
  const maxEmitters = options.maxEmitters ?? TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS;
  const maxParticles = options.maxParticles ?? TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES;
  const maxRadius = options.maxBillboardRadius ?? TERRA_PARTICLE_BILLBOARD_MAX_RADIUS;
  const depthFormat = options.depthFormat ?? 'depth24plus';
  const depthSortAlpha = options.depthSortAlpha ?? false;
  const softDepthFade = options.softDepthFade ?? false;
  const maxSortingBytes = options.maxSortingBytes ?? TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES;
  if (!Number.isSafeInteger(maxEmitters) || maxEmitters < 0 || maxEmitters > TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS) {
    throw new TerraParticleBillboardRendererError(`maxEmitters must be in [0,${TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS}]`);
  }
  if (!Number.isSafeInteger(maxParticles) || maxParticles < 0 || maxParticles > TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES) {
    throw new TerraParticleBillboardRendererError(`maxParticles must be in [0,${TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES}]`);
  }
  if (!Number.isFinite(maxRadius) || maxRadius <= 0 || maxRadius > TERRA_PARTICLE_BILLBOARD_MAX_RADIUS) {
    throw new TerraParticleBillboardRendererError(`maxBillboardRadius must be in (0,${TERRA_PARTICLE_BILLBOARD_MAX_RADIUS}]`);
  }
  if (typeof depthSortAlpha !== 'boolean') throw new TerraParticleBillboardRendererError('depthSortAlpha must be boolean');
  if (typeof softDepthFade !== 'boolean') throw new TerraParticleBillboardRendererError('softDepthFade must be boolean');
  if (softDepthFade && !['depth16unorm', 'depth24plus', 'depth32float'].includes(depthFormat)) {
    throw new TerraParticleBillboardRendererError('soft depth fade requires a sampleable depth16unorm, depth24plus or depth32float attachment');
  }
  if (!Number.isSafeInteger(maxSortingBytes) || maxSortingBytes < 0 || maxSortingBytes > TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES) {
    throw new TerraParticleBillboardRendererError(`maxSortingBytes must be in [0,${TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES}]`);
  }
  if (typeof options.colorFormat !== 'string' || !options.colorFormat) {
    throw new TerraParticleBillboardRendererError('colorFormat is required');
  }
  const uniformAlignment = device.limits.minUniformBufferOffsetAlignment || 256;
  const uniformStride = Math.ceil(TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES / uniformAlignment) * uniformAlignment;
  const sortParamStride = Math.ceil(SORT_PARAM_BYTES / uniformAlignment) * uniformAlignment;
  if (depthSortAlpha && (device.limits.maxStorageBuffersPerShaderStage < 3 || device.limits.maxComputeWorkgroupsPerDimension < 64)) {
    throw new TerraParticleBillboardRendererError('device limits do not support bounded particle depth sorting');
  }
  const uniformBytes = Math.max(1, maxEmitters) * uniformStride;
  if (uniformBytes > device.limits.maxBufferSize ||
      TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES > device.limits.maxUniformBufferBindingSize) {
    throw new TerraParticleBillboardRendererError('billboard uniform storage exceeds device limits');
  }
  return { maxEmitters, maxParticles, maxRadius, depthFormat, uniformStride, depthSortAlpha, softDepthFade, maxSortingBytes, sortParamStride };
}

export async function createTerraParticleBillboardRenderer(
  device: GPUDevice,
  options: TerraParticleBillboardRendererOptions,
): Promise<TerraParticleBillboardRenderer> {
  if (!device || !device.limits || !device.queue || !device.lost) {
    throw new TerraParticleBillboardRendererError('a live GPUDevice is required');
  }
  const caps = validateOptions(device, options);
  const loss = observeLoss(device.lost);
  if (isDeviceLost(loss)) throw new TerraParticleBillboardRendererError('GPU device is lost');
  const shader = device.createShaderModule({ label: 'Terra particle billboard WGSL', code: terraGpuShaderSource(device, SHADER) });
  const sortShader = caps.depthSortAlpha ? device.createShaderModule({ label: 'Terra particle depth sort WGSL', code: SORT_SHADER }) : undefined;
  const compilation = await shader.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');
  if (errors.length) {
    throw new TerraParticleBillboardRendererError('particle billboard WGSL compilation failed: ' + errors.map(message => message.message).join('; '));
  }
  if (sortShader) {
    const sortCompilation = await sortShader.getCompilationInfo();
    const sortErrors = sortCompilation.messages.filter(message => message.type === 'error');
    if (sortErrors.length) throw new TerraParticleBillboardRendererError('particle depth-sort WGSL compilation failed: ' + sortErrors.map(message => message.message).join('; '));
  }
  if (isDeviceLost(loss)) throw new TerraParticleBillboardRendererError('GPU device was lost during shader compilation');

  let uniformBuffer: GPUBuffer | undefined;
  let fallbackSortBuffer: GPUBuffer | undefined;
  let oomOpen = false;
  let validationOpen = false;
  const pops: Array<Promise<GPUError | null>> = [];
  const errorsDuringSetup: unknown[] = [];
  const popScopes = (): void => {
    if (validationOpen) {
      validationOpen = false;
      try { pops.push(device.popErrorScope()); } catch (error) { errorsDuringSetup.push(error); }
    }
    if (oomOpen) {
      oomOpen = false;
      try { pops.push(device.popErrorScope()); } catch (error) { errorsDuringSetup.push(error); }
    }
  };
  try {
    device.pushErrorScope('out-of-memory');
    oomOpen = true;
    device.pushErrorScope('validation');
    validationOpen = true;
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'Terra particle billboard resource layout',
      entries: [
        { binding: 0, visibility: GPU_SHADER_STAGE_VERTEX, buffer: { type: 'read-only-storage', minBindingSize: TERRA_PARTICLE_BILLBOARD_STATE_STRIDE } },
        { binding: 1, visibility: GPU_SHADER_STAGE_VERTEX | GPU_SHADER_STAGE_FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES } },
        { binding: 2, visibility: GPU_SHADER_STAGE_VERTEX, buffer: { type: 'read-only-storage', minBindingSize: TERRA_PARTICLE_BILLBOARD_SORT_ITEM_BYTES } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const vertex = { module: shader, entryPoint: 'vertexMain' };
    const depthStencil: GPUDepthStencilState = {
      format: caps.depthFormat,
      depthWriteEnabled: false,
      depthCompare: 'less',
    };
    const alphaPipeline = device.createRenderPipeline({
      label: 'Terra particle billboard alpha blend',
      layout: pipelineLayout,
      vertex,
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: options.colorFormat, blend: blendState('alpha') }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil,
    });
    const additivePipeline = device.createRenderPipeline({
      label: 'Terra particle billboard additive blend',
      layout: pipelineLayout,
      vertex,
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: options.colorFormat, blend: blendState('additive') }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil,
    });
    let softDepthBindGroupLayout: GPUBindGroupLayout | undefined;
    let alphaSoftPipeline: GPURenderPipeline | undefined;
    let additiveSoftPipeline: GPURenderPipeline | undefined;
    if (caps.softDepthFade) {
      softDepthBindGroupLayout = device.createBindGroupLayout({
        label: 'Terra particle read-only soft depth layout',
        entries: [{ binding: 0, visibility: GPU_SHADER_STAGE_FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false } }],
      });
      const softPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout, softDepthBindGroupLayout] });
      alphaSoftPipeline = device.createRenderPipeline({
        label: 'Terra particle soft alpha blend',
        layout: softPipelineLayout,
        vertex,
        fragment: { module: shader, entryPoint: 'softFragmentMain', targets: [{ format: options.colorFormat, blend: blendState('alpha') }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil,
      });
      additiveSoftPipeline = device.createRenderPipeline({
        label: 'Terra particle soft additive blend',
        layout: softPipelineLayout,
        vertex,
        fragment: { module: shader, entryPoint: 'softFragmentMain', targets: [{ format: options.colorFormat, blend: blendState('additive') }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil,
      });
    }
    let sortBindGroupLayout: GPUBindGroupLayout | undefined;
    let sortPipelineKeys: GPUComputePipeline | undefined;
    let sortPipelineStage: GPUComputePipeline | undefined;
    if (caps.depthSortAlpha) {
      if (!sortShader) throw new TerraParticleBillboardRendererError('depth sort shader was not compiled');
      sortBindGroupLayout = device.createBindGroupLayout({
        label: 'Terra particle sort compute layout',
        entries: [
          { binding: 0, visibility: GPU_SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: TERRA_PARTICLE_BILLBOARD_STATE_STRIDE } },
          { binding: 1, visibility: GPU_SHADER_STAGE_COMPUTE, buffer: { type: 'storage', minBindingSize: TERRA_PARTICLE_BILLBOARD_SORT_ITEM_BYTES } },
          { binding: 2, visibility: GPU_SHADER_STAGE_COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: SORT_EMITTER_META_BYTES } },
          { binding: 3, visibility: GPU_SHADER_STAGE_COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: SORT_PARAM_BYTES } },
        ],
      });
      const sortPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sortBindGroupLayout] });
      sortPipelineKeys = device.createComputePipeline({
        label: 'Terra particle depth key generation', layout: sortPipelineLayout,
        compute: { module: sortShader, entryPoint: 'makeDepthKeys' },
      });
      sortPipelineStage = device.createComputePipeline({
        label: 'Terra particle bitonic sort stage', layout: sortPipelineLayout,
        compute: { module: sortShader, entryPoint: 'bitonicStage' },
      });
    }
    uniformBuffer = device.createBuffer({
      label: 'Terra particle billboard dynamic uniforms',
      size: Math.max(1, caps.maxEmitters) * caps.uniformStride,
      usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
    });
    fallbackSortBuffer = device.createBuffer({ label: 'Terra particle unsorted index fallback', size: TERRA_PARTICLE_BILLBOARD_SORT_ITEM_BYTES, usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST });
    popScopes();
    const settled = await Promise.allSettled(pops);
    if (isDeviceLost(loss)) throw new TerraParticleBillboardRendererError('GPU device was lost during renderer setup');
    if (errorsDuringSetup.length) throw errorsDuringSetup[0];
    const failure = settled.find(result => result.status === 'rejected');
    if (failure?.status === 'rejected') throw failure.reason;
    const gpuError = settled.find(result => result.status === 'fulfilled' && result.value);
    if (gpuError?.status === 'fulfilled' && gpuError.value) throw new TerraParticleBillboardRendererError(gpuError.value.message);
    return new TerraParticleBillboardRendererImpl(
      device, alphaPipeline, additivePipeline, alphaSoftPipeline, additiveSoftPipeline, bindGroupLayout, softDepthBindGroupLayout,
      sortBindGroupLayout, sortPipelineKeys, sortPipelineStage,
      uniformBuffer, fallbackSortBuffer, options.colorFormat, caps.depthFormat, caps.maxEmitters, caps.maxParticles,
      caps.maxRadius, caps.uniformStride, caps.depthSortAlpha, caps.softDepthFade, caps.maxSortingBytes, caps.sortParamStride, loss,
    );
  } catch (error) {
    popScopes();
    await Promise.allSettled(pops);
    try { uniformBuffer?.destroy(); } catch { /* rollback continues */ }
    try { fallbackSortBuffer?.destroy(); } catch { /* rollback continues */ }
    throw error instanceof TerraParticleBillboardRendererError ? error :
      new TerraParticleBillboardRendererError(`billboard renderer setup failed: ${error instanceof Error ? error.message : String(error)}`);
  }
}

/** Test/inspection contract: runtime particle storage is 3 vec4s worth of 16-byte fields. */
export function terraParticleBillboardStateBytes(capacity: number): number {
  if (!Number.isSafeInteger(capacity) || capacity < 0 || capacity > TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES) {
    throw new TerraParticleBillboardRendererError('particle capacity is outside renderer hard limit');
  }
  return capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE;
}
