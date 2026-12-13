import { uploadImageBitmapWithMipmaps, type TerraTexture } from '../../materials/texture.ts';
import { createStaticRendererGpuLifetime } from '../../renderer/static/static-renderer-gpu-lifetime.ts';
import { prepareCrowdRig } from './gltf-crowd-rig.ts';
import { crowdPoseWgsl, crowdSkinWgsl } from './gltf-crowd-compute.ts';

export const TERRA_CROWD_PHASES = 12;
export const TERRA_CROWD_INSTANCE_FLOATS = 12;

const drawSource = /* wgsl */ `
struct Frame { clip: mat4x4f, origin: vec4f };
struct Deformed { position: vec4f, normal: vec4f };
struct Actor { pose: vec4f, motion: vec4f, color: vec4f };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> deformed: array<Deformed>;
@group(0) @binding(2) var<storage, read> actors: array<Actor>;
@group(0) @binding(3) var<uniform> shape: vec4u;
@group(0) @binding(4) var bitmap: texture_2d<f32>;
@group(0) @binding(5) var bitmapSampler: sampler;

struct Varyings {
    @builtin(position) position: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) team: vec4f,
    @location(3) height: f32,
};

fn turn(v: vec3f, yaw: f32) -> vec3f {
    let s = sin(yaw);
    let c = cos(yaw);
    return vec3f(c*v.x+s*v.z, v.y, -s*v.x+c*v.z);
}
fn lean(v: vec3f, pitch: f32) -> vec3f {
    let s = sin(pitch);
    let c = cos(pitch);
    return vec3f(v.x, c*v.y-s*v.z, s*v.y+c*v.z);
}

@vertex
fn vertex(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32, @location(0) uv: vec2f) -> Varyings {
    let actor = actors[k];
    let slot = u32(actor.motion.y) % shape.z;
    let a = deformed[slot * shape.x + i];
    let b = deformed[(slot + shape.z) * shape.x + i];
    let p = mix(a.position, b.position, actor.motion.z);
    let n = mix(a.normal.xyz, b.normal.xyz, actor.motion.z);
    let relative = actor.pose.xyz - frame.origin.xyz +
        turn(lean(p.xyz, actor.motion.w), actor.pose.w) * actor.motion.x;
    let clip = frame.clip * vec4f(relative, 1);
    let normal = turn(lean(n, actor.motion.w), actor.pose.w);
    return Varyings(select(clip, vec4f(0, 0, -2, 1), p.w <= 0.0), normal, uv, actor.color, p.y);
}

fn lighting(in: Varyings) -> vec3f {
    let normal = normalize(in.normal);
    let key = max(0.0, dot(normal, vec3f(-0.55, 0.73, 0.4)));
    let fill = max(0.0, dot(normal, vec3f(0.63, 0.32, -0.71)));
    let body = textureSample(bitmap, bitmapSampler, in.uv).rgb;
    let tint = mix(vec3f(1), in.team.rgb, 0.36);
    let meshLight = vec3f(0.31, 0.35, 0.40) + key * vec3f(1.32, 1.16, 0.91) + fill * vec3f(0.23, 0.36, 0.55);
    let rim = max(0.0, dot(normal, vec3f(0.66, 0.15, -0.73)));
    return body * tint * meshLight * mix(0.72, 1.0, clamp(in.height * 2.5, 0, 1)) +
        in.team.rgb * (rim * rim * 0.085 + in.team.a * 1.05);
}
@fragment fn fragmentLinear(in: Varyings) -> @location(0) vec4f {
    return vec4f(lighting(in), 1);
}
@fragment fn fragmentDisplay(in: Varyings) -> @location(0) vec4f {
    let c = clamp(lighting(in), vec3f(0), vec3f(1));
    return vec4f(select(1.055 * pow(c, vec3f(1.0/2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)), 1);
}

struct ShadowVaryings {
    @builtin(position) position: vec4f, @location(0) uv: vec2f, @location(1) impact: f32,
};
@vertex
fn shadowVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> ShadowVaryings {
    let corners = array<vec2f, 6>(vec2f(-1,-1), vec2f(1,-1), vec2f(-1,1), vec2f(-1,1), vec2f(1,-1), vec2f(1,1));
    let actor = actors[k];
    let uv = corners[i];
    let flash = actor.color.a;
    let expansion = 1.0 + 1.05 * flash;
    let footprint = turn(vec3f(uv.x * 0.49, 0, uv.y * 0.64), actor.pose.w) * actor.motion.x * expansion;
    let center = vec3f(actor.pose.x + 0.13, 0.056, actor.pose.z - 0.08) - frame.origin.xyz;
    return ShadowVaryings(frame.clip * vec4f(center + footprint, 1), uv, flash);
}
@fragment
fn shadowFragment(in: ShadowVaryings) -> @location(0) vec4f {
    let radius = dot(in.uv, in.uv);
    let alpha = 0.40 * (1.0 - smoothstep(0.06, 1.0, radius));
    let spark = in.impact * (1.0 - smoothstep(0.22, 0.96, radius));
    let color = mix(vec3f(0.018, 0.016, 0.015), vec3f(1.3, 0.66, 0.28), spark);
    return vec4f(color, max(alpha, spark * 0.68));
}
`;

export interface TerraCrowdAsset {
  readonly glb: ArrayBuffer;
  readonly distantIndices?: Uint32Array;
  readonly capacity: number;
  /** The locomotion and contact clips, respectively. */
  readonly clips?: readonly [string, string];
}

export interface TerraCrowdDraw {
  readonly stats: Readonly<{ instances: number; poseCount: number; skinVertices: number; meshDraws: number;
    shadowDraws: number; triangles: number }>;
  /**
   * Pack twelve floats per instance: XYZ, yaw, scale, phase slot, contact blend, pitch, linear RGB tint, flash.
   * Full-detail rows precede distant rows. Unused rows are ignored.
   */
  updateGroup(group: number, data: Float32Array<ArrayBuffer>, full: number, distant: number): void;
  setTime(seconds: number): void;
  encodeAnimation(encoder: GPUCommandEncoder, device: GPUDevice): void;
  draw(pass: GPURenderPassEncoder, frame: {
    readonly format: GPUTextureFormat;
    readonly clip: ArrayLike<number>;
    readonly origin?: readonly [number, number, number];
  }): void;
  dispose(): Promise<void>;
}

type PipelineResources = { geometry: GPURenderPipeline; shadow: GPURenderPipeline };
type RigResources = {
  readonly capacity: number;
  readonly vsCount: number;
  readonly nearCount: number;
  readonly farCount: number;
  readonly texture: TerraTexture;
  readonly compute: GPUBindGroup;
  readonly skin: GPUBindGroup;
  readonly instances: GPUBuffer;
  readonly deformed: GPUBuffer;
  readonly shape: GPUBuffer;
  readonly uv: GPUBuffer;
  readonly indices: GPUBuffer;
  readonly params: GPUBuffer;
  readonly bindings: Map<GPUTextureFormat, { geometry: GPUBindGroup; shadow: GPUBindGroup }>;
  full: number;
  distant: number;
};

/** GPU pose sampling, shared deformation and instanced drawing for textured glTF crowds. */
export async function createTerraGpuCrowd(device: GPUDevice, assets: readonly TerraCrowdAsset[]): Promise<TerraCrowdDraw> {
  if (!assets.length || assets.length > 8) throw new RangeError('Crowd requires one to eight model groups');
  const lifetime = createStaticRendererGpuLifetime(device);
  const buffers: GPUBuffer[] = [];
  const textures: TerraTexture[] = [];
  const groups: RigResources[] = [];
  let disposal: Promise<void> | undefined;
  const active = () => { if (disposal || lifetime.deviceLost) throw new Error('Crowd draw is unavailable'); };
  const allocate = (label: string, size: number, usage: GPUBufferUsageFlags) => {
    if (size > device.limits.maxBufferSize ||
      ((usage & GPUBufferUsage.STORAGE) !== 0 && size > device.limits.maxStorageBufferBindingSize)) {
      throw new RangeError('Crowd buffer exceeds the device limits: ' + label);
    }
    const buffer = device.createBuffer({ label, size: Math.max(4, size), usage });
    buffers.push(buffer);
    return buffer;
  };
  const upload = (label: string, bytes: Uint8Array<ArrayBuffer>, usage: GPUBufferUsageFlags) => {
    const buffer = allocate(label, bytes.byteLength, usage | GPUBufferUsage.COPY_DST);
    if (bytes.byteLength) device.queue.writeBuffer(buffer, 0, bytes);
    return buffer;
  };
  const view = (data: ArrayBufferView) => new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
  const bindBuffers = (pipeline: GPUComputePipeline | GPURenderPipeline, bindings: readonly GPUBuffer[]) =>
    device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const makeCompute = (label: string, code: string, entryPoint: string) => device.createComputePipelineAsync({
    label, layout: 'auto', compute: { module: device.createShaderModule({ label, code }), entryPoint },
  });

  try {
    const [posePipeline, skinPipeline] = await Promise.all([
      makeCompute('Terra crowd clip sampling and palette', crowdPoseWgsl, 'pose'),
      makeCompute('Terra crowd shared skinning', crowdSkinWgsl, 'skin'),
    ]);
    const drawModule = device.createShaderModule({ label: 'Terra crowd instancing', code: drawSource });
    const shaderErrors = (await drawModule.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (shaderErrors.length) throw new Error(shaderErrors.map(m => m.message).join('\n'));
    const frameBuffer = allocate('Crowd frame', 80, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const phases = TERRA_CROWD_PHASES * 2;
    for (const asset of assets) {
      if (!Number.isSafeInteger(asset.capacity) || asset.capacity < 1 || asset.capacity > 16384) {
        throw new RangeError('Invalid crowd instance capacity');
      }
      const rig = prepareCrowdRig(asset.glb, asset.clips ?? ['Run', 'Idle']);
      const { primitive } = rig;
      const count = primitive.vertexCount;
      const textureLink = primitive.material.textures.baseColor;
      if (!textureLink || textureLink.texCoord !== 0) throw new Error('Crowd models require a base color texture on TEXCOORD_0');
      const images = await rig.parsed.resolveTextureImages();
      let texture: TerraTexture;
      try {
        const image = images.textures[textureLink.index];
        if (!image) throw new Error('Crowd texture image is missing');
        texture = await uploadImageBitmapWithMipmaps(device, image.image,
          { colorSpace: 'srgb', sampler: { ...image.sampler.source, minFilter: 9987 } });
        textures.push(texture);
      } finally {
        images.dispose();
      }

      const source = new ArrayBuffer(count * 64);
      const floats = new Float32Array(source);
      const integers = new Uint32Array(source);
      for (let v = 0; v < count; v++) {
        const at = v * 16;
        floats.set(primitive.positions.subarray(v * 3, v * 3 + 3), at);
        floats[at + 3] = 1;
        floats.set(primitive.normals.subarray(v * 3, v * 3 + 3), at + 4);
        integers.set(primitive.jointIndices0.subarray(v * 4, v * 4 + 4), at + 8);
        floats.set(primitive.weights0.subarray(v * 4, v * 4 + 4), at + 12);
      }
      const distant = asset.distantIndices ?? primitive.indices;
      if (distant.length < 3 || distant.length % 3 || distant.some(index => index >= count)) {
        throw new RangeError('Invalid distant crowd topology');
      }
      const indexData = new Uint32Array(primitive.indices.length + distant.length);
      indexData.set(primitive.indices);
      indexData.set(distant, primitive.indices.length);
      const parameterData = new ArrayBuffer(48);
      new Uint32Array(parameterData).set([rig.nodeCount, rig.joints.length, rig.maxDepth, TERRA_CROWD_PHASES]);
      new Float32Array(parameterData).set(rig.ranges, 8);
      const params = upload('Crowd clip playback', new Uint8Array(parameterData), GPUBufferUsage.UNIFORM);
      const shape = upload('Crowd mesh dimensions', view(new Uint32Array([count, rig.joints.length, TERRA_CROWD_PHASES, 0])),
        GPUBufferUsage.UNIFORM);
      const palette = allocate('Crowd joint palettes', phases * rig.joints.length * 64, GPUBufferUsage.STORAGE);
      const validity = allocate('Crowd pose validity', phases * 4, GPUBufferUsage.STORAGE);
      const deformed = allocate('Crowd skinned vertices', phases * count * 32, GPUBufferUsage.STORAGE);
      const rigInputs = [rig.nodes, rig.channels, rig.tracks, rig.keys, rig.binds, rig.joints]
        .map((data, i) => upload('Crowd rig data ' + i, view(data), GPUBufferUsage.STORAGE));
      const compute = bindBuffers(posePipeline, [...rigInputs, palette, validity, params]);
      const skin = bindBuffers(skinPipeline,
        [upload('Crowd mesh influences', new Uint8Array(source), GPUBufferUsage.STORAGE), palette, validity, deformed, shape]);
      const instances = allocate('Crowd instances', asset.capacity * TERRA_CROWD_INSTANCE_FLOATS * 4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      groups.push({ capacity: asset.capacity, vsCount: count, nearCount: primitive.indices.length, farCount: distant.length,
        texture, compute, skin, deformed, shape, params, instances, full: 0, distant: 0, bindings: new Map(),
        uv: upload('Crowd texture coordinates', view(primitive.texcoords0!), GPUBufferUsage.VERTEX),
        indices: upload('Crowd mesh LOD indices', view(indexData), GPUBufferUsage.INDEX) });
    }

    const pipelines = new Map<GPUTextureFormat, PipelineResources>();
    const colorFrame = new Float32Array(20);
    const time = new Float32Array(1);
    function getPipelines(format: GPUTextureFormat) {
      let pair = pipelines.get(format);
      if (pair) return pair;
      const linear = format === 'rgba16float' || format.endsWith('-srgb');
      pair = {
        geometry: device.createRenderPipeline({ label: 'Terra crowd color batches', layout: 'auto',
          vertex: { module: drawModule, entryPoint: 'vertex', buffers: [{ arrayStride: 8,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }] },
          fragment: { module: drawModule, entryPoint: linear ? 'fragmentLinear' : 'fragmentDisplay', targets: [{ format }] },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } }),
        shadow: device.createRenderPipeline({ label: 'Terra crowd contact shadows', layout: 'auto',
          vertex: { module: drawModule, entryPoint: 'shadowVertex' },
          fragment: { module: drawModule, entryPoint: 'shadowFragment', targets: [{ format, blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
          } }] },
          primitive: { topology: 'triangle-list' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' } }),
      };
      pipelines.set(format, pair);
      return pair;
    }

    return {
      get stats() {
        const counters = { instances: 0, poseCount: 0, skinVertices: 0, meshDraws: 0, shadowDraws: 0, triangles: 0 };
        for (const group of groups) {
          if (!group.full && !group.distant) continue;
          counters.instances += group.full + group.distant;
          counters.poseCount += phases;
          counters.skinVertices += phases * group.vsCount;
          counters.meshDraws += Number(group.full > 0) + Number(group.distant > 0);
          counters.shadowDraws++;
          counters.triangles += (group.full * group.nearCount + group.distant * group.farCount) / 3;
        }
        return counters;
      },
      updateGroup(index, data, full, distant) {
        active();
        const group = groups[index];
        const used = full + distant;
        if (!group || !Number.isSafeInteger(full) || full < 0 || !Number.isSafeInteger(distant) || distant < 0 ||
          used > group.capacity || data.length < used * TERRA_CROWD_INSTANCE_FLOATS) {
          throw new RangeError('Crowd instances exceed the group capacity or data length');
        }
        if (used) device.queue.writeBuffer(group.instances, 0, data, 0, used * TERRA_CROWD_INSTANCE_FLOATS);
        group.full = full;
        group.distant = distant;
      },
      setTime(seconds) {
        if (!Number.isFinite(Math.fround(seconds)) || seconds < 0) throw new RangeError('Invalid crowd clock');
        time[0] = seconds;
      },
      encodeAnimation(encoder, frameDevice) {
        active();
        if (frameDevice !== device) throw new Error('Crowd draw must use the renderer device');
        if (groups.every(group => !group.full && !group.distant)) return;
        // Record every group outside the color pass. Both compute stages are ordered before the instanced draw.
        const pass = encoder.beginComputePass({ label: 'Terra crowd pose and skinning' });
        for (const group of groups) {
          if (!group.full && !group.distant) continue;
          device.queue.writeBuffer(group.params, 16, time);
          pass.setPipeline(posePipeline);
          pass.setBindGroup(0, group.compute);
          pass.dispatchWorkgroups(phases);
          pass.setPipeline(skinPipeline);
          pass.setBindGroup(0, group.skin);
          pass.dispatchWorkgroups(Math.ceil(group.vsCount / 64), phases);
        }
        pass.end();
      },
      draw(pass, frame) {
        active();
        if (groups.every(group => !group.full && !group.distant)) return;
        const { format } = frame;
        const pair = getPipelines(format);
        colorFrame.set(frame.clip);
        colorFrame.set(frame.origin ?? [0, 0, 0], 16);
        device.queue.writeBuffer(frameBuffer, 0, colorFrame);
        for (const group of groups) {
          if (!group.full && !group.distant) continue;
          let bound = group.bindings.get(format);
          if (!bound) {
            bound = {
              geometry: device.createBindGroup({ layout: pair.geometry.getBindGroupLayout(0), entries: [
                ...[frameBuffer, group.deformed, group.instances, group.shape].map((buffer, binding) =>
                  ({ binding, resource: { buffer } })),
                { binding: 4, resource: group.texture.view }, { binding: 5, resource: group.texture.sampler },
              ] }),
              shadow: device.createBindGroup({ layout: pair.shadow.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: frameBuffer } }, { binding: 2, resource: { buffer: group.instances } },
              ] }),
            };
            group.bindings.set(format, bound);
          }
          pass.setPipeline(pair.shadow);
          pass.setBindGroup(0, bound.shadow);
          pass.draw(6, group.full + group.distant);
        }
        for (const group of groups) {
          if (!group.full && !group.distant) continue;
          pass.setPipeline(pair.geometry);
          pass.setBindGroup(0, group.bindings.get(format)!.geometry);
          pass.setVertexBuffer(0, group.uv);
          pass.setIndexBuffer(group.indices, 'uint32');
          if (group.full) pass.drawIndexed(group.nearCount, group.full, 0, 0, 0);
          if (group.distant) pass.drawIndexed(group.farCount, group.distant, group.nearCount, 0, group.full);
        }
      },
      dispose() {
        return disposal ??= (async () => {
          await lifetime.waitForSafeGpuRetirement();
          for (const buffer of buffers) buffer.destroy();
          for (const texture of textures) texture.destroy();
          pipelines.clear();
          groups.length = 0;
        })();
      },
    };
  } catch (error) {
    await lifetime.waitForSafeGpuRetirement();
    for (const buffer of buffers) buffer.destroy();
    for (const texture of textures) texture.destroy();
    throw error;
  }
}
