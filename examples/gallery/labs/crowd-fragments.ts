import type { TerraCrowdDraw } from '@realityfork/terra/render';

const capacity = 768;
const floatsPerBurst = 8;
const chipsPerBurst = 20;
const lifetime = 0.64;

const shader = /* wgsl */ `
struct Frame { clip: mat4x4f, originTime: vec4f };
struct Burst { centerScale: vec4f, birthHeadingSeed: vec4f };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> bursts: array<Burst>;

struct Shard {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) normal: vec3f,
    @location(1) @interpolate(flat) color: vec3f,
};

fn random(seed: u32) -> f32 {
    var n = seed;
    n = (n ^ (n >> 16u)) * 0x7feb352du;
    n = (n ^ (n >> 15u)) * 0x846ca68bu;
    return f32((n ^ (n >> 16u)) >> 8u) / 16777216.0;
}

fn turn(p: vec3f, yaw: f32, roll: f32) -> vec3f {
    let cy = cos(yaw); let sy = sin(yaw);
    let cr = cos(roll); let sr = sin(roll);
    let q = vec3f(cr * p.x - sr * p.y, sr * p.x + cr * p.y, p.z);
    return vec3f(cy * q.x + sy * q.z, q.y, -sy * q.x + cy * q.z);
}

@vertex
fn vertex(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) index: u32) -> Shard {
    let burst = bursts[index / ${chipsPerBurst}u];
    let chip = index % ${chipsPerBurst}u;
    let seed = 37u * (u32(burst.birthHeadingSeed.z) * ${chipsPerBurst}u + chip);
    let age = max(0.0, frame.originTime.w - burst.birthHeadingSeed.x);
    let life = 0.32 + 0.30 * random(seed + 1u);
    if (age >= life) {
        return Shard(vec4f(0, 0, -2, 1), vec3f(0, 1, 0), vec3f(0));
    }

    let heading = burst.birthHeadingSeed.y;
    let angle = random(seed + 2u) * 6.283185;
    let radial = vec2f(cos(angle), sin(angle));
    let backward = vec2f(-sin(heading), -cos(heading));
    let scale = burst.centerScale.w;
    let initial = vec3f(radial.x * (0.09 + 0.28 * random(seed + 3u)),
        0.14 + 0.76 * random(seed + 4u), radial.y * (0.09 + 0.28 * random(seed + 3u))) * scale;
    let lateral = radial * (0.85 + 2.3 * random(seed + 5u)) + backward * 0.68;
    let up = 0.45 + 2.15 * random(seed + 6u);
    let gravity = 13.5;
    let floor = 0.065;
    let fallSpeed = sqrt(up * up + 2.0 * gravity * max(0.0, initial.y + burst.centerScale.y - floor));
    let landAt = (up + fallSpeed) / gravity;
    let afterLand = max(0.0, age - landAt);
    let aboveGround = burst.centerScale.y + initial.y + up * age - 0.5 * gravity * age * age;
    let bounce = max(0.0, fallSpeed * 0.20 * afterLand - 0.5 * gravity * afterLand * afterLand);
    let height = select(aboveGround, floor + bounce, age >= landAt);
    let drift = lateral * (min(age, landAt) + 0.32 * afterLand) * scale;
    let center = vec3f(burst.centerScale.x + initial.x + drift.x, height,
        burst.centerScale.z + initial.z + drift.y);

    let corners = array<vec3f, 4>(vec3f(-0.81, -0.44, -0.56), vec3f(0.86, -0.34, -0.37),
        vec3f(-0.12, -0.48, 0.83), vec3f(0.18, 0.97, -0.12));
    let faces = array<u32, 12>(0u, 1u, 2u, 0u, 3u, 1u, 1u, 3u, 2u, 2u, 3u, 0u);
    let face = (vertexIndex / 3u) * 3u;
    let a = corners[faces[face]];
    let b = corners[faces[face + 1u]];
    let c = corners[faces[face + 2u]];
    let yaw = angle + age * (4.0 + random(seed + 7u) * 8.0);
    let roll = random(seed + 8u) * 3.14 + age * 7.0;
    let size = (0.037 + 0.094 * pow(random(seed + 9u), 1.6)) * scale *
        (1.0 - smoothstep(life - 0.15, life, age));
    let point = center + size * turn(corners[faces[vertexIndex]], yaw, roll);
    let clip = frame.clip * vec4f(point - frame.originTime.xyz, 1);
    let tint = mix(vec3f(0.16, 0.135, 0.11), vec3f(0.58, 0.43, 0.26), random(seed + 10u));
    return Shard(clip, turn(normalize(cross(b - a, c - a)), yaw, roll), tint);
}

@fragment
fn fragment(in: Shard) -> @location(0) vec4f {
    let key = max(0.0, dot(in.normal, vec3f(-0.55, 0.73, 0.40)));
    return vec4f(in.color * (vec3f(0.48, 0.47, 0.44) + key * vec3f(0.82, 0.74, 0.60)), 1);
}
`;

type CrowdFrame = Parameters<TerraCrowdDraw['draw']>[1];

/** Store one row per recent knockout. A single instanced draw expands those rows into lit 3D chips. */
export async function createCrowdFragments(device: GPUDevice) {
  const module = device.createShaderModule({ label: 'Crowd Clash knockout fragments', code: shader });
  const pipeline = await device.createRenderPipelineAsync({
    label: 'Crowd Clash knockout fragments', layout: 'auto', vertex: { module, entryPoint: 'vertex' },
    fragment: { module, entryPoint: 'fragment', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const rows = new Float32Array(capacity * floatsPerBurst);
  const view = new Float32Array(20);
  const frameBuffer = device.createBuffer({ label: 'Knockout fragment frame', size: view.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const burstBuffer = device.createBuffer({ label: 'Knockout fragment bursts', size: rows.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const bindings = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: frameBuffer } }, { binding: 1, resource: { buffer: burstBuffer } },
  ] });
  let first = 0, count = 0, clock = 0, seed = 0;
  let dirty = false;

  function dropOldest() {
    first = (first + 1) % capacity;
    count--;
    dirty = true;
  }

  return {    reset() { first = count = clock = seed = 0; dirty = true; },
    get activeBursts() { return count; },
    emit(x: number, z: number, size: number, heading: number) {
      if (count === capacity) dropOldest();
      const offset = ((first + count) % capacity) * floatsPerBurst;
      rows.set([x, 0.04, z, size, clock, heading, seed, 0], offset);
      seed = (seed + 1) & 0x3ffff;
      count++;
      dirty = true;
    },
    advance(seconds: number) {
      clock += seconds;
      while (count && clock - rows[first * floatsPerBurst + 4]! >= lifetime) dropOldest();
    },
    draw(pass: GPURenderPassEncoder, frame: CrowdFrame) {
      if (!count) return;
      if (dirty) {
        const contiguous = Math.min(count, capacity - first) * floatsPerBurst;
        device.queue.writeBuffer(burstBuffer, 0, rows, first * floatsPerBurst, contiguous);
        if (contiguous < count * floatsPerBurst) {
          device.queue.writeBuffer(burstBuffer, contiguous * 4, rows, 0, count * floatsPerBurst - contiguous);
        }
        dirty = false;
      }
      view.set(frame.clip, 0);
      view[16] = frame.origin?.[0] ?? 0;
      view[17] = frame.origin?.[1] ?? 0;
      view[18] = frame.origin?.[2] ?? 0;
      view[19] = clock;
      device.queue.writeBuffer(frameBuffer, 0, view);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.draw(12, count * chipsPerBurst);
    },
    async dispose() {
      await device.queue.onSubmittedWorkDone().catch(() => undefined);
      frameBuffer.destroy();
      burstBuffer.destroy();
    },
  };
}
