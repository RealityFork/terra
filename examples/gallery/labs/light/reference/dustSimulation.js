// Particle simulation from Terra's The Light demo. It produces scene data for the three renderers.
const kernel = /* wgsl */ `
struct Particle { positionHeat: vec4f, rotation: vec4f, properties: vec4f }
struct Step { orb: vec4f, previousOrb: vec4f, studio: vec4f, timing: vec4f }
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> homes: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4f>;
@group(0) @binding(3) var<uniform> step: Step;

fn norm(v: vec3f) -> vec3f { return v * inverseSqrt(max(dot(v,v), 0.00000001)); }

@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) invocation: vec3u) {
  let index = invocation.x;
  if (index >= arrayLength(&particles)) { return; }
  var particle = particles[index];
  let p = particle.positionHeat.xyz;
  let dt = step.timing.y;
  let delta = p - step.orb.xyz;
  let radius = length(delta);
  let outward = norm(delta);
  let time = step.timing.x * 0.32;
  let flow = vec3f(sin(p.y * 1.1 + p.z * 0.4 + time) - cos(p.z * 1.5 - time),
    sin(p.z * 1.6 + p.x * 0.55 + time) - cos(p.x - time),
    sin(p.x * 1.7 + p.y * 0.61 - time) - cos(p.y + time));
  let ring = 1.0 - smoothstep(step.previousOrb.w, 3.0, radius);
  let shield = max(0.0, step.previousOrb.w - radius);
  let orbit = cross(vec3f(0.19, 0.32, 0.93), outward);
  let wake = (step.orb.xyz - step.previousOrb.xyz) * ring * 8.0 * step.timing.w;
  let force = flow * 0.7 + (homes[index].xyz - p) * 0.42 + (1.8 * orbit - 0.83 * outward) * ring
    + outward * shield * 220.0 + wake;
  let velocity = (velocities[index].xyz + force * dt) * exp(-dt * 2.5);
  var position = p + velocity * dt;
  position.y = max(step.studio.x + 0.016, position.y);
  position.z = max(step.studio.y + 0.01, position.z);
  particle.positionHeat = vec4f(position, max(particle.positionHeat.w * exp(-dt * 2.8), shield * 0.7));
  velocities[index] = vec4f(velocity, 0.0);

  // Expose Terra's procedural spin as a quaternion so each renderer receives the same orientation.
  let seed = particle.properties.z;
  let halfAngle = 0.5 * (seed * 160.0 + step.timing.x * (0.2 + 1.1 * seed));
  particle.rotation = vec4f(0.0, 0.0, sin(halfAngle), cos(halfAngle));
  particles[index] = particle;
}
`;

const stride = 12;

export async function createTerraDustSimulation(swarm, config, renderDevice) {
  const adapter = renderDevice ? undefined : await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!renderDevice && !adapter) throw new Error('Для симуляции частиц The Light требуется WebGPU.');
  const device = renderDevice ?? await adapter.requestDevice();
  const owned = [];
  const createBuffer = (label, size, usage) => {
    const buffer = device.createBuffer({ label, size, usage });
    owned.push(buffer);
    return buffer;
  };
  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    for (const buffer of owned) buffer.destroy();
    if (!renderDevice) device.destroy();
  }
  try {
    const dust = swarm.dust, count = dust.count;
    const length = count * stride;
    const state = createBuffer('The Light particle state', length * 4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    const homes = createBuffer('The Light particle homes', count * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const velocities = createBuffer('The Light particle velocities', count * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const uniforms = createBuffer('The Light particle step', 64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const initial = new Float32Array(length);
    for (let i = 0; i < count; i++) {
      const source = i * 4, destination = i * stride;
      initial.set(dust.pos.subarray(source, source + 4), destination);
      initial.set(dust.data.subarray(source, source + 4), destination + 8);
      const angle = dust.data[source + 2] * 80;
      initial[destination + 6] = Math.sin(angle);
      initial[destination + 7] = Math.cos(angle);
    }
    device.queue.writeBuffer(state, 0, initial);
    device.queue.writeBuffer(homes, 0, dust.home);
    device.queue.writeBuffer(velocities, 0, dust.vel);
    const module = device.createShaderModule({ label: 'The Light · Terra particle simulation', code: kernel });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'update' } });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [state, homes, velocities, uniforms].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const params = new Float32Array(16);
    params[8] = config.world.floorY;
    params[9] = config.world.wallZ;
    let revision = 0;
    function reset() {
      device.queue.writeBuffer(state, 0, initial);
      device.queue.writeBuffer(velocities, 0, dust.vel);
      revision++;
    }
    function step(dt, time, light) {
      const { position: p, previous: prev, shieldRadius } = light;
      params.set([p.x,p.y,p.z,0,prev.x,prev.y,prev.z,shieldRadius]);
      params[12] = time;
      params[13] = dt;
      params[15] = light.wakeGain ?? 1;
      device.queue.writeBuffer(uniforms, 0, params);
      const commands = device.createCommandEncoder();
      const pass = commands.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(count / 128));
      pass.end();
      device.queue.submit([commands.finish()]);
      revision++;
    }

    let staging;
    let snapshot;
    let copied = -1;
    let pending;
    function readParticles() {
      if (copied === revision) return Promise.resolve(snapshot);
      if (pending) return pending;
      const requested = revision;
      staging ??= createBuffer('The Light particle readback', length * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      snapshot ??= {
        positions: new Float32Array(count * 3),
        velocityHeat: new Float32Array(count * 4),
        rotations: new Float32Array(count * 4),
      };
      const commands = device.createCommandEncoder();
      commands.copyBufferToBuffer(state, 0, staging, 0, length * 4);
      device.queue.submit([commands.finish()]);
      pending = staging.mapAsync(GPUMapMode.READ).then(() => {
        try {
          const rows = new Float32Array(staging.getMappedRange());
          for (let i = 0; i < count; i++) {
            const input = i * stride, position = i * 3, rotation = i * 4;
            snapshot.positions[position] = rows[input];
            snapshot.positions[position + 1] = rows[input + 1];
            snapshot.positions[position + 2] = rows[input + 2];
            snapshot.velocityHeat[rotation + 3] = rows[input + 3];
            snapshot.rotations[rotation + 2] = rows[input + 6];
            snapshot.rotations[rotation + 3] = rows[input + 7];
          }
          copied = requested;
          return snapshot;
        } finally { staging.unmap(); }
      }).finally(() => { pending = undefined; });
      return pending;
    }

    return { buffer: state, step, reset, readParticles, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}

export function applyDustToParticles(particles, snapshot) {
  for (let i = 0; i < particles.count; i++) {
    const input = i * 3, output = i * 4;
    particles.pos[output] = snapshot.positions[input];
    particles.pos[output + 1] = snapshot.positions[input + 1];
    particles.pos[output + 2] = snapshot.positions[input + 2];
    particles.pos[output + 3] = snapshot.velocityHeat[output + 3];
  }
  particles.rot.set(snapshot.rotations);
}
