struct Sphere {
  positionAndRadius: vec4<f32>,
  velocity: vec4<f32>,
}
struct Settings {
  attractionCenter: vec3<f32>,
  count: u32,
  coreRadius: f32,
  radiusScale: f32,
  maxSpeed: f32,
  padding: f32,
}
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read_write> state: array<Sphere>;
@group(0) @binding(2) var<storage, read_write> predicted: array<Sphere>;

fn core() -> Sphere {
  return Sphere(vec4<f32>(settings.attractionCenter, settings.coreRadius), vec4<f32>(0.0));
}

@compute @workgroup_size(128)
fn initialize(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let i = invocation.x;
  if (i >= settings.count) { return; }
  if (i == 0u) {
    state[0] = core();
    return;
  }
  let direction = vec3<f32>(particleHash(i), particleHash(i+2u), particleHash(i+3u)) - 0.5;
  let distance = 2.0 + 3.0 * particleHash(i+4u);
  let position = normalize(direction) * distance;
  let radius = 0.02 + 0.08 * particleHash(i+5u);
  state[i] = Sphere(vec4<f32>(position,radius), vec4<f32>(0.0));
}

@compute @workgroup_size(128)
fn attract(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let i = invocation.x;
  if (i >= settings.count) { return; }
  if (i == 0u) {
    predicted[0] = core();
    return;
  }
  let body = state[i];
  let pull = settings.attractionCenter - body.positionAndRadius.xyz;
  let direction = pull / max(length(pull), 1e-12);
  let strength = max(0.1,body.positionAndRadius.w * settings.radiusScale);
  let velocity = (body.velocity.xyz + direction * (strength * 0.0025)) * 0.9975;
  let speed = length(velocity);
  let limited = velocity * (min(speed,settings.maxSpeed) / max(speed,1e-12));
  predicted[i] = Sphere(vec4<f32>(body.positionAndRadius.xyz + limited,body.positionAndRadius.w),vec4<f32>(limited,0.0));
}

var<workgroup> neighbors: array<vec4<f32>,128>;

// Each sphere visits every other index in order. Only the current sphere's
// position changes during its traversal. Neighbors come from the attraction
// snapshot, so a workgroup never races with writes from another workgroup.
@compute @workgroup_size(128)
fn collide(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let id = invocation.x;
  let mobile = id > 0u && id < settings.count;
  var body: Sphere;
  if (mobile) { body = predicted[id]; }
  var position = body.positionAndRadius.xyz;
  var velocity = body.velocity.xyz;
  let radius = body.positionAndRadius.w * settings.radiusScale;
  for (var base = 0u; base < settings.count; base += 128u) {
    let index = base + lane;
    if (index < settings.count) {
      let other = predicted[index].positionAndRadius;
      neighbors[lane] = vec4<f32>(other.xyz,other.w*settings.radiusScale);
    }
    workgroupBarrier();
    if (mobile) {
      let tileCount = min(settings.count-base,128u);
      for (var offset = 0u; offset < tileCount; offset++) {
        let other = neighbors[offset];
        let gap = position-other.xyz;
        let contact = radius+other.w;
        let squared = dot(gap,gap);
        if (squared < contact*contact && squared > 0.0 && base+offset != id) {
          let correction = gap * (0.5 * (contact*inverseSqrt(squared)-1.0));
          position += correction;
          velocity += correction * max(1.0,length(velocity));
        }
      }
    }
    workgroupBarrier();
  }
  if (mobile) {
    state[id] = Sphere(vec4<f32>(position,body.positionAndRadius.w),vec4<f32>(velocity,0.0));
  } else if (id == 0u) {
    state[0] = predicted[0];
  }
}
