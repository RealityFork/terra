export const TERRA_PATCH_DIFFUSE_GI_SAMPLED_WGSL = /* wgsl */ `
struct Patch {
  centerArea: vec4<f32>,
  normal: vec4<f32>,
  albedo: vec4<f32>,
  radiance: vec4<f32>,
}
struct Triangle {
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
}
struct Params {
  patchCount: u32,
  triangleCount: u32,
  samplesPerReceiver: u32,
  seed: u32,
}
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage, read_write> outputRadiance: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

const PI: f32 = 3.14159265358979323846;
const RAY_ORIGIN_EPSILON: f32 = 1e-4;

fn mix32(input: u32) -> u32 {
  var value = input;
  value = (value ^ (value >> 16u)) * 0x21f0aaadu;
  value = (value ^ (value >> 15u)) * 0x735a2d97u;
  return value ^ (value >> 15u);
}

fn randomFor(seed: u32, receiver: u32, sample: u32, attempt: u32) -> u32 {
  let key = seed
    + receiver * 0x9e3779b9u
    + sample * 0x85ebca6bu
    + attempt * 0xc2b2ae35u;
  return mix32(key);
}

fn sampleBoundedSource(seed: u32, receiver: u32, sample: u32, sourceCount: u32) -> u32 {
  // Rejection avoids modulo bias for a uniform u32 input. WGSL cannot represent
  // 2^32, so compute its remainder from (2^32 - 1) and use wrapping subtraction.
  let remainder = ((0xffffffffu % sourceCount) + 1u) % sourceCount;
  var attempt = 0u;
  loop {
    let random = randomFor(seed, receiver, sample, attempt);
    if (remainder == 0u) { return random % sourceCount; }
    let limit = 0u - remainder;
    if (random < limit) { return random % sourceCount; }
    attempt += 1u;
  }
}

fn blocked(origin: vec3<f32>, endpoint: vec3<f32>, tri: Triangle) -> bool {
  let direction = endpoint - origin;
  let edge1 = tri.b.xyz - tri.a.xyz;
  let edge2 = tri.c.xyz - tri.a.xyz;
  let p = cross(direction, edge2);
  let determinant = dot(edge1, p);
  if (abs(determinant) < 1e-10) { return false; }
  let inverse = 1.0 / determinant;
  let offset = origin - tri.a.xyz;
  let u = dot(offset, p) * inverse;
  if (u < 0.0 || u > 1.0) { return false; }
  let q = cross(offset, edge1);
  let v = dot(direction, q) * inverse;
  if (v < 0.0 || u + v > 1.0) { return false; }
  let t = dot(edge2, q) * inverse;
  let segmentLength = length(direction);
  if (segmentLength <= RAY_ORIGIN_EPSILON) { return false; }
  let endpointFraction = RAY_ORIGIN_EPSILON / segmentLength;
  return t > endpointFraction && t < 1.0 - endpointFraction;
}

fn segmentVisible(origin: vec3<f32>, endpoint: vec3<f32>) -> bool {
  for (var index = 0u; index < params.triangleCount; index += 1u) {
    if (blocked(origin, endpoint, triangles[index])) { return false; }
  }
  return true;
}

fn pairContribution(receiver: Patch, source: Patch) -> vec3<f32> {
  let toSource = source.centerArea.xyz - receiver.centerArea.xyz;
  let distanceSquared = dot(toSource, toSource);
  if (distanceSquared < 1e-8) { return vec3<f32>(0.0); }
  let inverseDistance = inverseSqrt(distanceSquared);
  let cosineReceiver = max(dot(receiver.normal.xyz, toSource) * inverseDistance, 0.0);
  let cosineSource = max(dot(source.normal.xyz, toSource) * -inverseDistance, 0.0);
  if (cosineReceiver <= 0.0 || cosineSource <= 0.0) { return vec3<f32>(0.0); }
  let origin = source.centerArea.xyz + source.normal.xyz * RAY_ORIGIN_EPSILON;
  let endpoint = receiver.centerArea.xyz + receiver.normal.xyz * RAY_ORIGIN_EPSILON;
  if (!segmentVisible(origin, endpoint)) { return vec3<f32>(0.0); }
  let transfer = min(1.0, source.centerArea.w * cosineReceiver * cosineSource / (PI * distanceSquared));
  return receiver.albedo.xyz * source.radiance.xyz * transfer;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let receiverIndex = globalId.x;
  if (receiverIndex >= params.patchCount) { return; }
  let receiver = patches[receiverIndex];
  let sourceCount = params.patchCount - 1u;
  if (sourceCount == 0u || params.samplesPerReceiver == 0u) {
    outputRadiance[receiverIndex] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return;
  }
  var sum = vec3<f32>(0.0);
  for (var sample = 0u; sample < params.samplesPerReceiver; sample += 1u) {
    let sourceChoice = sampleBoundedSource(params.seed, receiverIndex, sample, sourceCount);
    let sourceIndex = select(sourceChoice, sourceChoice + 1u, sourceChoice >= receiverIndex);
    sum += pairContribution(receiver, patches[sourceIndex]);
  }
  let estimate = sum * (f32(sourceCount) / f32(params.samplesPerReceiver));
  outputRadiance[receiverIndex] = vec4<f32>(estimate, 1.0);
}
`;
