export const TERRA_PATCH_DIFFUSE_GI_SPATIAL_FILTER_WGSL = /* wgsl */ `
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
  radius: f32,
  minNormalDot: f32,
}
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> inputRadiance: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(3) var<storage, read_write> outputRadiance: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: Params;

const RAY_ORIGIN_EPSILON: f32 = 1e-4;

fn blocked(origin: vec3<f32>, endpoint: vec3<f32>, tri: Triangle, epsilon: f32) -> bool {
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
  if (segmentLength <= 1e-12) { return false; }
  let endpointFraction = epsilon / segmentLength;
  return t > endpointFraction && t < 1.0 - endpointFraction;
}

fn segmentVisible(a: Patch, b: Patch) -> bool {
  let centerDelta = b.centerArea.xyz - a.centerArea.xyz;
  let centerDistance = length(centerDelta);
  if (centerDistance <= 1e-6) { return false; }
  let epsilon = min(RAY_ORIGIN_EPSILON, centerDistance * 0.01);
  let origin = a.centerArea.xyz + a.normal.xyz * epsilon;
  let endpoint = b.centerArea.xyz + b.normal.xyz * epsilon;
  for (var triangleIndex = 0u; triangleIndex < params.triangleCount; triangleIndex += 1u) {
    if (blocked(origin, endpoint, triangles[triangleIndex], epsilon)) { return false; }
  }
  return true;
}

fn neighborWeight(receiver: Patch, candidate: Patch, radiusSquared: f32, isSelf: bool) -> f32 {
  let offset = receiver.centerArea.xyz - candidate.centerArea.xyz;
  let distanceSquared = dot(offset, offset);
  if (distanceSquared > radiusSquared) { return 0.0; }
  if (!isSelf && distanceSquared <= 1e-12) { return 0.0; }
  let normalDot = dot(receiver.normal.xyz, candidate.normal.xyz);
  if (normalDot <= params.minNormalDot) { return 0.0; }
  if (!isSelf && !segmentVisible(receiver, candidate)) { return 0.0; }
  let spatial = max(0.0, 1.0 - distanceSquared / radiusSquared);
  let normal = (normalDot - params.minNormalDot) / (1.0 - params.minNormalDot);
  return spatial * normal;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let receiverIndex = globalId.x;
  if (receiverIndex >= params.patchCount) { return; }
  let receiverInput = inputRadiance[receiverIndex];
  if (receiverInput.w <= 0.0) {
    outputRadiance[receiverIndex] = vec4<f32>(0.0);
    return;
  }

  let receiver = patches[receiverIndex];
  let radiusSquared = params.radius * params.radius;
  var result = vec3<f32>(0.0);
  for (var channel = 0u; channel < 3u; channel += 1u) {
    let receiverValue = receiverInput[channel];
    if (receiverValue <= 0.0) {
      result[channel] = 0.0;
      continue;
    }
    var weighted = 0.0;
    var weightSum = 0.0;
    for (var sourceIndex = 0u; sourceIndex < params.patchCount; sourceIndex += 1u) {
      let sourceInput = inputRadiance[sourceIndex];
      if (sourceInput.w <= 0.0 || sourceInput[channel] <= 0.0) { continue; }
      let weight = neighborWeight(receiver, patches[sourceIndex], radiusSquared, sourceIndex == receiverIndex);
      if (weight <= 0.0) { continue; }
      weighted += sourceInput[channel] * weight;
      weightSum += weight;
    }
    if (weightSum > 0.0) {
      result[channel] = weighted / weightSum;
    } else {
      result[channel] = receiverValue;
    }
  }
  outputRadiance[receiverIndex] = vec4<f32>(result, 1.0);
}
`;
