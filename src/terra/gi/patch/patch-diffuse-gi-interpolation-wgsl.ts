export const TERRA_PATCH_DIFFUSE_GI_INTERPOLATION_WGSL = /* wgsl */ `
struct PatchRecord {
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
  sampleCount: u32,
  patchCount: u32,
  triangleCount: u32,
  radius: f32,
  minNormalDot: f32,
}
@group(0) @binding(0) var<storage, read> records: array<PatchRecord>;
@group(0) @binding(1) var<storage, read> patchRadiance: array<vec4<f32>>;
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

fn segmentVisible(sample: PatchRecord, donorPatch: PatchRecord, centerDistance: f32) -> bool {
  if (centerDistance <= 1e-6) { return false; }
  let epsilon = min(RAY_ORIGIN_EPSILON, centerDistance * 0.01);
  let origin = sample.centerArea.xyz + sample.normal.xyz * epsilon;
  let endpoint = donorPatch.centerArea.xyz + donorPatch.normal.xyz * epsilon;
  for (var triangleIndex = 0u; triangleIndex < params.triangleCount; triangleIndex += 1u) {
    if (blocked(origin, endpoint, triangles[triangleIndex], epsilon)) { return false; }
  }
  return true;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let sampleIndex = globalId.x;
  if (sampleIndex >= params.sampleCount) { return; }
  let sample = records[sampleIndex];
  let radiusSquared = params.radius * params.radius;
  var sum = vec3<f32>(0.0);
  var weightSum = 0.0;
  for (var patchIndex = 0u; patchIndex < params.patchCount; patchIndex += 1u) {
    let input = patchRadiance[patchIndex];
    if (input.w <= 0.0) { continue; }
    let donorPatch = records[params.sampleCount + patchIndex];
    let delta = donorPatch.centerArea.xyz - sample.centerArea.xyz;
    let distanceSquared = dot(delta, delta);
    if (distanceSquared <= 1e-12 || distanceSquared > radiusSquared) { continue; }
    let normalDot = dot(sample.normal.xyz, donorPatch.normal.xyz);
    if (normalDot <= params.minNormalDot) { continue; }
    let distance = sqrt(distanceSquared);
    if (!segmentVisible(sample, donorPatch, distance)) { continue; }
    let weight = max(0.0, 1.0 - distanceSquared / radiusSquared) *
      ((normalDot - params.minNormalDot) / (1.0 - params.minNormalDot));
    if (weight <= 0.0) { continue; }
    sum += input.rgb * weight;
    weightSum += weight;
  }
  if (weightSum > 0.0) {
    outputRadiance[sampleIndex] = vec4<f32>(sum / weightSum, 1.0);
  } else {
    outputRadiance[sampleIndex] = vec4<f32>(0.0);
  }
}
`;
