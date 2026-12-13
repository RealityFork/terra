/** WGSL implementation matched by computeSsaoReference in ssao.ts. */
export const terraSsaoComputeShader = /* wgsl */ `
struct SsaoUniforms {
  projection: mat4x4<f32>,
  inverseProjection: mat4x4<f32>,
  // width, height, radius, bias
  params: vec4<f32>,
}
@group(0) @binding(0) var<uniform> uniforms: SsaoUniforms;
@group(0) @binding(1) var<storage, read> depthInput: array<f32>;
@group(0) @binding(2) var<storage, read> normalInput: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> aoOutput: array<f32>;

const SAMPLE_COUNT: u32 = 8u;
const BACKGROUND_DEPTH: f32 = 0.999999;
const KERNEL = array<vec3<f32>, 8>(
  vec3<f32>(0.0, 0.0, 1.0),
  vec3<f32>(0.5, 0.0, 0.8660254038),
  vec3<f32>(-0.5, 0.0, 0.8660254038),
  vec3<f32>(0.0, 0.5, 0.8660254038),
  vec3<f32>(0.0, -0.5, 0.8660254038),
  vec3<f32>(0.5773502692, 0.5773502692, 0.5773502692),
  vec3<f32>(-0.5773502692, 0.5773502692, 0.5773502692),
  vec3<f32>(0.5773502692, -0.5773502692, 0.5773502692),
);

fn reconstructView(pixel: vec2<u32>, depth: f32) -> vec4<f32> {
  let size = uniforms.params.xy;
  let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / size;
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let homogeneous = uniforms.inverseProjection * ndc;
  if (abs(homogeneous.w) <= 1e-6) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  return vec4<f32>(homogeneous.xyz / homogeneous.w, homogeneous.w);
}

fn projectView(point: vec3<f32>) -> vec4<f32> {
  return uniforms.projection * vec4<f32>(point, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = u32(uniforms.params.x);
  let height = u32(uniforms.params.y);
  if (gid.x >= width || gid.y >= height) { return; }
  let pixelIndex = gid.y * width + gid.x;
  let centerDepth = depthInput[pixelIndex];
  if (centerDepth >= BACKGROUND_DEPTH) {
    aoOutput[pixelIndex] = 1.0;
    return;
  }
  let reconstructed = reconstructView(gid.xy, centerDepth);
  if (abs(reconstructed.w) <= 1e-6) {
    aoOutput[pixelIndex] = 1.0;
    return;
  }
  let p = reconstructed.xyz;
  let normal4 = normalInput[pixelIndex];
  let normalLength = length(normal4.xyz);
  if (normalLength <= 1e-12) {
    aoOutput[pixelIndex] = 1.0;
    return;
  }
  let n = normal4.xyz / normalLength;
  var axis = vec3<f32>(0.0, 0.0, 1.0);
  if (abs(n.z) >= 0.999) { axis = vec3<f32>(0.0, 1.0, 0.0); }
  let tangent = normalize(cross(axis, n));
  let bitangent = cross(n, tangent);
  var validCount = 0u;
  var occludedCount = 0u;
  for (var index = 0u; index < SAMPLE_COUNT; index += 1u) {
    let local = KERNEL[index];
    let direction = tangent * local.x + bitangent * local.y + n * local.z;
    let samplePoint = p + direction * uniforms.params.z;
    let clip = projectView(samplePoint);
    if (clip.w <= 1e-6) { continue; }
    let projected = clip.xyz / clip.w;
    if (projected.z < 0.0 || projected.z > 1.0) { continue; }
    let uv = vec2<f32>(projected.x * 0.5 + 0.5, 0.5 - projected.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { continue; }
    let samplePixel = vec2<u32>(floor(uv * uniforms.params.xy));
    let sampleIndex = samplePixel.y * width + samplePixel.x;
    let sceneDepth = depthInput[sampleIndex];
    if (sceneDepth >= BACKGROUND_DEPTH) { continue; }
    let scenePoint4 = reconstructView(samplePixel, sceneDepth);
    if (abs(scenePoint4.w) <= 1e-6) { continue; }
    let q = scenePoint4.xyz;
    if (abs(q.z - p.z) > uniforms.params.z) { continue; }
    validCount += 1u;
    if (q.z > samplePoint.z + uniforms.params.w) { occludedCount += 1u; }
  }
  if (validCount == 0u) {
    aoOutput[pixelIndex] = 1.0;
  } else {
    aoOutput[pixelIndex] = 1.0 - f32(occludedCount) / f32(validCount);
  }
}
`;
