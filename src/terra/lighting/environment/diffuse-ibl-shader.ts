/** Shared WGSL cosine-convolved second-order SH evaluator used by the demo and viewer. */
export const TERRA_DIFFUSE_SH_EVALUATOR_WGSL = /* wgsl */ `
const TERRA_SH_PI: f32 = 3.1415926536;

fn terraEvaluateDiffuseIrradianceSH(
  normalInput: vec3<f32>,
  coefficients: array<vec4<f32>, 9>
) -> vec3<f32> {
  let lengthSquared = dot(normalInput, normalInput);
  let n = select(vec3<f32>(0.0, 1.0, 0.0), normalInput * inverseSqrt(max(lengthSquared, 1e-20)), lengthSquared > 1e-20);
  let basis = array<f32, 9>(
    0.2820947918,
    0.4886025119 * n.z,
    0.4886025119 * n.y,
    0.4886025119 * n.x,
    1.0925484306 * n.x * n.z,
    1.0925484306 * n.z * n.y,
    0.3153915653 * (3.0 * n.y * n.y - 1.0),
    1.0925484306 * n.x * n.y,
    0.5462742153 * (n.x * n.x - n.z * n.z),
  );
  var irradiance = vec3<f32>(0.0);
  for (var index = 0u; index < 9u; index += 1u) {
    var cosineBand = TERRA_SH_PI / 4.0;
    if (index == 0u) {
      cosineBand = TERRA_SH_PI;
    } else if (index < 4u) {
      cosineBand = 2.0 * TERRA_SH_PI / 3.0;
    }
    irradiance += coefficients[index].rgb * basis[index] * cosineBand;
  }
  return irradiance;
}
`;

export const terraDiffuseIblShader = /* wgsl */ `
struct DiffuseShUniforms {
  // 9 vec4 entries; RGB stores each raw radiance SH coefficient.
  coefficients: array<vec4<f32>, 9>,
}
struct SurfaceUniforms {
  normal: vec4<f32>,
  albedo: vec4<f32>,
}
struct SphereVertexInput {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
}
struct SphereVertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
}
struct FullscreenVertexOutput {
  @builtin(position) position: vec4<f32>,
}

@group(0) @binding(0) var<uniform> diffuseSh: DiffuseShUniforms;
@group(1) @binding(0) var<uniform> surface: SurfaceUniforms;

${TERRA_DIFFUSE_SH_EVALUATOR_WGSL}

fn evaluateIrradiance(normalInput: vec3<f32>) -> vec3<f32> {
  return terraEvaluateDiffuseIrradianceSH(normalInput, diffuseSh.coefficients);
}

fn lambertianRadiance(normalInput: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
  return max(evaluateIrradiance(normalInput), vec3<f32>(0.0)) * albedo / TERRA_SH_PI;
}

fn toneMap(linearColor: vec3<f32>) -> vec3<f32> {
  let mapped = linearColor / (linearColor + vec3<f32>(1.0));
  return pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

@vertex
fn sphereVertex(input: SphereVertexInput) -> SphereVertexOutput {
  var output: SphereVertexOutput;
  output.position = vec4<f32>(input.position.x * 0.63, input.position.y * 0.84, 0.5 - input.position.z * 0.25, 1.0);
  output.normal = input.normal;
  return output;
}

@fragment
fn sphereFragment(input: SphereVertexOutput) -> @location(0) vec4<f32> {
  let radiance = lambertianRadiance(input.normal, surface.albedo.rgb);
  return vec4<f32>(toneMap(radiance), 1.0);
}

@vertex
fn fullscreenVertex(@builtin(vertex_index) index: u32) -> FullscreenVertexOutput {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var output: FullscreenVertexOutput;
  output.position = vec4<f32>(positions[index], 0.0, 1.0);
  return output;
}

@fragment
fn numericFragment() -> @location(0) vec4<f32> {
  return vec4<f32>(lambertianRadiance(surface.normal.xyz, surface.albedo.rgb), 1.0);
}
`;
