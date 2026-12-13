/**
 * Shared display pass for Terra's linear HDR scene target.
 * Applies the established Reinhard tone curve, then the piecewise sRGB output
 * transfer function for the normalized canvas target.
 */
export const reinhardDisplayWgsl = `
fn terraReinhardDisplay(hdr: vec3f) -> vec3f {
  let mapped = hdr / (hdr + vec3<f32>(1.0));
  let linearSegment = mapped * 12.92;
  let nonlinearSegment = 1.055 * pow(mapped, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(linearSegment, nonlinearSegment, mapped > vec3<f32>(0.0031308));
}
`;

export const terraToneMapShader = `
${reinhardDisplayWgsl}
@group(0) @binding(0) var hdrColor: texture_2d<f32>;

struct FullscreenOutput {
  @builtin(position) position: vec4<f32>,
}

@vertex
fn fullscreenVertex(@builtin(vertex_index) vertexIndex: u32) -> FullscreenOutput {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var output: FullscreenOutput;
  output.position = vec4<f32>(positions[vertexIndex], 0.0, 1.0);
  return output;
}

@fragment
fn toneMapFragment(input: FullscreenOutput) -> @location(0) vec4<f32> {
  let coordinate = vec2<i32>(input.position.xy);
  let hdr = max(textureLoad(hdrColor, coordinate, 0).rgb, vec3<f32>(0.0));
  return vec4<f32>(terraReinhardDisplay(hdr), 1.0);
}
`;
