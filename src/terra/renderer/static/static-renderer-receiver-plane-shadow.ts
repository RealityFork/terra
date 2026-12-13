/** Compose the opt-in public receiver only; shared viewer and CSM shaders stay unchanged. */
export function withTerraStaticReceiverPlaneShadow(shader: string): string {
  const start = '  var normal = safeNormalize(input.worldNormal, vec3<f32>(0.0, 0.0, 1.0));';
  const call = 'terraDirectionalShadow(shadowClip, 0.001)';
  if (shader.split(start).length !== 2 || shader.split(call).length !== 2) {
    throw new Error('Receiver-plane shadow shader seams are missing');
  }
  return shader.replace(start, `
  // Derivatives must execute in uniform control flow, before alpha discard.
  let terraPlaneClip = shadowLight.lightViewProjection * vec4<f32>(input.worldPosition, 1.0);
  let terraPlaneNdc = terraPlaneClip.xyz / terraPlaneClip.w;
  let terraPlaneCoord = vec3<f32>(terraPlaneNdc.x * 0.5 + 0.5, 0.5 - terraPlaneNdc.y * 0.5, terraPlaneNdc.z);
  let terraPlaneDx = dpdx(terraPlaneCoord);
  let terraPlaneDy = dpdy(terraPlaneCoord);
` + start).replace(call, 'terraReceiverPlaneShadow(shadowClip, 0.001, terraPlaneDx, terraPlaneDy)') + `
fn terraReceiverPlaneShadow(clip: vec4<f32>, receiverBias: f32, dx: vec3<f32>, dy: vec3<f32>) -> f32 {
  if (clip.w <= 0.0) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  if (!all(abs(ndc) < vec3<f32>(1e20))) { return terraDirectionalShadow(clip, receiverBias); }
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
  let determinant = dx.x * dy.y - dx.y * dy.x;
  let scale = max(length(dx.xy) * length(dy.xy), 1e-20);
  if (!all(abs(dx) < vec3<f32>(1e20)) || !all(abs(dy) < vec3<f32>(1e20)) ||
      !(abs(determinant) > 1e-5 * scale)) {
    return terraDirectionalShadow(clip, receiverBias);
  }
  let gradient = vec2<f32>(dx.z * dy.y - dy.z * dx.y, dy.z * dx.x - dx.z * dy.x) / determinant;
  if (!all(abs(gradient) <= vec2<f32>(1e4))) {
    return terraDirectionalShadow(clip, receiverBias);
  }
  let dimensions = vec2<i32>(textureDimensions(terraShadowDepth));
  let base = vec2<i32>(floor(uv * vec2<f32>(dimensions)));
  var visibility = 0.0;
  for (var y: i32 = -1; y <= 1; y++) {
    for (var x: i32 = -1; x <= 1; x++) {
      let texel = clamp(base + vec2<i32>(x, y), vec2<i32>(0), dimensions - vec2<i32>(1));
      let center = (vec2<f32>(texel) + vec2<f32>(0.5)) / vec2<f32>(dimensions);
      let reference = ndc.z + dot(gradient, center - uv) - receiverBias;
      let depth = textureLoad(terraShadowDepth, texel, 0);
      visibility += select(0.0, 1.0, reference <= depth);
    }
  }
  return visibility / 9.0;
}
`;
}
