/**
 * Small, composable WGSL library for one direct punctual light.
 *
 * Contract:
 * - baseColor is nonnegative linear-light RGB; metallic and roughness are unit factors.
 * - normal, viewDirection, and lightDirection point outward, toward the viewer, and
 *   from the surface toward the light respectively; each is normalized internally.
 * - lightRadiance is the light's nonnegative RGB intensity multiplier before distance
 *   attenuation. distanceToLight and lightRange use the same world-space units.
 * - A non-positive range, out-of-range light, zero-length direction, or non-finite
 *   input contributes black. Inputs are otherwise clamped where the model requires it.
 *
 * This evaluates direct Cook-Torrance GGX metallic/roughness lighting only. It does
 * not evaluate shadows, image-based lighting, ambient light, or global illumination.
 */
export const TERRA_PBR_LIGHTING_WGSL = String.raw`
const TERRA_PBR_PI: f32 = 3.14159265358979323846;
const TERRA_PBR_EPSILON: f32 = 1.0e-6;
const TERRA_PBR_MIN_ALPHA: f32 = 0.0025;

fn terraPbrFinite(value: f32) -> bool {
  return value == value && abs(value) < 1.0e30;
}

fn terraPbrFinite3(value: vec3<f32>) -> bool {
  return all(value == value) && all(abs(value) < vec3<f32>(1.0e30));
}

fn terraPbrSafeNormalize(value: vec3<f32>) -> vec3<f32> {
  let lengthSquared = dot(value, value);
  // A bounded squared length also bounds all three components. Keep the reciprocal
  // square root in its domain even when the invalid lane will return zero.
  let valid = (lengthSquared > TERRA_PBR_EPSILON * TERRA_PBR_EPSILON) & (lengthSquared < 1.0e30);
  let unit = value * inverseSqrt(select(1.0, lengthSquared, valid));
  return select(vec3<f32>(0.0), unit, valid);
}

fn terraPbrDistributionGgx(noH: f32, alpha: f32) -> f32 {
  let alphaSquared = alpha * alpha;
  let noHSquared = noH * noH;
  // This equivalent form avoids subtracting nearly equal values at the GGX peak.
  let denominatorBase = (1.0 - noH) * (1.0 + noH) + noHSquared * alphaSquared;
  let denominator = TERRA_PBR_PI * denominatorBase * denominatorBase;
  return alphaSquared / denominator;
}

fn terraPbrVisibilitySmithCorrelated(noV: f32, noL: f32, alpha: f32) -> f32 {
  let alphaSquared = alpha * alpha;
  let viewTerm = noL * sqrt(max(noV * noV * (1.0 - alphaSquared) + alphaSquared, 0.0));
  let lightTerm = noV * sqrt(max(noL * noL * (1.0 - alphaSquared) + alphaSquared, 0.0));
  return 0.5 / max(viewTerm + lightTerm, TERRA_PBR_EPSILON);
}

fn terraPbrFresnelSchlick(f0: vec3<f32>, voH: f32) -> vec3<f32> {
  let oneMinusVoH = 1.0 - clamp(voH, 0.0, 1.0);
  let factor = oneMinusVoH * oneMinusVoH * oneMinusVoH * oneMinusVoH * oneMinusVoH;
  return f0 + (vec3<f32>(1.0) - f0) * factor;
}

// Returns outgoing linear RGB radiance from one punctual light at one surface point.
fn terraPbrDirectLighting(
  baseColor: vec3<f32>,
  metallic: f32,
  roughness: f32,
  normal: vec3<f32>,
  viewDirection: vec3<f32>,
  lightDirection: vec3<f32>,
  lightRadiance: vec3<f32>,
  distanceToLight: f32,
  lightRange: f32
) -> vec3<f32> {
  if (!terraPbrFinite3(baseColor) || !terraPbrFinite3(lightRadiance) ||
      !terraPbrFinite(metallic) || !terraPbrFinite(roughness) ||
      !terraPbrFinite(distanceToLight) || !terraPbrFinite(lightRange)) {
    return vec3<f32>(0.0);
  }
  if (distanceToLight < 0.0 || lightRange <= 0.0 || distanceToLight >= lightRange) {
    return vec3<f32>(0.0);
  }

  let n = terraPbrSafeNormalize(normal);
  let v = terraPbrSafeNormalize(viewDirection);
  let l = terraPbrSafeNormalize(lightDirection);
  // A rejected input normalizes to zero and fails one of the hemisphere tests below.
  let noV = max(dot(n, v), 0.0);
  let noL = max(dot(n, l), 0.0);
  if (noV <= TERRA_PBR_EPSILON || noL <= TERRA_PBR_EPSILON) {
    return vec3<f32>(0.0);
  }
  let h = terraPbrSafeNormalize(v + l);
  if (dot(h, h) < 0.5) { return vec3<f32>(0.0); }
  let noH = clamp(dot(n, h), 0.0, 1.0);
  let voH = clamp(dot(v, h), 0.0, 1.0);

  let albedo = max(baseColor, vec3<f32>(0.0));
  let metalness = clamp(metallic, 0.0, 1.0);
  let perceptualRoughness = clamp(roughness, 0.0, 1.0);
  let alpha = max(perceptualRoughness * perceptualRoughness, TERRA_PBR_MIN_ALPHA);
  let f0 = mix(vec3<f32>(0.04), albedo, metalness);
  let fresnel = terraPbrFresnelSchlick(f0, voH);
  let distribution = terraPbrDistributionGgx(noH, alpha);
  let visibility = terraPbrVisibilitySmithCorrelated(noV, noL, alpha);

  let diffuseWeight = (vec3<f32>(1.0) - fresnel) * (1.0 - metalness);
  let diffuse = diffuseWeight * albedo / TERRA_PBR_PI;
  let specular = distribution * visibility * fresnel;
  let distanceRatio = distanceToLight / lightRange;
  let rangeFadeBase = max(1.0 - distanceRatio * distanceRatio * distanceRatio * distanceRatio, 0.0);
  let rangeFade = rangeFadeBase * rangeFadeBase;
  let inverseSquare = 1.0 / max(distanceToLight * distanceToLight, 1.0e-4);
  let attenuation = rangeFade * inverseSquare;

  return (diffuse + specular) * max(lightRadiance, vec3<f32>(0.0)) * (noL * attenuation);
}
`;

/** Prepends the Terra PBR helpers to caller-owned WGSL shader code. */
export function composeTerraPbrLightingShader(shaderBody: string): string {
  return `${TERRA_PBR_LIGHTING_WGSL}\n\n${shaderBody}`;
}
