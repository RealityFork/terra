import type { TerraGltfClearcoatInput } from '../../../../src/terra/gltf/materials/gltf-clearcoat.ts';
import type { TerraGltfSheenInput } from '../../../../src/terra/gltf/materials/gltf-sheen.ts';

export type Vec3 = readonly [number, number, number];
export type DirectLight = {
  baseColor: Vec3;
  metallic: number;
  roughness: number;
  normal: Vec3;
  viewDirection: Vec3;
  lightDirection: Vec3;
  lightRadiance: Vec3;
  distanceToLight: number;
  lightRange: number;
};

export const dielectric: DirectLight = {
  baseColor: [0.8, 0.4, 0.2] as const,
  metallic: 0,
  roughness: 0.8,
  normal: [0, 0, 1] as const,
  viewDirection: [0, 0, 1] as const,
  lightDirection: [0, 0, 1] as const,
  lightRadiance: [1, 1, 1] as const,
  distanceToLight: 1,
  lightRange: 10,
};

export const clearcoat: Required<TerraGltfClearcoatInput> = {
  baseLayerRadiance: [0.3, 0.2, 0.1],
  emissiveRadiance: [0.05, 0.025, 0.01],
  incidentRadiance: [1, 1, 1],
  clearcoatFactor: 0.5,
  clearcoatTextureR: 0.8,
  clearcoatRoughnessFactor: 0.5,
  clearcoatRoughnessTextureG: 1,
  clearcoatNormal: [0, 0, 1],
  viewDirection: [0, 0, 1],
  lightDirection: [0, 0, 1],
};

export const sheen: TerraGltfSheenInput = {
  baseLayerRadiance: [0.4, 0.25, 0.1],
  incidentRadiance: [1, 0.5, 0.25],
  sheenColor: [0.8, 0.35, 0.1],
  sheenRoughness: 0.5,
  normal: [0, 0, 1],
  viewDirection: [Math.sqrt(0.75), 0, 0.5],
  lightDirection: [Math.sqrt(0.75), 0, 0.5],
};

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function normalize(a: Vec3): Vec3 {
  const squaredLength = dot(a, a);
  if (!Number.isFinite(squaredLength) || squaredLength <= 1e-12) return [0, 0, 0];
  const inverseLength = 1 / Math.sqrt(squaredLength);
  return [a[0] * inverseLength, a[1] * inverseLength, a[2] * inverseLength];
}

export function referenceDirectLight(caseInput: DirectLight): Vec3 {
  const { baseColor, metallic, roughness, normal, viewDirection, lightDirection,
    lightRadiance, distanceToLight, lightRange } = caseInput;
  const finiteInputs = [
    ...baseColor, ...lightRadiance, ...normal, ...viewDirection, ...lightDirection,
    metallic, roughness, distanceToLight, lightRange,
  ];
  if (!finiteInputs.every(Number.isFinite) || distanceToLight < 0 ||
      lightRange <= 0 || distanceToLight >= lightRange) return [0, 0, 0];

  const n = normalize(normal);
  const v = normalize(viewDirection);
  const l = normalize(lightDirection);
  const h = normalize([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
  if (dot(n, n) < 0.5 || dot(v, v) < 0.5 ||
      dot(l, l) < 0.5 || dot(h, h) < 0.5) return [0, 0, 0];

  const noV = Math.max(dot(n, v), 0);
  const noL = Math.max(dot(n, l), 0);
  if (noV <= 1e-6 || noL <= 1e-6) return [0, 0, 0];
  const noH = Math.min(Math.max(dot(n, h), 0), 1);
  const voH = Math.min(Math.max(dot(v, h), 0), 1);
  const metalness = Math.min(Math.max(metallic, 0), 1);
  const perceptualRoughness = Math.min(Math.max(roughness, 0), 1);
  const alpha = Math.max(perceptualRoughness * perceptualRoughness, 0.0025);
  const alphaSquared = alpha * alpha;

  // Scalar CPU reference: evaluate the GGX NDF and Smith correlated visibility independently.
  const noHSquared = noH * noH;
  const stableDenominatorBase = (1 - noH) * (1 + noH) + noHSquared * alphaSquared;
  const distributionDenominator = Math.PI * stableDenominatorBase ** 2;
  const distribution = alphaSquared / distributionDenominator;
  const smithView = noL * Math.sqrt(Math.max(
    noV * noV * (1 - alphaSquared) + alphaSquared, 0,
  ));
  const smithLight = noV * Math.sqrt(Math.max(
    noL * noL * (1 - alphaSquared) + alphaSquared, 0,
  ));
  const visibility = 0.5 / Math.max(smithView + smithLight, 1e-6);
  const fresnelMix = (1 - voH) ** 5;
  const specularFactor = distribution * visibility;
  const rangeRatio = distanceToLight / lightRange;
  const rangeFactor = Math.max(1 - rangeRatio ** 4, 0) ** 2;
  const inverseSquare = 1 / Math.max(distanceToLight ** 2, 1e-4);

  function channel(i: 0 | 1 | 2): number {
    const albedo = Math.max(baseColor[i], 0);
    const f0 = 0.04 + (albedo - 0.04) * metalness;
    const fresnel = f0 + (1 - f0) * fresnelMix;
    const diffuse = albedo * (1 - fresnel) * (1 - metalness) / Math.PI;
    return (diffuse + fresnel * specularFactor) *
      Math.max(lightRadiance[i], 0) * noL * rangeFactor * inverseSquare;
  }
  return [channel(0), channel(1), channel(2)];
}
