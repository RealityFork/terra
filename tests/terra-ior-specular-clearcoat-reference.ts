export interface IorSpecularClearcoatReferenceInput {
  readonly baseColor: readonly [number, number, number];
  readonly metallic: number;
  readonly roughness: number;
  readonly ior: number;
  readonly specularFactor: number;
  readonly specularColorFactor: readonly [number, number, number];
  readonly clearcoatFactor: number;
  readonly clearcoatRoughnessFactor: number;
  readonly normal: readonly [number, number, number];
  readonly clearcoatNormal: readonly [number, number, number];
  readonly viewDirection: readonly [number, number, number];
  readonly lightPosition: readonly [number, number, number];
  readonly lightRadiance: readonly [number, number, number];
  readonly lightRange: number;
}

/**
 * Independent scalar reference for the composed direct-light model.
 * It deliberately does not call Terra's PBR, IOR/specular, or clearcoat evaluators.
 */
export function evaluateIorSpecularClearcoatReference(
  input: IorSpecularClearcoatReferenceInput,
): readonly [number, number, number] {
  const dot = (a: readonly number[], b: readonly number[]) =>
    a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const normalize = (value: readonly number[]): [number, number, number] => {
    const length = Math.hypot(value[0]!, value[1]!, value[2]!);
    if (!Number.isFinite(length) || length < 1e-12) throw new RangeError('reference direction must be finite and nonzero');
    return [value[0]! / length, value[1]! / length, value[2]! / length];
  };
  const n = normalize(input.normal);
  const coatNormal = normalize(input.clearcoatNormal);
  const v = normalize(input.viewDirection);
  const distance = Math.hypot(input.lightPosition[0], input.lightPosition[1], input.lightPosition[2]);
  const l = normalize(input.lightPosition);
  const h = normalize([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
  const noV = Math.max(dot(n, v), 0);
  const noL = Math.max(dot(n, l), 0);
  const noH = Math.min(Math.max(dot(n, h), 0), 1);
  const voH = Math.min(Math.max(dot(v, h), 0), 1);
  const metalness = Math.min(Math.max(input.metallic, 0), 1);
  const perceptualRoughness = Math.min(Math.max(input.roughness, 0), 1);
  const alpha = Math.max(perceptualRoughness * perceptualRoughness, 0.0025);
  const alphaSquared = alpha * alpha;

  const iorRatio = (input.ior - 1) / (input.ior + 1);
  const dielectricBaseF0 = iorRatio * iorRatio;
  const dielectricF0 = input.specularColorFactor.map((channel) =>
    Math.min(dielectricBaseF0 * channel, 1) * input.specularFactor);
  const fresnelWeight = (1 - voH) ** 5;
  const dielectricFresnel = dielectricF0.map((channel) =>
    channel + (input.specularFactor - channel) * fresnelWeight);
  const metallicFresnel = input.baseColor.map((channel) =>
    channel + (1 - channel) * fresnelWeight);
  const combinedFresnel = dielectricFresnel.map((channel, index) =>
    channel * (1 - metalness) + metallicFresnel[index]! * metalness);
  const dielectricDiffuseBudget = Math.max(1 - Math.max(...dielectricFresnel), 0) * (1 - metalness);
  const diffuse = input.baseColor.map((channel) => dielectricDiffuseBudget * channel / Math.PI);

  const distribution = (normalHalf: number, roughness: number) => {
    const a = Math.max(roughness * roughness, 0.0025);
    const a2 = a * a;
    const denominatorBase = (1 - normalHalf) * (1 + normalHalf) + normalHalf * normalHalf * a2;
    return a2 / (Math.PI * denominatorBase * denominatorBase);
  };
  const visibility = (normalView: number, normalLight: number, roughness: number) => {
    const a = Math.max(roughness * roughness, 0.0025);
    const a2 = a * a;
    const viewTerm = normalLight * Math.sqrt(Math.max(normalView * normalView * (1 - a2) + a2, 0));
    const lightTerm = normalView * Math.sqrt(Math.max(normalLight * normalLight * (1 - a2) + a2, 0));
    return 0.5 / Math.max(viewTerm + lightTerm, 1e-6);
  };

  const baseD = distribution(noH, perceptualRoughness);
  const baseVisibility = visibility(noV, noL, perceptualRoughness);
  const rangeRatio = distance / input.lightRange;
  const fadeBase = Math.max(1 - rangeRatio ** 4, 0);
  const attenuation = fadeBase * fadeBase / Math.max(distance * distance, 1e-4);
  const baseLayer = input.baseColor.map((_channel, index) =>
    (diffuse[index]! + baseD * baseVisibility * combinedFresnel[index]!) *
      Math.max(input.lightRadiance[index]!, 0) * noL * attenuation);

  const coatNoV = Math.max(dot(coatNormal, v), 0);
  const coatNoL = Math.max(dot(coatNormal, l), 0);
  const coatNoH = Math.min(Math.max(dot(coatNormal, h), 0), 1);
  const coatFresnel = 0.04 + 0.96 * (1 - Math.min(Math.max(Math.abs(dot(v, coatNormal)), 0), 1)) ** 5;
  const coatWeight = Math.min(Math.max(input.clearcoatFactor, 0), 1) * coatFresnel;
  const coatD = distribution(coatNoH, input.clearcoatRoughnessFactor);
  const coatVisibility = visibility(coatNoV, coatNoL, input.clearcoatRoughnessFactor);
  const coatDirect = input.lightRadiance.map((channel) =>
    Math.max(channel, 0) * attenuation * coatD * coatVisibility * coatNoL);

  return baseLayer.map((value, index) =>
    Math.min(Math.max(value * (1 - coatWeight) + coatDirect[index]! * coatWeight, 0), 65504),
  ) as [number, number, number];
}
