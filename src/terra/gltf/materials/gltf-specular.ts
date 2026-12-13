/**
 * Factor-only KHR_materials_specular dielectric Fresnel and energy weights.
 *
 * Khronos semantics: F0 is min(0.04 * specularColorFactor, 1) * specularFactor;
 * F90 is specularFactor; dielectric diffuse is reduced by the maximum channel
 * of the angle-dependent Fresnel. Metallic reflection remains the core
 * metallic-roughness result and is not scaled by this extension.
 *
 * This helper does not sample textures, evaluate GGX radiance, handle IOR or
 * other extensions, or provide a full renderer integration.
 *
 * Primary source:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_specular
 */
import type { GltfSpecularMaterialDescriptor } from './gltf-specular-materials.ts';

export type TerraGltfSpecularVec3 = readonly [number, number, number];

export interface TerraGltfSpecularWeightInput {
  readonly specularFactor: number;
  readonly specularColorFactor: TerraGltfSpecularVec3;
  /** Schlick weight (1 - abs(V·H))^5. */
  readonly fresnelWeight: number;
  readonly metallic: number;
  readonly baseColor: TerraGltfSpecularVec3;
}

export interface TerraGltfSpecularWeights {
  readonly dielectricF0: TerraGltfSpecularVec3;
  readonly dielectricF90: TerraGltfSpecularVec3;
  readonly dielectricFresnel: TerraGltfSpecularVec3;
  readonly dielectricDiffuseWeight: number;
  /** Core metallic-roughness Fresnel, intentionally not modified by KHR_materials_specular. */
  readonly metallicFresnel: TerraGltfSpecularVec3;
  readonly combinedFresnel: TerraGltfSpecularVec3;
}

export class TerraGltfSpecularError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraGltfSpecularError';
  }
}

function unit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new TerraGltfSpecularError(label + ' must be finite and in [0, 1]');
  }
  return value;
}

function color(value: unknown, label: string, max = 3.4028234663852886e38): TerraGltfSpecularVec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfSpecularError(label + ' must be an RGB tuple');
  }
  const channels = value as unknown[];
  for (let index = 0; index < 3; index += 1) {
    const channel = channels[index];
    if (typeof channel !== 'number' || !Number.isFinite(channel) || channel < 0 || channel > max ||
        !Number.isFinite(Math.fround(channel))) {
      throw new TerraGltfSpecularError(label + ' channels must be finite, non-negative Float32 values');
    }
  }
  return [channels[0] as number, channels[1] as number, channels[2] as number];
}

/** CPU oracle for factor-only dielectric F0/F90, diffuse energy compensation, and unchanged metal Fresnel. */
export function evaluateTerraGltfSpecularWeights(input: TerraGltfSpecularWeightInput): TerraGltfSpecularWeights {
  if (!input || typeof input !== 'object') throw new TerraGltfSpecularError('input must be an object');
  const strength = unit(input.specularFactor, 'specularFactor');
  const specularColor = color(input.specularColorFactor, 'specularColorFactor');
  const fresnelWeight = unit(input.fresnelWeight, 'fresnelWeight');
  const metallic = unit(input.metallic, 'metallic');
  const baseColor = color(input.baseColor, 'baseColor', 1);

  const f0 = specularColor.map((channel) => Math.fround(Math.min(0.04 * channel, 1) * strength)) as [number, number, number];
  const f90: TerraGltfSpecularVec3 = [strength, strength, strength];
  const dielectricFresnel = f0.map((channel) =>
    Math.fround(channel + (strength - channel) * fresnelWeight)) as [number, number, number];
  const diffuseEnergy = Math.max(1 - Math.max(...dielectricFresnel), 0) * (1 - metallic);
  const metalFresnel = baseColor.map((channel) =>
    Math.fround(0.04 * (1 - metallic) + channel * metallic)) as [number, number, number];
  const combinedFresnel = dielectricFresnel.map((channel, index) =>
    Math.fround(channel * (1 - metallic) + metalFresnel[index]! * metallic)) as [number, number, number];

  return Object.freeze({
    dielectricF0: Object.freeze(f0),
    dielectricF90: Object.freeze([...f90]) as TerraGltfSpecularVec3,
    dielectricFresnel: Object.freeze(dielectricFresnel),
    dielectricDiffuseWeight: Math.fround(diffuseEnergy),
    metallicFresnel: Object.freeze(metalFresnel),
    combinedFresnel: Object.freeze(combinedFresnel),
  });
}

/** Evaluate from a parser descriptor while keeping metallic/base-color inputs explicit. */
export function evaluateTerraGltfSpecularDescriptor(
  descriptor: GltfSpecularMaterialDescriptor,
  fresnelWeight: number,
  metallic: number,
  baseColor: TerraGltfSpecularVec3,
): TerraGltfSpecularWeights {
  if (!descriptor || typeof descriptor !== 'object') throw new TerraGltfSpecularError('specular descriptor is required');
  return evaluateTerraGltfSpecularWeights({
    specularFactor: descriptor.specularFactor,
    specularColorFactor: descriptor.specularColorFactor,
    fresnelWeight,
    metallic,
    baseColor,
  });
}

/** Standalone WGSL functions matching the CPU oracle above. */
export const TERRA_GLTF_SPECULAR_WGSL = String.raw`
fn terraGltfSpecularFresnel(
  specularFactor: f32,
  specularColorFactor: vec3<f32>,
  fresnelWeight: f32
) -> vec3<f32> {
  let dielectricF0 = min(vec3<f32>(0.04) * specularColorFactor, vec3<f32>(1.0)) * specularFactor;
  let dielectricF90 = vec3<f32>(specularFactor);
  return mix(dielectricF0, dielectricF90, clamp(fresnelWeight, 0.0, 1.0));
}

fn terraGltfSpecularDiffuseWeight(dielectricFresnel: vec3<f32>, metallic: f32) -> f32 {
  let maxFresnel = max(max(dielectricFresnel.r, dielectricFresnel.g), dielectricFresnel.b);
  return max(1.0 - maxFresnel, 0.0) * (1.0 - clamp(metallic, 0.0, 1.0));
}

fn terraGltfSpecularMetalFresnel(baseColor: vec3<f32>, metallic: f32) -> vec3<f32> {
  return mix(vec3<f32>(0.04), baseColor, clamp(metallic, 0.0, 1.0));
}

fn terraGltfSpecularCombinedFresnel(
  dielectricFresnel: vec3<f32>,
  baseColor: vec3<f32>,
  metallic: f32
) -> vec3<f32> {
  let metal = clamp(metallic, 0.0, 1.0);
  return mix(dielectricFresnel, terraGltfSpecularMetalFresnel(baseColor, metal), metal);
}
`;
