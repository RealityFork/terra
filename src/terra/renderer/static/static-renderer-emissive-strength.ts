import type { StaticMaterial } from '../../gltf/gltf-static-mesh.ts';
import {
  evaluateGltfEmissiveRadiance,
  gltfEmissiveStrengthToF32,
} from '../../gltf/materials/gltf-emissive-strength.ts';

export const TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH = 65504;

export class TerraStaticRendererEmissiveError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraStaticRendererEmissiveError';
  }
}

export interface TerraStaticRendererEmissiveMaterial {
  /** Strength stored in MaterialUniforms.emissiveFactor.a. */
  readonly strength: number;
  /** Validated linear glTF emissive factor, copied to this result. */
  readonly factor: Float32Array;
  /** RGBA payload for the renderer's existing emissiveFactor uniform vec4. */
  readonly uniform: Float32Array;
  /** Evaluate the supported no-emissive-texture path in linear HDR. */
  evaluate(textureLinear?: ArrayLike<number>): Float32Array;
}

/**
 * Validate and pack emissive material factors for the public static renderer.
 * The default keeps the factor-only contract; callers that bind a validated
 * emissive texture may opt in. A missing texture uses a neutral white sample.
 *
 * Strength is capped at 65504: the renderer's intermediate HDR ceiling. This
 * avoids non-finite multiplication and keeps all accepted output within the
 * shader's documented finite HDR range before its final SDR conversion.
 */
export function prepareTerraStaticRendererEmissiveMaterial(
  material: StaticMaterial,
  label = 'material',
  allowEmissiveTexture = false,
): TerraStaticRendererEmissiveMaterial {
  if (material === null || typeof material !== 'object') {
    throw new TerraStaticRendererEmissiveError(label + ' must be a parsed static material');
  }
  if (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND') {
    throw new TerraStaticRendererEmissiveError(label + ' must use OPAQUE, MASK or BLEND alpha mode');
  }
  if (!allowEmissiveTexture && material.textureInfos?.emissive != null) {
    throw new TerraStaticRendererEmissiveError(label + ' emissive textures are unsupported by the public static renderer');
  }
  if (material.emissiveFactor === null || typeof material.emissiveFactor !== 'object' ||
      material.emissiveFactor.length !== 3) {
    throw new TerraStaticRendererEmissiveError(label + '.emissiveFactor must contain RGB');
  }
  const factor = new Float32Array(3);
  for (let channel = 0; channel < 3; channel += 1) {
    const value = material.emissiveFactor[channel];
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
      throw new TerraStaticRendererEmissiveError(label + '.emissiveFactor[' + channel + '] must be finite and in [0, 1]');
    }
    factor[channel] = Math.fround(value);
  }

  const rawStrength = material.emissiveStrength ?? 1;
  let strength: number;
  try {
    strength = gltfEmissiveStrengthToF32(rawStrength);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new TerraStaticRendererEmissiveError(label + '.emissiveStrength is invalid: ' + detail);
  }
  if (strength > TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH) {
    throw new TerraStaticRendererEmissiveError(
      label + '.emissiveStrength exceeds the public renderer HDR cap ' + TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH,
    );
  }

  const uniform = new Float32Array([factor[0]!, factor[1]!, factor[2]!, strength]);
  const factorSnapshot = new Float32Array(factor);
  return Object.freeze({
    strength,
    factor: new Float32Array(factorSnapshot),
    uniform: new Float32Array(uniform),
    evaluate(textureLinear: ArrayLike<number> = [1, 1, 1]) {
      return evaluateGltfEmissiveRadiance(factorSnapshot, textureLinear, strength);
    },
  });
}

/**
 * The opt-in GI PBR pipeline adds indirect surface radiance to direct lighting
 * and adds emissive afterward. This guard documents the intended composition
 * for callers building a compatible variant without introducing ambient light.
 */
export function assertTerraStaticRendererEmissiveGiShader(shader: string): void {
  if (typeof shader !== 'string' || shader.length === 0) {
    throw new TerraStaticRendererEmissiveError('GI shader source is required');
  }
  const direct = shader.indexOf('  var linearRadiance = direct;');
  const gi = shader.indexOf('linearRadiance += terraPatchGiSurface[input.patchIndex].rgb;');
  const emission = shader.indexOf('let linearColor = clamp(linearRadiance + emissiveLinear,');
  if (direct < 0 || gi <= direct || emission <= gi) {
    throw new TerraStaticRendererEmissiveError(
      'GI shader must add indirect radiance separately, then add emissiveLinear after the GI term',
    );
  }
  if (shader.includes('linearRadiance += emissiveLinear')) {
    throw new TerraStaticRendererEmissiveError('emissive radiance must not be included in indirect GI accumulation');
  }
}
