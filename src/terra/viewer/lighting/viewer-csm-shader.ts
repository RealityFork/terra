import { cascadedDirectionalShadowWgsl } from '../../lighting/shadows/cascaded-shadow-gpu.ts';
import { terraViewerShader } from '../materials/viewer-shader.ts';

export const TERRA_VIEWER_CSM_CASCADE_COUNT = 3;
export const TERRA_VIEWER_CSM_UNIFORM_BYTES = 336;

export interface ViewerCsmUniformInput {
  readonly view: ArrayLike<number>;
  readonly splitFarDepths: readonly number[];
  readonly lightViewProjections: readonly ArrayLike<number>[];
}

/** Packs view, three split distances, and three light matrices into the WGSL uniform ABI. */
export function packViewerCsmUniforms(input: ViewerCsmUniformInput): Float32Array {
  if (input.view.length !== 16 || input.splitFarDepths.length !== TERRA_VIEWER_CSM_CASCADE_COUNT ||
      input.lightViewProjections.length !== TERRA_VIEWER_CSM_CASCADE_COUNT) {
    throw new RangeError('viewer CSM uniforms require a 4x4 view, three split distances, and three light matrices');
  }
  const result = new Float32Array(TERRA_VIEWER_CSM_UNIFORM_BYTES / 4);
  for (let i = 0; i < 16; i += 1) {
    const value = input.view[i];
    if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new RangeError('viewer CSM view matrix must contain finite Float32 values');
    }
    result[i] = value;
  }
  for (let i = 0; i < TERRA_VIEWER_CSM_CASCADE_COUNT; i += 1) {
    const split = input.splitFarDepths[i];
    if (split === undefined || !Number.isFinite(split) || split <= 0 || !Number.isFinite(Math.fround(split))) {
      throw new RangeError('viewer CSM split distances must be positive finite Float32 values');
    }
    result[16 + i] = split;
    const matrix = input.lightViewProjections[i]!;
    if (matrix.length !== 16) throw new RangeError('each viewer CSM light matrix must contain 16 values');
    for (let j = 0; j < 16; j += 1) {
      const value = matrix[j];
      if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new RangeError('viewer CSM light matrices must contain finite Float32 values');
      }
      result[20 + i * 16 + j] = value;
    }
  }
  return result;
}

const csmShadowDeclarations = `
struct CsmShadowUniforms {
  view: mat4x4<f32>,
  splitFarDepths: vec4<f32>,
  lightViewProjections: array<mat4x4<f32>, 4>,
}
@group(0) @binding(2) var<uniform> shadowLight: ShadowLightUniforms;
@group(0) @binding(3) var<uniform> csmShadow: CsmShadowUniforms;
`;

export const terraViewerCsmShadowShader = terraViewerShader
  .replace(
    '@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;',
    '@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;\n' +
      'struct ShadowLightUniforms { lightViewProjection: mat4x4<f32>, direction: vec4<f32>, radiance: vec4<f32> };\n' +
      csmShadowDeclarations,
  )
  .replace(
    '@group(2) @binding(0) var<uniform> model: ModelUniforms;',
    '@group(2) @binding(0) var<uniform> model: ModelUniforms;\n' +
      cascadedDirectionalShadowWgsl(TERRA_VIEWER_CSM_CASCADE_COUNT)
        .replaceAll('@group(0)', '@group(3)'),
  )
  .replace(
    '  var linearRadiance = direct;',
    `  var linearRadiance = direct;
  if (material.alpha.x < 0.5) {
    let lightDirection = safeNormalize(shadowLight.direction.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let directionalDirect = terraPbrDirectLighting(
      baseColorLinear, metallic, roughness, normal, viewDirection, lightDirection,
      shadowLight.radiance.rgb, 1.0, 1000000.0);
    let worldPosition = vec4<f32>(input.worldPosition, 1.0);
    let clipPositions = array<vec4<f32>, 3>(
      csmShadow.lightViewProjections[0] * worldPosition,
      csmShadow.lightViewProjections[1] * worldPosition,
      csmShadow.lightViewProjections[2] * worldPosition,
    );
    let splitFarDepths = array<f32, 3>(
      csmShadow.splitFarDepths.x,
      csmShadow.splitFarDepths.y,
      csmShadow.splitFarDepths.z,
    );
    let viewDepth = -(csmShadow.view * worldPosition).z;
    let visibility = terraCascadedDirectionalShadow(viewDepth, splitFarDepths, clipPositions, 0.001);
    linearRadiance = directionalDirect * visibility;
  }`,
  );
